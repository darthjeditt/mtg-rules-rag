"""Hybrid search over the rules: BM25 keywords + TF-IDF cosine, merged with reciprocal rank fusion."""

import math
import re
from collections import Counter
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# Small hand-picked stopword list - just the words that show up everywhere in questions
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "how",
    "i", "if", "in", "is", "it", "its", "my", "of", "on", "or", "that", "the", "their", "this",
    "to", "what", "when", "where", "which", "who", "why", "with", "you", "your",
}

# Constant from the original RRF paper, stops the #1 result from completely dominating
RRF_K = 60


@dataclass
class SearchResult:
    """One ranked search hit."""

    rule_number: str
    score: float
    text: str


def tokenize(text):
    """Lowercase, split into words, drop stopwords and strip simple plural 's'."""
    tokens = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in STOPWORDS:
            continue
        # super basic stemming so "creatures" matches "creature"
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        tokens.append(word)
    return tokens


def build_search_texts(rules):
    """Text we actually index for each rule.

    Sub-rules like 702.19b don't repeat the keyword name, the name only lives in the
    short parent rule "702.19. Trample". So I glue the parent's title onto each sub-rule.
    """
    titles = {rule["rule_number"]: rule["text"] for rule in rules if len(rule["text"].split()) <= 4}
    search_texts = []
    for rule in rules:
        parent_number = rule["rule_number"].rstrip("abcdefghijklmnopqrstuvwxyz")
        parent_title = titles.get(parent_number, "") if parent_number != rule["rule_number"] else ""
        search_texts.append(f"{parent_title} {rule['text']}".strip())
    return search_texts


class BM25:
    """Okapi BM25, written out by hand so I actually understand it."""

    def __init__(self, documents, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(doc) for doc in documents]
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.average_length = sum(self.doc_lengths) / max(len(self.doc_lengths), 1)
        self.term_counts = [Counter(tokens) for tokens in self.doc_tokens]

        # how many documents each word appears in
        document_frequency = Counter()
        for tokens in self.doc_tokens:
            document_frequency.update(set(tokens))
        total_docs = len(documents)
        self.idf = {
            word: math.log(1 + (total_docs - freq + 0.5) / (freq + 0.5))
            for word, freq in document_frequency.items()
        }

    def scores(self, query):
        """Return a BM25 score for every document."""
        query_tokens = tokenize(query)
        all_scores = []
        for counts, length in zip(self.term_counts, self.doc_lengths):
            score = 0.0
            for word in query_tokens:
                if word not in counts:
                    continue
                tf = counts[word]
                length_norm = 1 - self.b + self.b * length / self.average_length
                score += self.idf[word] * tf * (self.k1 + 1) / (tf + self.k1 * length_norm)
            all_scores.append(score)
        return all_scores


class TfidfSearch:
    """TF-IDF vectors + cosine similarity using scikit-learn."""

    def __init__(self, documents):
        self.vectorizer = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False)
        self.matrix = self.vectorizer.fit_transform(documents)

    def scores(self, query):
        """Cosine similarity between the query and every document."""
        query_vector = self.vectorizer.transform([query])
        # the tf-idf rows are already L2 normalised so a dot product = cosine similarity
        return linear_kernel(query_vector, self.matrix)[0].tolist()


class EmbeddingSearch:
    """Optional dense search with sentence-transformers (needs the model download)."""

    def __init__(self, documents, model_name="all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise ImportError(
                "Embeddings need sentence-transformers: pip install sentence-transformers"
            ) from error
        self.model = SentenceTransformer(model_name)
        self.doc_vectors = self.model.encode(documents, normalize_embeddings=True)

    def scores(self, query):
        """Cosine similarity between the query embedding and every rule embedding."""
        query_vector = self.model.encode([query], normalize_embeddings=True)[0]
        return (self.doc_vectors @ query_vector).tolist()


def rank_indexes(scores):
    """Document indexes sorted best first, skipping anything that scored 0."""
    order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
    return [index for index in order if scores[index] > 0]


def reciprocal_rank_fusion(rankings, k=RRF_K):
    """Merge several ranked lists of doc indexes into one {index: fused_score} dict."""
    fused_scores = {}
    for ranking in rankings:
        for position, doc_index in enumerate(ranking, start=1):
            fused_scores[doc_index] = fused_scores.get(doc_index, 0.0) + 1.0 / (k + position)
    return fused_scores


class RuleSearcher:
    """Search the rules with "bm25", "tfidf" or "hybrid" (the default)."""

    def __init__(self, rules, use_embeddings=False):
        self.rules = rules
        search_texts = build_search_texts(rules)
        self.bm25 = BM25(search_texts)
        self.tfidf = TfidfSearch(search_texts)
        self.embeddings = EmbeddingSearch(search_texts) if use_embeddings else None

    def search(self, query, k=5, method="hybrid"):
        """Return the top k rules as SearchResult objects, best first."""
        if method == "bm25":
            scores = self.bm25.scores(query)
            ranked = [(index, scores[index]) for index in rank_indexes(scores)]
        elif method == "tfidf":
            scores = self.tfidf.scores(query)
            ranked = [(index, scores[index]) for index in rank_indexes(scores)]
        elif method == "hybrid":
            rankings = [rank_indexes(self.bm25.scores(query)), rank_indexes(self.tfidf.scores(query))]
            if self.embeddings is not None:
                rankings.append(rank_indexes(self.embeddings.scores(query)))
            fused = reciprocal_rank_fusion(rankings)
            ranked = sorted(fused.items(), key=lambda item: item[1], reverse=True)
        else:
            raise ValueError(f"Unknown search method: {method}")

        return [
            SearchResult(self.rules[index]["rule_number"], round(score, 4), self.rules[index]["text"])
            for index, score in ranked[:k]
        ]


def load_searcher(db_path, use_embeddings=False):
    """Load all rules from the SQLite database and build a RuleSearcher."""
    from mtg_rag import store

    connection = store.connect(db_path)
    try:
        rules = store.load_rules(connection)
    finally:
        connection.close()
    if not rules:
        raise RuntimeError(f"No rules in {db_path}. Run `python -m mtg_rag.ingest <rules file>` first.")
    return RuleSearcher(rules, use_embeddings=use_embeddings)
