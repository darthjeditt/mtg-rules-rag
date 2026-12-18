"""Turns search results into an answer, using Ollama if it's set up, otherwise extractive."""

import os

import requests

DEFAULT_OLLAMA_MODEL = "llama3.2"

PROMPT_TEMPLATE = """You are a Magic: The Gathering rules judge.
Answer the question using ONLY the rules below. Cite rule numbers in brackets, like [702.19b].
If the rules don't answer the question, say you're not sure.

Rules:
{rules}

Question: {question}
Answer:"""


def build_prompt(question, results):
    """Put the retrieved rules and the question into one prompt for the LLM."""
    rules_block = "\n".join(f"{result.rule_number}: {result.text}" for result in results)
    return PROMPT_TEMPLATE.format(rules=rules_block, question=question)


def ask_ollama(prompt, ollama_url, model=DEFAULT_OLLAMA_MODEL, timeout=60):
    """Send the prompt to Ollama's /api/generate endpoint and return the reply text."""
    response = requests.post(
        f"{ollama_url.rstrip('/')}/api/generate",
        json={"model": model, "prompt": prompt, "stream": False},
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()["response"].strip()


def extractive_answer(results):
    """No LLM available, so just quote the best matching rule and list the others."""
    if not results:
        return "I couldn't find any rules that match that question."
    # Skip bare title rules like "702.19. Trample" - they don't actually explain anything
    best = next((result for result in results if len(result.text.split()) > 4), results[0])
    other_numbers = [result.rule_number for result in results if result is not best]
    answer = f"Rule {best.rule_number}: {best.text}"
    if other_numbers:
        answer += f" (See also: {', '.join(other_numbers)}.)"
    return answer


def answer_question(question, searcher, k=5):
    """Search the rules and answer the question. Returns {answer, citations, mode}."""
    results = searcher.search(question, k=k)
    citations = [{"rule_number": result.rule_number, "text": result.text} for result in results]

    ollama_url = os.environ.get("OLLAMA_URL")
    if ollama_url and results:
        model = os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        try:
            answer = ask_ollama(build_prompt(question, results), ollama_url, model)
            return {"answer": answer, "citations": citations, "mode": "ollama"}
        except (requests.RequestException, KeyError, ValueError):
            # Ollama is down or replied with junk - still give the user something useful
            pass

    return {"answer": extractive_answer(results), "citations": citations, "mode": "extractive"}
