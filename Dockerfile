FROM python:3.12-slim

WORKDIR /app

# install deps first so docker can cache this layer
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV MTG_RAG_DB=/app/data/rules.db

# Optional: bake the rules into the image at build time, e.g.
#   docker build --build-arg RULES_FILE=MagicCompRules.txt -t mtg-rules-rag .
# If it's left empty the app ingests from MTG_RULES_SOURCE when it starts instead.
ARG RULES_FILE=""
RUN if [ -n "$RULES_FILE" ]; then python -m mtg_rag.ingest "$RULES_FILE" --db "$MTG_RAG_DB"; fi

EXPOSE 8000
CMD ["uvicorn", "mtg_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
