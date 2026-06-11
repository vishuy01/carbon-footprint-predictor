# ── Base image ────────────────────────────────────────────────────
FROM python:3.11-slim

# ── System deps ───────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential curl \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ─────────────────────────────────────────────
WORKDIR /app

# ── Python dependencies ───────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy project files ────────────────────────────────────────────
COPY . .

# ── Generate data & train models at build time ────────────────────
RUN python data/synthetic_data.py \
 && python data/nlp_pipeline.py

# ── Expose ports ──────────────────────────────────────────────────
# 8000 → FastAPI   |   8501 → Streamlit
EXPOSE 8000 8501

# ── Start both services via a shell script ────────────────────────
COPY docker-entrypoint.sh /docker-entrypoint.sh
RUN chmod +x /docker-entrypoint.sh
ENTRYPOINT ["/docker-entrypoint.sh"]
