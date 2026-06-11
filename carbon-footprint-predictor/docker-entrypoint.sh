#!/bin/bash
# Start FastAPI in background, then Streamlit in foreground

echo "🚀 Starting FastAPI on port 8000..."
uvicorn app.fastapi_app:app --host 0.0.0.0 --port 8000 &

echo "🌿 Starting Streamlit on port 8501..."
streamlit run app/streamlit_app.py \
    --server.port 8501 \
    --server.address 0.0.0.0 \
    --server.headless true
