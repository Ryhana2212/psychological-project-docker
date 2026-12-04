FROM python:3.11-slim

WORKDIR /app

ENV CHROMA_PATH=/app/chroma_psych_db

# Install Python dependencies first for faster Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app code and pre-built Chroma vector store
COPY agent_core.py app.py fastembed_embeddings.py ./
COPY static ./static
COPY chroma_psych_db ./chroma_psych_db

EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
