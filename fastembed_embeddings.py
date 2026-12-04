"""Small ONNX query embedder for the existing BGE Small Chroma index."""
from functools import lru_cache

from fastembed import TextEmbedding


MODEL_NAME = "BAAI/bge-small-en-v1.5"


@lru_cache(maxsize=1)
def _model() -> TextEmbedding:
    # FastEmbed ships a quantized ONNX version of this 384-dimensional model.
    # A single inference thread helps keep peak memory lower on small instances.
    return TextEmbedding(model_name=MODEL_NAME, threads=1)


def embed_query(text: str) -> list[float]:
    """Return one normalized BGE Small embedding for a Chroma query."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Embedding query must be a non-empty string.")
    vector = next(_model().embed(text.strip(), batch_size=1))
    return [float(value) for value in vector]
