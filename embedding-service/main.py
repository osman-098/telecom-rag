import os

from fastapi import FastAPI
from pydantic import BaseModel
from fastembed import TextEmbedding

MODEL_NAME = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

app = FastAPI(title="embedding-service")

# Loaded ONCE at startup, then reused for every request.
model = TextEmbedding(model_name=MODEL_NAME)


class EmbedRequest(BaseModel):
    texts: list[str]


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "device": "cpu"}


@app.post("/embed")
def embed(req: EmbedRequest):
    vectors = list(model.embed(req.texts))
    dim = len(vectors[0]) if vectors else 0
    return {"embeddings": [v.tolist() for v in vectors], "dim": dim}
