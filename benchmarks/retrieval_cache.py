"""Persistent local cache shared by benchmark and tuning runs."""
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
from ollama import embed
from lectureai import semantic_search as semantic


class VectorCache:
    def __init__(self, path, model, query_prefix=None, document_prefix=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.digest = semantic.embedding_model_digest(model)
        gemma = model.split(":")[0] == "embeddinggemma"
        self.query_prefix = ("task: search result | query: " if gemma else "") if query_prefix is None else query_prefix
        self.document_prefix = ("title: none | text: " if gemma else "") if document_prefix is None else document_prefix
        self.db = sqlite3.connect(path, timeout=60)
        self.db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, value BLOB NOT NULL)")

    def close(self):
        self.db.close()

    def encode(self, texts, prefix):
        prompts = [prefix + text.strip() for text in texts]
        values = {}
        missing = []
        for prompt in dict.fromkeys(prompts):
            key = hashlib.sha256(json.dumps([self.model, self.digest, prompt]).encode()).hexdigest()
            row = self.db.execute("SELECT value FROM vectors WHERE key=?", (key,)).fetchone()
            if row:
                vector = np.frombuffer(row[0], dtype="<f4")
                if vector.size and np.isclose(np.linalg.norm(vector), 1):
                    values[prompt] = vector
                    continue
            missing.append((prompt, key))
        for i in range(0, len(missing), 32):
            batch = missing[i:i+32]
            response = embed(model=self.model, input=[prompt for prompt, _ in batch])
            vectors = semantic.normalize_vectors(response.embeddings)
            if (vectors.ndim != 2 or len(vectors) != len(batch) or not vectors.shape[1]
                    or not np.allclose(np.linalg.norm(vectors, axis=1), 1)):
                raise ValueError("Nieprawidłowe embeddingi.")
            if semantic.embedding_model_digest(self.model) != self.digest:
                raise RuntimeError("Model zmienił się podczas eksperymentu.")
            with self.db:
                for (prompt, key), vector in zip(batch, vectors):
                    values[prompt] = vector
                    self.db.execute("INSERT OR REPLACE INTO vectors VALUES (?,?)",
                                    (key, vector.astype("<f4").tobytes()))
        return np.stack([values[prompt] for prompt in prompts])

    def documents(self, chunks):
        return self.encode([chunk["text"] for chunk in chunks], self.document_prefix)

    def fresh_query(self, query):
        response = embed(model=self.model, input=[self.query_prefix + query.strip()])
        matrix = np.asarray(response.embeddings, dtype=np.float32)
        if matrix.ndim != 2 or len(matrix) != 1 or not np.isfinite(matrix).all() or not np.linalg.norm(matrix):
            raise ValueError("Nieprawidłowy embedding pytania.")
        return matrix[0]

    def queries(self, questions):
        return self.encode(questions, self.query_prefix)
