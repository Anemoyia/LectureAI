import hashlib
import json
from pathlib import Path

import numpy as np
from filelock import FileLock
from ollama import embed, list as list_models

from tempfile import TemporaryDirectory


EMBED_MODEL = "embeddinggemma"

INDEX_VERSION = 5
MAX_WORDS = 80
OVERLAP_SEGMENTS = 1


def normalize_vectors(vectors):
    vectors = np.asarray(vectors, dtype=np.float32)

    if vectors.size == 0:
        return vectors

    if vectors.ndim == 1:
        norm = np.linalg.norm(vectors)
        return vectors / norm if norm > 1e-12 else np.zeros_like(vectors)

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(
        vectors,
        norms,
        out=np.zeros_like(vectors),
        where=norms > 1e-12
    )


def get_embeddings(texts, batch_size=32, progress=None):
    if batch_size <= 0:
        raise ValueError("batch_size musi byc wieksze od 0")
    
    if isinstance(texts, str):
        texts = [texts]

    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        response = embed(
            model=EMBED_MODEL,
            input=batch
        )
        vectors = np.asarray(response.embeddings, dtype=np.float32)
        if (vectors.ndim != 2 or vectors.shape[0] != len(batch) or not vectors.shape[1]
                or not np.isfinite(vectors).all()):
            raise ValueError("Ollama zwróciła nieprawidłową macierz embeddingów.")
        all_embeddings.extend(vectors)
        if progress:
            progress(len(all_embeddings) / len(texts))

    return np.array(all_embeddings, dtype=np.float32)


def embed_query(query):
    query = query.strip()
    if not query:
        return None

    formatted_query = f"task: search result | query: {query}"
    vector = get_embeddings([formatted_query])[0]
    return normalize_vectors(vector)


def create_chunks(transcript, max_words=80, overlap_segments=1):
    if max_words <= 0:
        raise ValueError("max_words musi byc wieksze od 0")
    if overlap_segments < 0:
        raise ValueError("overlap_segments nie moze byc ujemne")

    clean_segments = [
        segment for segment in transcript
        if segment.get("text", "").strip()
    ]

    chunks = []
    i = 0
    previous_end = 0
    total = len(clean_segments)

    while i < total:
        selected = []
        word_count = 0
        j = i

        while j < total:
            text = clean_segments[j]["text"].strip()
            words = len(text.split())

            if selected and word_count + words > max_words:
                break

            selected.append(clean_segments[j])
            word_count += words
            j += 1

        if j <= previous_end:
            i += 1
            continue
        previous_end = j
        chunks.append({
            "start": selected[0]["start"],
            "end": max(seg["end"] for seg in selected),
            "text": " ".join(seg["text"].strip() for seg in selected)
        })

        if j >= total:
            break

        i = max(i + 1, j - overlap_segments)

    return chunks



def embedding_model_digest(model_name=EMBED_MODEL):
    for model in list_models().models:
        if model.model in (model_name, f"{model_name}:latest") and model.digest:
            return model.digest
    raise RuntimeError(f"Brak identyfikatora modelu Ollama: {model_name}")


def create_metadata(transcript, max_words, overlap_segments, model_digest):
    transcript_bytes = json.dumps(
        transcript,
        ensure_ascii=False,
        sort_keys=True
    ).encode("utf-8")

    transcript_hash = hashlib.sha256(
        transcript_bytes
    ).hexdigest()

    return {
        "version": INDEX_VERSION,
        "model": EMBED_MODEL,
        "model_digest": model_digest,
        "max_words": max_words,
        "overlap_segments": overlap_segments,
        "transcript_hash": transcript_hash
    }



def create_index(
    transcript,
    output_dir,
    max_words=MAX_WORDS,
    overlap_segments=OVERLAP_SEGMENTS,
    *,
    model_digest=None,
    progress=None,
):
    model_digest = model_digest or embedding_model_digest()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    chunks = create_chunks(
        transcript,
        max_words=max_words,
        overlap_segments=overlap_segments
    )

    if not chunks:
        raise ValueError("Transkrypcja jest pusta")

    formatted_texts = [
        f'title: none | text: {chunk["text"]}'
        for chunk in chunks
    ]

    vectors = normalize_vectors(
        get_embeddings(formatted_texts, progress=progress)
    )

    metadata = create_metadata(
        transcript,
        max_words,
        overlap_segments,
        model_digest,
    )
    if embedding_model_digest() != model_digest:
        raise RuntimeError("Model embeddingów zmienił się podczas budowania indeksu.")

    metadata_path = output_dir / "metadata.json"

    with TemporaryDirectory(dir=output_dir) as temporary:
        stage = Path(temporary)
        (stage / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
        np.save(stage / "embeddings.npy", vectors)
        (stage / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        metadata_path.unlink(missing_ok=True)
        for name in ("chunks.json", "embeddings.npy", "metadata.json"):
            (stage / name).replace(output_dir / name)

    return chunks, vectors



def load_index(index_dir):
    index_dir = Path(index_dir)

    with open(index_dir / "chunks.json", "r", encoding="utf-8") as file:
        chunks = json.load(file)

    vectors = np.load(index_dir / "embeddings.npy", allow_pickle=False)

    return chunks, vectors



def get_or_create_index(transcript, index_dir, *, model_digest=None, max_words=MAX_WORDS, overlap_segments=OVERLAP_SEGMENTS, progress=None):
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(index_dir / "index.lock"), timeout=180):
        return _load_or_create_index(
            transcript, index_dir, model_digest or embedding_model_digest(), max_words, overlap_segments, progress
        )


def _load_or_create_index(transcript, index_dir, model_digest, max_words, overlap_segments, progress):

    chunks_path = index_dir / "chunks.json"
    vectors_path = index_dir / "embeddings.npy"
    metadata_path = index_dir / "metadata.json"

    expected_metadata = create_metadata(
        transcript,
        max_words,
        overlap_segments,
        model_digest,
    )

    if (
        chunks_path.is_file()
        and vectors_path.is_file()
        and metadata_path.is_file()
    ):
        try:
            with open(
                metadata_path,
                "r",
                encoding="utf-8"
            ) as file:
                saved_metadata = json.load(file)

            if saved_metadata == expected_metadata:
                chunks, vectors = load_index(index_dir)

                if (
                    isinstance(chunks, list)
                    and vectors.ndim == 2
                    and vectors.shape[0] == len(chunks) > 0
                    and vectors.shape[1] > 0
                    and vectors.dtype == np.float32
                    and np.isfinite(vectors).all()
                    and np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
                ):
                    return chunks, vectors

        except (OSError, ValueError, EOFError):
            pass

    return create_index(transcript, index_dir, max_words, overlap_segments, model_digest=model_digest, progress=progress)



def search_transcript(query, transcript, index_dir, *, top_k=3, load_index=None, load_query=None):
    """GUI callers can supply revision-aware index and query caches."""
    digest = embedding_model_digest()
    if load_index is None:
        chunks, vectors = get_or_create_index(transcript, index_dir, model_digest=digest)
    else:
        chunks, vectors = load_index(digest)
    if load_query is None:
        vector = checked_query(query, digest)
    else:
        vector = load_query(query, digest)
    return semantic_search(query, chunks, vectors, top_k=top_k, query_vector=vector)


def checked_query(query, digest):
    vector = embed_query(query)
    if embedding_model_digest() != digest:
        raise RuntimeError("Model zmienił się podczas wyszukiwania. Ponów próbę.")
    return vector


def semantic_search(
    query,
    chunks,
    vectors,
    top_k=3,
    threshold=0.35,
    query_vector=None
):
    if isinstance(top_k, (bool, np.bool_)) or not isinstance(top_k, (int, np.integer)) or top_k < 0:
        raise ValueError("top_k musi być nieujemną liczbą całkowitą.")
    if not chunks or vectors.size == 0:
        return []

    if query_vector is None:
        query_vector = embed_query(query)

    if query_vector is None or np.linalg.norm(query_vector) < 1e-12:
        return []

    query_vector = normalize_vectors(query_vector)
    if vectors.ndim != 2 or query_vector.shape != (vectors.shape[1],):
        raise ValueError("Niezgodny wymiar indeksu i zapytania. Odbuduj indeks.")

    scores = vectors @ query_vector
    sorted_indices = np.argsort(scores)[::-1]

    results = []

    for i in sorted_indices[:top_k]:
        score = float(scores[i])
        if score >= threshold:
            results.append({
                "score": score,
                "start": chunks[i]["start"],
                "end": chunks[i]["end"],
                "text": chunks[i]["text"]
            })

    return results