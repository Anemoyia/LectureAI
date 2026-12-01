from functools import lru_cache, partial
from math import isfinite
from pathlib import Path

from tokenizers import Tokenizer

from lectureai.llm import CHAT_CONTEXT, CHAT_OUTPUT, stream_model
from lectureai.transcript_search import format_segments, get_segments_in_range


@lru_cache(maxsize=8)
def load_tokenizer(path, revision):
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def message_size(message, model=None):
    if model:
        folder = model.replace(":", "_").replace("/", "_")
        path = Path(__file__).resolve().parents[1] / "models" / folder / "tokenizer.json"
        if path.is_file():
            tokenizer = load_tokenizer(path, path.stat().st_mtime_ns)
            return len(tokenizer.encode(message["content"], add_special_tokens=False).ids) + 32
    # Conservative upper estimate when the matching local tokenizer is unavailable.
    return len(message["content"].encode("utf-8")) + 32

CHAT_INPUT_BUDGET = CHAT_CONTEXT - CHAT_OUTPUT - 512


def start_conversation(transcript, start, end, model=None):
    if not (isfinite(start) and isfinite(end) and 0 <= start < end):
        raise ValueError("Nieprawidlowy przedzial czasowy!")

    fragments = get_segments_in_range(transcript, start, end)

    if not fragments:
        raise ValueError("Brak wypowiedzi w wybranym przedziale.")

    context = format_segments(fragments)

    messages = [
        {
            "role": "system",
            "content": (
                "Jestes asystentem edukacyjnym. "
                "Odpowiadaj po polsku, jasno i zrozumiale. "
                "Korzystaj z ponizszej transkrypcji wykladu. "
                "Oddzielaj informacje z wykladu od wlasnych dodatkowych wyjasnien. "
                "Nie przypisuj wykladowcy informacji, ktorych nie ma w transkrypcji. "
                "Uwzgledniaj historie rozmowy.\n\n"
                f"TRANSKRYPCJA:\n{context}"
            )
        }
    ]

    if message_size(messages[0], model) >= CHAT_INPUT_BUDGET:
        raise ValueError("Wybrany fragment jest za długi. Wybierz krótszy przedział.")

    return messages


def stream_answer(messages, question, model):
    """Update history only after the caller consumes the entire answer."""
    question = question.strip()
    if not question:
        raise ValueError("Wpisz pytanie.")
    user_message = {"role": "user", "content": question}
    size = partial(message_size, model=model)
    if size(messages[0]) + size(user_message) > CHAT_INPUT_BUDGET:
        raise ValueError("Pytanie i fragment przekraczają budżet kontekstu. Skróć pytanie.")

    pending_messages = [*messages, user_message]
    while sum(map(size, pending_messages)) > CHAT_INPUT_BUDGET:
        del pending_messages[1:3]

    parts = []
    for part in stream_model(pending_messages, model):
        parts.append(part)
        yield part
    if not parts:
        raise ValueError("Model zwrócił pustą odpowiedź.")
    messages[:] = [*pending_messages, {"role": "assistant", "content": "".join(parts)}]
