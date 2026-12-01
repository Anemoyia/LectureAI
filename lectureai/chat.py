from functools import lru_cache, partial
from math import isfinite
from pathlib import Path

from tokenizers import Tokenizer

from lectureai.llm import CHAT_CONTEXT, CHAT_OUTPUT, stream_model
from lectureai.transcript_search import format_segments, get_segments_in_range


@lru_cache(maxsize=8)
def load_tokenizer(path, revision):
    try:
        tokenizer = Tokenizer.from_file(str(path))
    except Exception:
        return None
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def message_size(message, model=None):
    if model:
        folder = model.replace(":", "_").replace("/", "_")
        path = Path(__file__).resolve().parents[1] / "models" / folder / "tokenizer.json"
        if path.is_file():
            tokenizer = load_tokenizer(path, path.stat().st_mtime_ns)
            if tokenizer is not None:
                return len(tokenizer.encode(message["content"], add_special_tokens=False).ids) + 32
    # Conservative upper estimate when the matching local tokenizer is unavailable.
    return len(message["content"].encode("utf-8")) + 32

CHAT_INPUT_BUDGET = CHAT_CONTEXT - CHAT_OUTPUT - 512


def start_conversation(transcript, start, end, model=None):
    if not (isfinite(start) and isfinite(end) and 0 <= start < end):
        raise ValueError("Nieprawidłowy przedział czasowy!")

    fragments = get_segments_in_range(transcript, start, end)

    if not fragments:
        raise ValueError("Brak wypowiedzi w wybranym przedziałe.")

    context = format_segments(fragments)

    messages = [
        {
            "role": "system",
            "content": (
                "Jesteś asystentem edukacyjnym. "
                "Odpowiadaj po polsku, jasno i zrozumiale. "
                "Korzystaj z poniższej transkrypcji wykładu. "
                "Oddzielaj informacje z wykładu od własnych dodatkowych wyjaśnień. "
                "Nie przypisuj wykładowcy informacji, których nie ma w transkrypcji. "
                "Uwzględniaj historię rozmowy.\n\n"
                f"TRANSKRYPCJA:\n{context}"
            )
        }
    ]

    if message_size(messages[0], model) + 256 > CHAT_INPUT_BUDGET:
        raise ValueError("Wybrany fragment jest za długi. Wybierz krótszy przedział.")

    return messages


def stream_answer(messages, question, model):
    """Update history only after the caller consumes the entire answer."""
    question = question.strip()
    if not question:
        raise ValueError("Wpisz pytanie.")
    user_message = {"role": "user", "content": question}
    size = partial(message_size, model=model)
    if not messages or messages[0].get("role") != "system" or len(messages) % 2 != 1:
        raise ValueError("Niepełna historia rozmowy.")
    if any(m.get("role") != ("user" if i % 2 else "assistant")
           for i, m in enumerate(messages[1:], 1)):
        raise ValueError("Nieprawidłowa kolejność wiadomości.")
    remaining = CHAT_INPUT_BUDGET - size(messages[0]) - size(user_message)
    if remaining < 0:
        raise ValueError("Skróć pytanie lub wybierz krótszy fragment.")
    first = len(messages)
    while first > 1:
        cost = size(messages[first - 2]) + size(messages[first - 1])
        if cost > remaining:
            break
        remaining -= cost
        first -= 2
    pending_messages = [messages[0], *messages[first:], user_message]

    parts = []
    for part in stream_model(pending_messages, model):
        parts.append(part)
        yield part
    if not parts:
        raise ValueError("Model zwrócił pustą odpowiedź.")
    messages[:] = [*pending_messages, {"role": "assistant", "content": "".join(parts)}]
