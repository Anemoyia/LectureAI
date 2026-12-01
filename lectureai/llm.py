import logging
import re

from ollama import chat


CHAT_CONTEXT = 8192
CHAT_OUTPUT = 2048


MODELS = {
    "1": "gemma3:4b",
    "2": "qwen3.5:4b",
    "3": "medgemma1.5:4b"
}


def final_answer(content):
    # A missing closing marker means the model ran out of output tokens.
    cleaned = re.sub(r"<unused94>.*?(?:<unused95>|$)|<think>.*?(?:</think>|$)",
                     "", content, flags=re.DOTALL | re.IGNORECASE).strip()
    if not cleaned:
        raise ValueError("Model nie zwrócił końcowej odpowiedzi. Skróć pytanie lub wybierz inny model.")
    return cleaned


def visible_parts(parts):
    """Keep only a potential marker suffix between stream chunks."""
    markers = {"<think>": "</think>", "<unused94>": "<unused95>"}
    closing = None
    pending = ""
    for part in parts:
        pending += part
        while pending:
            candidates = (closing,) if closing else tuple(markers)
            lower = pending.lower()
            positions = [(lower.index(m), m) for m in candidates if m in lower]
            if positions:
                position, marker = min(positions)
                if not closing and position:
                    yield pending[:position]
                pending = pending[position + len(marker):]
                closing = None if closing else markers[marker]
                continue
            keep = max((i for m in candidates for i in range(1, len(m))
                        if lower.endswith(m[:i])), default=0)
            boundary = len(pending) - keep
            if not closing and boundary:
                yield pending[:boundary]
            pending = pending[boundary:]
            break
    if pending and not closing:
        yield pending


def ask_model(messages, model_name, num_ctx=CHAT_CONTEXT, num_predict=CHAT_OUTPUT):
    response = chat(
        model=model_name,
        messages=messages,
        options={
            "temperature": 0.2,
            "num_ctx": num_ctx,
            "num_predict": num_predict
        }
    )

    logging.getLogger(__name__).info("Ollama model=%s done_reason=%s", model_name, getattr(response, 'done_reason', None))
    content = response.message.content or ""
    return final_answer(content) if model_name.startswith(("medgemma", "qwen")) else content


def stream_model(messages, model_name, num_ctx=CHAT_CONTEXT, num_predict=CHAT_OUTPUT):
    stream = chat(
        model=model_name,
        messages=messages,
        stream=True,
        options={
            "temperature": 0.2,
            "num_ctx": num_ctx,
            "num_predict": num_predict
        }
    )

    def contents():
        for chunk in stream:
            if getattr(chunk, "done", False):
                logging.getLogger(__name__).info("Ollama model=%s done_reason=%s", model_name,
                                                 getattr(chunk, "done_reason", None))
            if chunk.message.content:
                yield chunk.message.content

    if model_name.startswith(("medgemma", "qwen")):
        answered = False
        for part in visible_parts(contents()):
            answered = answered or bool(part.strip())
            yield part
        if not answered:
            raise ValueError("Model nie zwrócił końcowej odpowiedzi.")
        return

    yield from contents()
