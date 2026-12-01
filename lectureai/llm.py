import re

from ollama import chat


CHAT_CONTEXT = 8192
CHAT_OUTPUT = 1024


MODELS = {
    "1": "gemma3:4b",
    "2": "qwen3.5:4b",
    "3": "medgemma1.5:4b"
}


def final_medgemma_answer(content):
    # A missing closing marker means the model ran out of output tokens.
    cleaned = re.sub(r"<unused94>.*?(?:<unused95>|$)|<think>.*?(?:</think>|$)",
                     "", content, flags=re.DOTALL | re.IGNORECASE).strip()
    if not cleaned:
        raise ValueError("Model nie zwrócił końcowej odpowiedzi. Skróć pytanie lub wybierz inny model.")
    return cleaned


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

    content = response.message.content or ""
    return final_medgemma_answer(content) if model_name.startswith("medgemma") else content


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

    if model_name.startswith("medgemma"):
        content = "".join(chunk.message.content or "" for chunk in stream)
        yield final_medgemma_answer(content)
        return

    for chunk in stream:
        content = chunk.message.content
        if content:
            yield content