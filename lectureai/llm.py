from ollama import chat


CHAT_CONTEXT = 8192
CHAT_OUTPUT = 1024


MODELS = {
    "1": "gemma3:4b",
    "2": "qwen3.5:4b",
    "3": "medgemma1.5:4b"
}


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

    return response.message.content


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

    for chunk in stream:
        content = chunk.message.content
        if content:
            yield content