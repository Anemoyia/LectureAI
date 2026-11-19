
from ollama import chat


MODELS = {
    "1": "gemma3:4b",
    "2": "qwen3.5:4b",
    "3": "medgemma1.5:4b"
}


def ask_model(messages, model_name):
    response = chat(
        model=model_name,
        messages=messages,
        options={
            "temperature": 0.2,
            "num_predict": 700
        }
    )

    return response.message.content
