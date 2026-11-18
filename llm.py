
from ollama import chat

MODEL_NAME = "gemma3:4b"


def ask_model(question, context):
    response = chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "Jesteś asystentem pomagającym w nauce medycyny. "
                    "Odpowiadaj po polsku, jasno i zrozumiale. "
                    "Odpowiadaj na podstawie dostarczonej transkrypcji. "
                    "Jeśli jakiejś informacji nie ma w transkrypcji, "
                    "wyraźnie to zaznacz. "
                    "Nie wymyślaj wypowiedzi wykładowcy."
                )
            },
            {
                "role": "user",
                "content": (
                    f"TRANSKRYPCJA:\n{context}\n\n"
                    f"PYTANIE:\n{question}"
                )
            }
        ],
        options={
            "temperature": 0.2,
            "num_predict": 350
        }
    )

    return response.message.content
