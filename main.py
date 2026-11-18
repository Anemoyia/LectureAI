from transcript_search import (
    load_transcript,
    get_segments_in_range,
    format_segments
)

from llm import ask_model


def main():
    transcript = load_transcript(
        "data/output/transkrypcja.json"
    )

    start = 4
    end = 11

    fragments = get_segments_in_range(
        transcript, start, end
    )

    if not fragments:
        print("Brak wypowiedzi w podanym przedziale.")
        return

    context = format_segments(fragments)

    print("Znaleziony fragment:")
    print(context)

    question = (
        "Wyjaśnij dokładnie, o czym mówił wykładowca. "
        "Wytłumacz użyte pojęcia."
    )

    print("\nGenerowanie odpowiedzi...\n")

    answer = ask_model(question, context)

    print(answer)


if __name__ == "__main__":
    main()
