from shutil import copyfileobj
import streamlit as st
from filelock import Timeout

from lectureai.chat import start_conversation, stream_answer
from lectureai.llm import MODELS
from lectureai.transcription import load_whisper_model
from lectureai.transcript_search import format_time, load_transcript, search_text
from lectureai.semantic_search import (
    INDEX_VERSION, MAX_WORDS, OVERLAP_SEGMENTS, checked_query,
    get_or_create_index, search_transcript,
)
from lectureai.storage import (
    INDEX_DIR, INPUT_DIR, OUTPUT_DIR, hash_stream, lecture_lock, lecture_paths, process_video, save_video
)


def render_chat(transcript, revision):
    st.subheader("Porozmawiaj o fragmencie wykładu")
    if not transcript:
        st.info("Transkrypcja jest pusta.")
        return
    model = st.selectbox("Model rozmowy", list(MODELS.values()))
    first = float(transcript[0]["start"])
    start = st.number_input("Początek w sekundach", min_value=0.0, value=first, key=f'start_{revision}')
    end = st.number_input("Koniec w sekundach", min_value=0.0,
                          value=min(first + 60.0, max(float(s["end"]) for s in transcript)), key=f"end_{revision}")
    scope = (revision, model, start, end)
    if st.session_state.get("chat_scope") != scope:
        st.session_state.pop("chat_messages", None)
        st.session_state.chat_scope = scope
    if "chat_messages" not in st.session_state:
        try:
            st.session_state.chat_messages = start_conversation(transcript, start, end, model)
        except ValueError as error:
            st.info(str(error))
            return
    messages = st.session_state.chat_messages
    for message in messages[1:]:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                st.markdown(message["content"])
            else:
                st.text(message["content"])
    question = st.chat_input("Zapytaj o wybrany fragment")
    if question:
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            try:
                st.write_stream(stream_answer(messages, question, model))
            except Exception as error:
                st.error(f"Błąd rozmowy: {error}")


@st.cache_resource
def get_whisper_model():
    return load_whisper_model()


@st.cache_data(show_spinner=False, max_entries=32)
def cached_load_transcript(json_path_str, modified_time):
    return load_transcript(json_path_str)


def reset_upload_hash():
    st.session_state.pop("upload_hash", None)


@st.cache_resource(max_entries=4, show_spinner=False)
def cached_index(index_path, revision, digest, settings, _transcript):
    return get_or_create_index(_transcript, index_path, model_digest=digest)


@st.cache_data(max_entries=128, show_spinner=False)
def cached_query(query, digest):
    return checked_query(query, digest)


def seek_video(seconds):
    st.session_state.video_time = int(seconds)


def main():
    st.set_page_config(page_title="LectureAI", page_icon="🎓")
    st.title("🎓 LectureAI")

    if "video_time" not in st.session_state:
        st.session_state.video_time = 0


    mode = st.radio(
        "Co chcesz zrobić?",
        ["Dodaj wykład", "Otwórz zapisany wykład"],
        horizontal=True
    )

    video_path = None


    if mode == "Dodaj wykład":
        uploaded_file = st.file_uploader(
            "Wybierz nagranie MP4",
            type=["mp4"], on_change=reset_upload_hash
        )

        if uploaded_file is not None:
            if st.session_state.get("upload_id") != uploaded_file.file_id or "upload_hash" not in st.session_state:
                st.session_state.upload_hash = hash_stream(uploaded_file)
                st.session_state.upload_id = uploaded_file.file_id
            file_hash = st.session_state.upload_hash

            saved_path, json_path = lecture_paths(uploaded_file.name, file_hash)
            try:
                transcript_exists = cached_load_transcript(
                    str(json_path), json_path.stat().st_mtime_ns
                ) is not None
            except (OSError, ValueError):
                transcript_exists = False

            if saved_path.is_file() and transcript_exists:
                st.info("Ten wykład ma już transkrypcję.")

            elif st.button("Zapisz i utwórz transkrypcję"):
                status = st.empty()
                progress_bar = st.progress(0.0)

                try:
                    with lecture_lock(json_path):
                        if not saved_path.is_file():
                            status.text("Zapisywanie pliku wideo...")
                            uploaded_file.seek(0)
                            save_video(saved_path, lambda file: copyfileobj(uploaded_file, file))

                        try:
                            load_transcript(json_path)
                        except (FileNotFoundError, ValueError):
                            process_video(
                                saved_path,
                                json_path,
                                get_model=get_whisper_model,
                                progress_callback=progress_bar.progress,
                                status=status.text,
                            )

                    st.success("Wykład został przetworzony!")
                except Timeout:
                    st.warning("Ten wykład jest teraz przetwarzany. Spróbuj ponownie za chwilę.")
                except Exception as error:
                    st.error(f"Błąd przetwarzania: {error}")
                finally:
                    status.empty()
                    progress_bar.empty()

            if saved_path.exists():
                video_path = saved_path
            else:
                st.video(uploaded_file)

    else:
        videos = sorted(INPUT_DIR.glob("*.mp4"))

        if videos:
            video_path = st.selectbox(
                "Wybierz wykład",
                videos,
                format_func=lambda path: path.stem
            )
        else:
            st.info("Nie masz jeszcze zapisanych wykładów.")


    if video_path is not None:
        if st.session_state.get("last_video") != str(video_path):
            st.session_state.last_video = str(video_path)
            st.session_state.video_time = 0

        st.subheader("Nagranie")
        st.video(
            str(video_path),
            start_time=st.session_state.video_time
        )

        json_path = OUTPUT_DIR / f"{video_path.stem}.json"

        if mode == "Otwórz zapisany wykład" and st.button("Utwórz transkrypcję ponownie" if json_path.exists() else "Utwórz transkrypcję"):
            status = st.empty()
            bar = st.progress(0.0)
            try:
                with lecture_lock(json_path):
                    process_video(video_path, json_path, get_model=get_whisper_model,
                                  progress_callback=bar.progress, status=status.text)
                st.success("Zapisano transkrypcję.")
            except Timeout:
                st.warning("Ten wykład jest teraz przetwarzany. Spróbuj ponownie za chwilę.")
            except Exception as error:
                st.error(f"Błąd transkrypcji: {error}")
            finally:
                status.empty()
                bar.empty()

        if json_path.is_file():
            try:
                revision = json_path.stat().st_mtime_ns
                transcript = cached_load_transcript(str(json_path), revision)
            except (OSError, ValueError) as error:
                st.error(f"Nie można wczytać transkrypcji: {error}")
                st.stop()

            st.subheader("Transkrypcja")

            search_mode = st.radio(
                "Tryb wyszukiwania",
                ["Tekstowe", "Semantyczne"],
                horizontal=True
            )

            search = st.text_input(
                "Wyszukaj fragment",
                placeholder="Wpisz słowo lub pytanie..."
            )

            matches = []

            if search_mode == "Semantyczne" and search.strip():
                index_path = INDEX_DIR / video_path.stem

                try:
                    with st.spinner("Wyszukiwanie semantyczne..."):
                        def lecture_index(digest):
                            return cached_index(index_path, revision, digest,
                                                (INDEX_VERSION, MAX_WORDS, OVERLAP_SEGMENTS), transcript)

                        matches = search_transcript(search.strip(), transcript, index_path, top_k=5,
                                                    load_index=lecture_index, load_query=cached_query)
                except Timeout:
                    st.warning("Indeks jest nadal budowany. Spróbuj ponownie za chwilę.")
                except Exception as error:
                    st.error(
                        f"Błąd wyszukiwania semantycznego (czy Ollama działa i model "
                        f"'embeddinggemma' jest pobrany?): {error}"
                    )
            elif search_mode == "Tekstowe" and search.strip():
                matches = search_text(transcript, search)

            if not search.strip():
                st.caption("Wpisz słowo lub pytanie, aby znaleźć fragment wykładu.")
            else:
                st.caption(f"Liczba wyników: {len(matches)}. Wyświetlono {min(len(matches), 50)}.")

                with st.container(height=350):
                    for i, segment in enumerate(matches[:50]):
                        start = segment["start"]
                        text = segment["text"]

                        label = f"{format_time(start)} — {text}"

                        if "score" in segment:
                            label += f' ({segment["score"]:.3f})'

                        st.button(
                            label,
                            key=f"segment_{search_mode}_{i}",
                            on_click=seek_video,
                            args=(start,)
                        )

                    if search.strip() and not matches:
                        st.info("Nie znaleziono pasujących fragmentów.")

            render_chat(transcript, (str(json_path), revision))

        else:
            st.warning("Ten wykład nie ma jeszcze transkrypcji.")

if __name__ == "__main__":
    main()
