import hashlib
import streamlit as st
from filelock import Timeout

from lectureai.chat import start_conversation, stream_answer
from lectureai.llm import MODELS
from lectureai.transcription import load_whisper_model
from lectureai.transcript_search import load_transcript
from lectureai.semantic_search import search_transcript
from lectureai.storage import (
    INDEX_DIR, INPUT_DIR, OUTPUT_DIR, lecture_lock, lecture_paths, process_video, save_video
)


def render_chat(transcript, revision):
    st.subheader("Porozmawiaj o fragmencie wykładu")
    if not transcript:
        st.info("Transkrypcja jest pusta.")
        return
    model = st.selectbox("Model rozmowy", list(MODELS.values()))
    first = float(transcript[0]["start"])
    start = st.number_input("Początek w sekundach", min_value=0.0, value=first)
    end = st.number_input("Koniec w sekundach", min_value=0.0,
                          value=min(first + 60.0, max(float(s["end"]) for s in transcript)))
    scope = (revision, model, start, end)
    if st.session_state.get("chat_scope") != scope:
        st.session_state.pop("chat_messages", None)
        st.session_state.chat_scope = scope
    if "chat_messages" not in st.session_state:
        try:
            st.session_state.chat_messages = start_conversation(transcript, start, end)
        except ValueError as error:
            st.info(str(error))
            return
    messages = st.session_state.chat_messages
    for message in messages[1:]:
        with st.chat_message(message["role"]):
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


st.set_page_config(page_title="LectureAI", page_icon="🎓")
st.title("🎓 LectureAI")

if "video_time" not in st.session_state:
    st.session_state.video_time = 0


@st.cache_resource
def get_whisper_model():
    return load_whisper_model()


@st.cache_data(show_spinner=False, max_entries=32)
def cached_load_transcript(json_path_str, modified_time):
    return load_transcript(json_path_str)


def seek_video(seconds):
    st.session_state.video_time = int(seconds)


def format_time(seconds):
    seconds = int(seconds)
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)

    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


mode = st.radio(
    "Co chcesz zrobić?",
    ["Dodaj wykład", "Otwórz zapisany wykład"],
    horizontal=True
)

video_path = None


if mode == "Dodaj wykład":
    uploaded_file = st.file_uploader(
        "Wybierz nagranie MP4",
        type=["mp4"]
    )

    if uploaded_file is not None:
        file_hash = hashlib.sha256(
            uploaded_file.getbuffer()
        ).hexdigest()[:12]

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
                        save_video(saved_path, lambda file: file.write(uploaded_file.getbuffer()))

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

    if json_path.is_file():
        try:
            transcript = cached_load_transcript(str(json_path), json_path.stat().st_mtime_ns)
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
                    matches = search_transcript(search, transcript, index_path, top_k=5)
            except Exception as error:
                st.error(
                    f"Błąd wyszukiwania semantycznego (czy Ollama działa i model "
                    f"'embeddinggemma' jest pobrany?): {error}"
                )
        else:
            query_lower = search.lower()
            matches = [
                segment for segment in transcript
                if query_lower in segment["text"].lower()
            ]

        st.caption(f"Liczba wyników: {len(matches)}")

        with st.container(height=350):
            for i, segment in enumerate(matches):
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

            if not matches:
                st.info("Nie znaleziono pasujących fragmentów.")

        render_chat(transcript, (str(json_path), json_path.stat().st_mtime_ns))

    else:
        st.warning("Ten wykład nie ma jeszcze transkrypcji.")