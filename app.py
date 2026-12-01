import hashlib
import re
from pathlib import Path

import streamlit as st

from lectureai.video_processing import extract_audio
from lectureai.transcription import load_whisper_model, transcribe_audio
from lectureai.transcript_search import load_transcript
from lectureai.semantic_search import (
    embed_query,
    get_or_create_index,
    semantic_search,
    EMBED_MODEL,
    INDEX_VERSION
)


INPUT_DIR = Path("data/input")
OUTPUT_DIR = Path("data/output")
INDEX_DIR = Path("data/indexes")

INPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
INDEX_DIR.mkdir(parents=True, exist_ok=True)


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


@st.cache_data(show_spinner=False, max_entries=256)
def cached_embed_query(query, model, version):
    return embed_query(query)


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

        name = Path(uploaded_file.name).stem
        name = re.sub(r"[^\w-]+", "_", name).strip("_")
        name = name or "wyklad"

        saved_path = INPUT_DIR / f"{name}_{file_hash}.mp4"
        json_path = OUTPUT_DIR / f"{saved_path.stem}.json"
        audio_path = OUTPUT_DIR / f"{saved_path.stem}.wav"

        if saved_path.exists() and json_path.exists():
            st.info("Ten wykład ma już transkrypcję.")

        elif st.button("Zapisz i utwórz transkrypcję"):
            status = st.empty()
            progress_bar = st.progress(0.0)

            try:
                if not saved_path.exists():
                    status.text("Zapisywanie pliku wideo...")
                    with open(saved_path, "wb") as file:
                        file.write(uploaded_file.getbuffer())

                if not json_path.exists():
                    status.text("Wyodrębnianie dźwięku...")
                    extract_audio(saved_path, audio_path)

                    status.text("Ładowanie modelu Whisper...")
                    whisper_model = get_whisper_model()

                    status.text("Transkrypcja nagrania...")
                    transcribe_audio(
                        audio_path,
                        json_path,
                        model=whisper_model,
                        progress_callback=progress_bar.progress
                    )

                st.success("Wykład został przetworzony!")

            except Exception as error:
                st.error(f"Błąd przetwarzania: {error}")

            finally:
                audio_path.unlink(missing_ok=True)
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
        transcript = cached_load_transcript(
            str(json_path),
            json_path.stat().st_mtime_ns
        )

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
                    chunks, vectors = get_or_create_index(
                        transcript,
                        index_path
                    )
                    query_vector = cached_embed_query(
                        search,
                        EMBED_MODEL,
                        INDEX_VERSION
                    )
                    matches = semantic_search(
                        search,
                        chunks,
                        vectors,
                        top_k=5,
                        threshold=0.35,
                        query_vector=query_vector
                    )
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

    else:
        st.warning("Ten wykład nie ma jeszcze transkrypcji.")