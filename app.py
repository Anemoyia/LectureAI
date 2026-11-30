import hashlib
import re
from pathlib import Path

import streamlit as st

from video_processing import extract_audio
from transcription import transcribe_audio
from transcript_search import load_transcript


INPUT_DIR = Path("data/input")
OUTPUT_DIR = Path("data/output")

INPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


st.set_page_config(page_title="LectureAI", page_icon="🎓")
st.title("🎓 LectureAI")

if "video_time" not in st.session_state:
    st.session_state.video_time = 0


def seek_video(seconds):
    st.session_state.video_time = int(seconds)


def format_time(seconds):
    seconds = int(seconds)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


mode = st.radio(
    "Co chcesz zrobić?",
    ["Dodaj wykład", "Otwórz zapisany wykład"],
    horizontal=True
)

video_path = None


# Dodawanie nowych nagrań
if mode == "Dodaj wykład":

    uploaded_file = st.file_uploader(
        "Wybierz nagranie MP4",
        type=["mp4"]
    )

    if uploaded_file is not None:

        # Skrót zależny od zawartości filmu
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

            try:
                with st.spinner("Przetwarzanie wykładu..."):

                    if not saved_path.exists():
                        with open(saved_path, "wb") as file:
                            file.write(uploaded_file.getbuffer())

                    if not json_path.exists():
                        extract_audio(saved_path, audio_path)
                        transcribe_audio(audio_path, json_path)

                st.success("Wykład został przetworzony!")

            except Exception as error:
                st.error(f"Błąd przetwarzania: {error}")

        if saved_path.exists():
            video_path = saved_path
        else:
            st.video(uploaded_file)


# Wybieranie zapisanych wykładów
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


# Odtwarzacz i transkrypcja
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

        transcript = load_transcript(json_path)

        st.subheader("Transkrypcja")

        search = st.text_input(
            "Wyszukaj fragment",
            placeholder="Np. neuron, synapsa..."
        )

        matches = [
            segment for segment in transcript
            if search.lower() in segment["text"].lower()
        ]

        st.caption(
            f"Znaleziono {len(matches)} z {len(transcript)} fragmentów"
        )

        with st.container(height=350):

            for i, segment in enumerate(matches):

                start = segment["start"]
                text = segment["text"]

                st.button(
                    f"{format_time(start)} — {text}",
                    key=f"segment_{i}",
                    on_click=seek_video,
                    args=(start,)
                )

    else:
        st.warning("Ten wykład nie ma jeszcze transkrypcji.")