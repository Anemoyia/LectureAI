import streamlit as st
from pathlib import Path

from video_processing import extract_audio
from transcription import transcribe_audio
from transcript_search import load_transcript


st.set_page_config(page_title="LectureAI", page_icon="🎓")

st.title("🎓 LectureAI")
st.write("Twój inteligentny asystent do nauki z wykładów.")


if "video_time" not in st.session_state:
    st.session_state.video_time = 0

if "transcript_path" not in st.session_state:
    st.session_state.transcript_path = None

if "video_name" not in st.session_state:
    st.session_state.video_name = None


def seek_video(seconds):
    st.session_state.video_time = int(seconds)


uploaded_file = st.file_uploader(
    "Dodaj nagranie wykładu",
    type=["mp4"]
)

if uploaded_file is not None:

    if uploaded_file.name != st.session_state.video_name:
        st.session_state.video_name = uploaded_file.name
        st.session_state.transcript_path = None
        st.session_state.video_time = 0

    st.video(
        uploaded_file,
        start_time=st.session_state.video_time
    )

    if st.button("Utwórz transkrypcję"):

        input_dir = Path("data/input")
        output_dir = Path("data/output")

        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        video_path = input_dir / Path(uploaded_file.name).name
        audio_path = output_dir / f"{video_path.stem}.wav"
        json_path = output_dir / f"{video_path.stem}.json"

        with st.spinner("Przetwarzanie nagrania..."):

            with open(video_path, "wb") as file:
                file.write(uploaded_file.getbuffer())

            extract_audio(video_path, audio_path)
            transcribe_audio(audio_path, json_path)

        st.session_state.transcript_path = str(json_path)
        st.success("Transkrypcja gotowa!")


# Wyświetlanie transkrypcji

if st.session_state.transcript_path is not None:

    transcript = load_transcript(
        st.session_state.transcript_path
    )

    st.subheader("Transkrypcja")

    search = st.text_input(
        "Wyszukaj fragment",
        placeholder="Np. neuron, synapsa..."
    )

    with st.container(height=350):
        for i, segment in enumerate(transcript):

            text = segment["text"]

            if search.lower() in text.lower():

                start = segment["start"]
                minutes = int(start // 60)
                seconds = int(start % 60)

                st.button(
                    f"{minutes:02d}:{seconds:02d} — {text}",
                    key=f"segment_{i}",
                    on_click=seek_video,
                    args=(start,),
                    disabled=uploaded_file is None
                )
