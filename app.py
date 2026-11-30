import streamlit as st
from pathlib import Path
from transcript_search import load_transcript


st.set_page_config(
    page_title="LectureAI",
    page_icon="🎓"
)

st.title("🎓 LectureAI")
st.write("Twój inteligentny asystent do nauki z wykładów.")

if "video_time" not in st.session_state:
    st.session_state.video_time = 0


def seek_video(seconds):
    st.session_state.video_time = int(seconds)


uploaded_file = st.file_uploader(
    "Dodaj nagranie wykładu",
    type=["mp4"]
)

if uploaded_file is not None:
    st.success(f"Wczytano plik: {uploaded_file.name}")

    st.video(
        uploaded_file,
        start_time=st.session_state.video_time
    )


transcript_path = Path("data/output/test3.json")

if transcript_path.is_file():
    transcript = load_transcript(transcript_path)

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
else:
    st.warning("Nie znaleziono transkrypcji.")