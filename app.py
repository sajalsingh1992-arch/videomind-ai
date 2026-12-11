
import streamlit as st
from transcript import load_video_transcript
from rag_pipeline import VideoRAG


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="VideoMind AI",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. CUSTOM DESIGN & COLOUR THEME
# =====================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #080F1D;
    color: #F1F5F9;
}

/* Main content */
.block-container {
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

/* Global typography */
html, body, [class*="css"] {
    font-family: 'Segoe UI', sans-serif;
    color: #E2E8F0;
}

/* Headings */
h1 {
    color: #FFFFFF !important;
    font-size: 2.7rem !important;
    font-weight: 800 !important;
    letter-spacing: -1px;
}

h2, h3 {
    color: #F1F5F9 !important;
    font-weight: 700 !important;
}

/* Paragraphs */
p, li {
    color: #CBD5E1 !important;
    line-height: 1.7;
}

/* Subtitle */
.subtitle {
    color: #A5B4C8 !important;
    font-size: 17px;
    margin-top: -12px;
    margin-bottom: 30px;
}

/* Accent */
.accent {
    color: #38BDF8;
    font-weight: 700;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #101B2D !important;
    border-right: 1px solid #263750;
}

section[data-testid="stSidebar"] * {
    color: #E2E8F0 !important;
}

/* Text input */
.stTextInput input,
.stTextArea textarea {
    background-color: #172337 !important;
    color: #FFFFFF !important;
    border: 1px solid #334766 !important;
    border-radius: 10px !important;
    font-size: 15px !important;
}

.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #94A3B8 !important;
}

/* Focus */
.stTextInput input:focus,
.stTextArea textarea:focus {
    border: 1px solid #38BDF8 !important;
    box-shadow: 0 0 0 2px rgba(56,189,248,0.15) !important;
}

/* Buttons */
.stButton button {
    background: linear-gradient(90deg, #0284C7, #2563EB) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 9px !important;
    padding: 0.55rem 1.4rem !important;
    font-weight: 700 !important;
    transition: 0.2s ease;
}

.stButton button:hover {
    background: linear-gradient(90deg, #0369A1, #1D4ED8) !important;
    box-shadow: 0 4px 15px rgba(37,99,235,0.3);
}

/* File uploader */
[data-testid="stFileUploader"] {
    background-color: #142238;
    border: 1px dashed #45617F;
    border-radius: 12px;
    padding: 12px;
}

[data-testid="stFileUploader"] section {
    background-color: transparent !important;
}

[data-testid="stFileUploader"] button {
    background-color: #1E3A5F !important;
    color: white !important;
    border: 1px solid #38BDF8 !important;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background-color: #142238;
    border: 1px solid #293D59;
    border-radius: 12px;
    padding: 14px;
    margin-bottom: 12px;
}

/* Chat input */
[data-testid="stChatInput"] textarea {
    background-color: #172337 !important;
    color: #FFFFFF !important;
    border: 1px solid #334766 !important;
}

/* Cards */
.info-card {
    background: #142238;
    border: 1px solid #293D59;
    border-radius: 13px;
    padding: 20px;
    margin: 15px 0;
}

.info-card h3 {
    color: #38BDF8 !important;
    margin-bottom: 8px;
}

.info-card p {
    color: #CBD5E1 !important;
}

/* Alerts */
[data-testid="stAlert"] {
    background-color: #172A40 !important;
    color: #F1F5F9 !important;
    border: 1px solid #36516E !important;
    border-radius: 10px;
}

/* Expanders */
[data-testid="stExpander"] {
    background-color: #142238 !important;
    border: 1px solid #293D59 !important;
    border-radius: 10px;
}

[data-testid="stExpander"] summary {
    color: #FFFFFF !important;
}

/* Dividers */
hr {
    border-color: #293D59 !important;
}

/* Links */
a {
    color: #38BDF8 !important;
}

/* Captions */
.stCaption {
    color: #94A3B8 !important;
}

/* Hide Streamlit branding */
#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. HEADER
# =====================================================

st.markdown("""
<h1>🎬 VideoMind <span style="color:#38BDF8;">AI</span></h1>

<div class="subtitle">
Understand any video. Ask anything.
</div>
""", unsafe_allow_html=True)


# =====================================================
# 4. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("## 🎬 VideoMind AI")

    st.markdown("---")

    st.markdown("### About")

    st.write(
        "An AI-powered video research assistant that "
        "understands video transcripts and answers "
        "questions using Retrieval-Augmented Generation."
    )

    st.markdown("---")

    st.markdown("### How it works")

    st.markdown("""
    1. Provide a YouTube URL or transcript.
    2. Extract and process the content.
    3. Generate contextual embeddings.
    4. Ask questions and receive AI-powered answers.
    """)

    st.markdown("---")

    st.markdown("### Technology")

    st.caption("Python · Streamlit · LangChain")
    st.caption("HuggingFace · Ollama · Llama 3.2")

    st.markdown("---")

    st.caption("Built with ❤️ for smarter video research.")


# =====================================================
# 5. SESSION STATE
# =====================================================

if "rag" not in st.session_state:
    st.session_state.rag = None

if "video_loaded" not in st.session_state:
    st.session_state.video_loaded = False

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0


# =====================================================
# 6. VIDEO INPUT SECTION
# =====================================================

st.markdown("### 📹 Add your video")

st.markdown(
    "Paste a YouTube URL or upload a transcript to get started."
)

video_url = st.text_input(
    "YouTube Video URL",
    placeholder="https://www.youtube.com/watch?v=..."
)

st.markdown("**Or upload a transcript file**")

uploaded_file = st.file_uploader(
    "Choose a .txt transcript",
    type=["txt"],
    help="Upload a plain text transcript of your video."
)


# =====================================================
# 7. PROCESS VIDEO
# =====================================================

if st.button("🚀 Process Video"):

    transcript = None

    try:

        with st.spinner(
            "Processing transcript and generating embeddings..."
        ):

            if uploaded_file is not None:

                transcript = uploaded_file.getvalue().decode(
                    "utf-8",
                    errors="replace"
                )

            elif video_url.strip():

                transcript = load_video_transcript(
                    video_url.strip()
                )

            else:

                st.warning(
                    "Please provide a YouTube URL or upload a transcript."
                )

            if transcript and transcript.strip():

                # Initialize RAG pipeline
                rag = VideoRAG()

                # Process transcript using existing method
                chunk_count = rag.process_transcript(transcript)

                # Save in session state
                st.session_state.rag = rag
                st.session_state.video_loaded = True
                st.session_state.chat_history = []
                st.session_state.chunk_count = chunk_count

                st.success(
                    f"Successfully processed video! "
                    f"{chunk_count} transcript chunks indexed."
                )

            elif transcript is not None:

                st.error(
                    "The transcript is empty. Please upload valid content."
                )

    except Exception as e:

        st.error(f"Processing failed: {e}")


# =====================================================
# 8. VIDEO STATUS
# =====================================================

if st.session_state.video_loaded:

    st.markdown("---")

    st.markdown("""
    <div class="info-card">
        <h3>✓ Video Knowledge Base Ready</h3>
        <p>Your transcript has been processed successfully.
        VideoMind AI is ready to answer your questions.</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Transcript Chunks",
            st.session_state.chunk_count
        )

    with col2:
        st.metric(
            "Status",
            "Ready"
        )


# =====================================================
# 9. CHAT INTERFACE
# =====================================================

if st.session_state.video_loaded:

    st.markdown("---")

    st.markdown("### 💬 Ask VideoMind")

    st.markdown(
        "Ask questions, explore concepts, or summarize important ideas."
    )

    # Display conversation history
    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    # Chat input
    question = st.chat_input(
        "Ask anything about this video..."
    )

    if question:

        # Display user question
        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):

            st.markdown(question)

        # Generate AI response
        with st.chat_message("assistant"):

            with st.spinner("VideoMind is thinking..."):

                try:

                    # Use actual method from rag_pipeline.py
                    answer = st.session_state.rag.ask_question(
                        question
                    )

                    st.markdown(answer)

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as e:

                    st.error(
                        f"Unable to generate answer: {e}"
                    )


# =====================================================
# 10. FOOTER
# =====================================================

st.markdown("---")

st.markdown("""
<div style="text-align:center; padding:20px 0;">

    <p style="color:#94A3B8 !important; font-size:14px;">
        VideoMind AI · Understand more. Research smarter.
    </p>

    <p style="color:#64748B !important; font-size:12px;">
        Built with Python, Streamlit, RAG and Large Language Models.
    </p>

</div>
""", unsafe_allow_html=True)



