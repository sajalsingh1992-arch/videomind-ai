# VideoMind AI

A simple AI-powered tool to interact with video content. Upload a transcript or provide a YouTube link, ask questions, and get answers based on the video.

The project uses a RAG pipeline to find relevant parts of a transcript before generating answers with Google Gemini.

### Tech Stack
- Python
- Streamlit
- Google Gemini API
- LangChain
- Sentence Transformers
- NumPy

### How it works
- Takes video transcripts as input.
- Splits the text into smaller chunks.
- Creates embeddings using Sentence Transformers.
- Retrieves relevant chunks based on the user's question.
- Uses Gemini to generate answers from the retrieved context.

### Run locally

Clone the repository:

```bash
git clone https://github.com/sajalsingh1992-arch/videomind-ai.git
cd videomind-ai
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Add your Gemini API key to `.streamlit/secrets.toml`:

```toml
GEMINI_API_KEY = "your_api_key"
```

Run the app:

```bash
streamlit run app.py
```

### Live Demo

https://videomind-ai3.streamlit.app/

Note: YouTube may block automatic transcript extraction from cloud-hosted applications. Transcript upload is available as an alternative.

### Author

Sajal Singh

GitHub: https://github.com/sajalsingh1992-arch



