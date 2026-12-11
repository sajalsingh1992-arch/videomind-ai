

import os
import numpy as np
import streamlit as st

from google import genai
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings


class VideoRAG:

    def __init__(self):

        # Get Gemini API key
        api_key = st.secrets.get(
            "GEMINI_API_KEY",
            os.getenv("GEMINI_API_KEY")
        )

        if not api_key:
            raise ValueError(
                "Gemini API key not found. "
                "Please configure GEMINI_API_KEY in secrets.toml."
            )

        # Initialize Gemini
        self.client = genai.Client(api_key=api_key)

        self.model_name = "gemini-3.5-flash-lite"

        # Initialize HuggingFace embeddings
        self.embedding_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        self.chunks = []
        self.embeddings = None
        self.chat_history = []

    # =========================================
    # PROCESS TRANSCRIPT
    # =========================================

    def process_transcript(self, transcript):

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
        )

        chunks = splitter.split_text(transcript)

        if not chunks:
            raise ValueError(
                "The transcript is empty, so there's nothing to index."
            )

        # Generate embeddings
        embeddings = self.embedding_model.embed_documents(chunks)

        # Store embeddings
        self.chunks = chunks

        self.embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        return len(chunks)

    # =========================================
    # ASK QUESTION
    # =========================================

    def ask_question(self, question):

        if self.embeddings is None or not self.chunks:

            raise ValueError(
                "No video has been processed yet. "
                "Call process_transcript() first."
            )

        # Generate question embedding
        query_embedding = np.asarray(
            self.embedding_model.embed_query(question),
            dtype=np.float32
        )

        # Calculate cosine similarity
        similarities = self.embeddings @ query_embedding

        # Retrieve top 4 relevant chunks
        top_indices = np.argsort(similarities)[-4:][::-1]

        context = "\n\n".join(
            self.chunks[index] for index in top_indices
        )

        # Conversation history
        history = "\n".join(self.chat_history[-6:])

        # Build prompt
        prompt = f"""
You are VideoMind AI, a professional video research assistant.

Answer questions using the supplied video transcript.

INSTRUCTIONS:
- Answer using the transcript context.
- Use conversation history for follow-up questions.
- Explain concepts clearly and accurately.
- Use headings and bullet points when useful.
- Never invent information.
- If the answer is not available in the transcript,
  clearly say so.

CONVERSATION HISTORY:
{history}

VIDEO TRANSCRIPT CONTEXT:
{context}

USER QUESTION:
{question}

Provide a clear, well-organized answer.
"""

        # Generate answer using Gemini
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config={
                "max_output_tokens": 2048,
            }
        )

        answer = response.text

        if not answer:
            raise RuntimeError(
                "Gemini returned an empty response."
            )

        # Save conversation history
        self.chat_history.append(
            f"User: {question}"
        )

        self.chat_history.append(
            f"Assistant: {answer}"
        )

        return answer

