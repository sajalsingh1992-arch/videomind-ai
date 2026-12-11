

from rag_pipeline import VideoRAG

rag = VideoRAG()

sample_transcript = """
Machine Learning Fundamentals

Machine learning is a branch of artificial intelligence.
It enables computers to learn patterns from historical data
without being explicitly programmed for every task.

Supervised Learning

Supervised learning uses labeled training datasets.
The model learns the relationship between input features
and known target values.

Classification predicts categories such as spam or not spam.
Regression predicts continuous numerical values such as house prices.

Unsupervised Learning

Unsupervised learning works with unlabeled datasets.
Its objective is to discover hidden structures and patterns.

K-Means clustering is a popular unsupervised learning algorithm.
It groups similar data points into a predefined number of clusters.

Dimensionality Reduction

Dimensionality reduction reduces the number of input features
while preserving important information.

Principal Component Analysis, also called PCA,
is a popular dimensionality reduction technique.

Deep Learning

Deep learning is a subset of machine learning.
It uses artificial neural networks with multiple layers.

Convolutional Neural Networks are commonly used for image recognition.
Recurrent Neural Networks can process sequential information.

Transformers

Transformers use attention mechanisms to process relationships
between different tokens in a sequence.

They are widely used in modern large language models.
The Transformer architecture was introduced in the paper
Attention Is All You Need.
"""

# Process transcript
total_chunks = rag.process_transcript(sample_transcript)

print("\n========== TRANSCRIPT PROCESSING ==========")
print("Total chunks:", total_chunks)
print("Embedding shape:", rag.embeddings.shape)

# Test multiple questions
questions = [
    "Which algorithm groups similar data points into clusters?",
    "What is PCA used for?",
    "Which neural network architecture is commonly used for image recognition?",
    "What mechanism do Transformers use?",
]

print("\n========== RETRIEVAL AND ANSWER TEST ==========")

for question in questions:
    print("\nQuestion:", question)

    answer = rag.ask_question(question)

    print("Answer:", answer)
    print("-" * 60)
