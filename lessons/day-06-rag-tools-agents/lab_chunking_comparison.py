"""
Lab: Compare Chunking Strategies

Learning objectives:
- Implement different chunking methods
- Understand tradeoffs of chunk size
- Handle chunk overlap
"""

from typing import List
import textwrap


def fixed_size_chunking(text: str, chunk_size: int = 200, overlap: int = 50) -> List[str]:
    """Fixed-size chunking with overlap."""
    chunks = []
    start = 0
    
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
    
    return chunks


def sentence_chunking(text: str, max_sentences: int = 3) -> List[str]:
    """Sentence-based chunking."""
    sentences = text.split('. ')
    chunks = []
    
    for i in range(0, len(sentences), max_sentences):
        chunk_sentences = sentences[i:i+max_sentences]
        chunk = '. '.join(chunk_sentences)
        if not chunk.endswith('.'):
            chunk += '.'
        chunks.append(chunk)
    
    return chunks


def main():
    """Compare chunking strategies."""
    print("Chunking Strategy Comparison\n")
    
    text = """
    Machine learning is a subset of artificial intelligence. It focuses on
    teaching computers to learn from data. Deep learning is a type of machine
    learning that uses neural networks. Transformers revolutionized NLP tasks.
    They use self-attention mechanisms to process sequences efficiently.
    """.strip()
    
    print("Original text:")
    print(textwrap.fill(text, width=70))
    
    # Fixed-size chunking
    print("\n\nFixed-size chunks (size=100, overlap=20):")
    fixed_chunks = fixed_size_chunking(text, chunk_size=100, overlap=20)
    for i, chunk in enumerate(fixed_chunks, 1):
        print(f"\nChunk {i}:")
        print(textwrap.fill(chunk, width=70))
    
    # Sentence-based chunking
    print("\n\nSentence-based chunks (max_sentences=2):")
    sent_chunks = sentence_chunking(text, max_sentences=2)
    for i, chunk in enumerate(sent_chunks, 1):
        print(f"\nChunk {i}:")
        print(textwrap.fill(chunk, width=70))
    
    print("\n\nComparison:")
    print(f"  Fixed-size: {len(fixed_chunks)} chunks")
    print(f"  Sentence-based: {len(sent_chunks)} chunks")


if __name__ == "__main__":
    main()
