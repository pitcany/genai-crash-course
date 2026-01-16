"""
Lab: Build a Semantic Search Engine

Learning objectives:
- Implement document embedding and indexing
- Build an ANN (Approximate Nearest Neighbor) search system with FAISS
- Understand cosine similarity for retrieval
- Explore failure modes of semantic search

This demonstrates the foundation for RAG systems.
"""

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from typing import List, Tuple
import time


class SemanticSearchEngine:
    """
    A semantic search engine using sentence embeddings and FAISS.
    
    This is a production-ready architecture that:
    - Encodes documents into dense vectors
    - Builds an efficient search index
    - Retrieves similar documents via cosine similarity
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the search engine.
        
        Args:
            model_name: HuggingFace model for embeddings
                - all-MiniLM-L6-v2: Fast, 384 dims, good quality
                - all-mpnet-base-v2: Slower, 768 dims, better quality
        """
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        
        # FAISS index (will be initialized when documents are added)
        self.index = None
        self.documents = []
        
        print(f"Embedding dimension: {self.embedding_dim}")
    
    def add_documents(self, documents: List[str]):
        """
        Add documents to the search index.
        
        Args:
            documents: List of text documents to index
        """
        if not documents:
            return
        
        print(f"Encoding {len(documents)} documents...")
        start_time = time.time()
        
        # Generate embeddings
        embeddings = self.model.encode(
            documents,
            show_progress_bar=True,
            normalize_embeddings=True  # L2 normalize for cosine similarity
        )
        
        # Initialize FAISS index if needed
        if self.index is None:
            # IndexFlatIP uses inner product (equivalent to cosine with normalized vectors)
            self.index = faiss.IndexFlatIP(self.embedding_dim)
        
        # Add to index
        self.index.add(embeddings.astype('float32'))
        self.documents.extend(documents)
        
        elapsed = time.time() - start_time
        print(f"Indexed {len(documents)} documents in {elapsed:.2f}s")
        print(f"Total documents: {len(self.documents)}")
    
    def search(
        self,
        query: str,
        k: int = 5
    ) -> List[Tuple[str, float]]:
        """
        Search for similar documents.
        
        Args:
            query: Search query
            k: Number of results to return
        
        Returns:
            List of (document, score) tuples, sorted by relevance
        """
        if self.index is None or len(self.documents) == 0:
            print("Warning: No documents indexed")
            return []
        
        # Encode query
        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True
        )
        
        # Search index
        scores, indices = self.index.search(
            query_embedding.astype('float32'),
            k
        )
        
        # Return results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.documents):  # Valid index
                results.append((self.documents[idx], float(score)))
        
        return results
    
    def get_index_stats(self) -> dict:
        """Get index statistics."""
        return {
            "num_documents": len(self.documents),
            "embedding_dim": self.embedding_dim,
            "index_type": type(self.index).__name__ if self.index else None
        }


def demonstrate_semantic_search():
    """Demonstrate semantic search capabilities."""
    
    # Sample document collection
    documents = [
        "The transformer architecture uses self-attention mechanisms.",
        "Deep learning models require large amounts of training data.",
        "Natural language processing has advanced significantly with LLMs.",
        "Python is a popular programming language for machine learning.",
        "Cats are independent animals that make great pets.",
        "Dogs are loyal companions and love to play fetch.",
        "The weather today is sunny with a chance of rain later.",
        "Machine learning algorithms can learn patterns from data.",
        "Attention mechanisms allow models to focus on relevant information.",
        "Vector databases enable efficient similarity search.",
    ]
    
    print("=" * 60)
    print("Building Semantic Search Engine")
    print("=" * 60)
    
    # Initialize search engine
    engine = SemanticSearchEngine()
    
    # Add documents
    engine.add_documents(documents)
    
    # Test queries
    test_queries = [
        "How do transformers work?",
        "What are good pets?",
        "Tell me about machine learning"
    ]
    
    for query in test_queries:
        print("\n" + "=" * 60)
        print(f"Query: {query}")
        print("=" * 60)
        
        results = engine.search(query, k=3)
        
        for rank, (doc, score) in enumerate(results, 1):
            print(f"{rank}. [Score: {score:.3f}] {doc}")
    
    # Show statistics
    print("\n" + "=" * 60)
    print("Index Statistics")
    print("=" * 60)
    stats = engine.get_index_stats()
    for key, value in stats.items():
        print(f"{key}: {value}")


def demonstrate_failure_modes():
    """Demonstrate common failure modes of semantic search."""
    
    print("\n" + "=" * 60)
    print("Failure Modes of Semantic Search")
    print("=" * 60)
    
    engine = SemanticSearchEngine()
    
    # Failure Mode 1: Ambiguous queries
    print("\n1. AMBIGUOUS QUERIES")
    print("-" * 40)
    
    docs_ambiguous = [
        "Apple released a new iPhone with improved features.",
        "I ate a delicious apple for breakfast.",
        "The apple tree in my garden is blooming.",
    ]
    
    engine.add_documents(docs_ambiguous)
    
    query = "Tell me about Apple"
    print(f"Query: {query}")
    results = engine.search(query, k=3)
    
    for rank, (doc, score) in enumerate(results, 1):
        print(f"{rank}. [Score: {score:.3f}] {doc}")
    
    print("\n⚠️  Embedding models struggle with ambiguity!")
    print("Solution: Add context to queries or use metadata filtering")
    
    # Failure Mode 2: Domain mismatch
    print("\n2. DOMAIN MISMATCH")
    print("-" * 40)
    
    engine2 = SemanticSearchEngine()
    
    docs_general = [
        "The patient presented with acute myocardial infarction.",
        "Administer aspirin and nitroglycerin immediately.",
    ]
    
    engine2.add_documents(docs_general)
    
    query = "What should I do for a heart attack?"
    print(f"Query: {query}")
    results = engine2.search(query, k=2)
    
    for rank, (doc, score) in enumerate(results, 1):
        print(f"{rank}. [Score: {score:.3f}] {doc}")
    
    print("\n⚠️  General embeddings may underperform on specialized domains!")
    print("Solution: Use domain-specific embedding models or fine-tune")
    
    # Failure Mode 3: Negation
    print("\n3. NEGATION HANDLING")
    print("-" * 40)
    
    engine3 = SemanticSearchEngine()
    
    docs_negation = [
        "Python is a great language for beginners.",
        "Python is not suitable for systems programming.",
        "Python has excellent library support.",
    ]
    
    engine3.add_documents(docs_negation)
    
    query = "Python is not good"
    print(f"Query: {query}")
    results = engine3.search(query, k=3)
    
    for rank, (doc, score) in enumerate(results, 1):
        print(f"{rank}. [Score: {score:.3f}] {doc}")
    
    print("\n⚠️  Embeddings often ignore negation!")
    print("Solution: Use cross-encoders for reranking or keyword filters")


def main():
    """Run semantic search experiments."""
    
    # Basic demonstration
    demonstrate_semantic_search()
    
    # Show failure modes
    demonstrate_failure_modes()
    
    print("\n" + "=" * 60)
    print("Key Takeaways")
    print("=" * 60)
    print("✓ Semantic search captures meaning, not just keywords")
    print("✓ FAISS enables efficient similarity search at scale")
    print("✓ Cosine similarity (via normalized inner product) is standard")
    print("✗ Embeddings struggle with ambiguity, negation, specialized domains")
    print("\nProduction tip: Combine dense retrieval + sparse (BM25) + reranking")


if __name__ == "__main__":
    main()
