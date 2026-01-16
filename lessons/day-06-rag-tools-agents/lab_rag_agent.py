"""
Lab: Build a RAG Agent

Learning objectives:
- Implement complete RAG pipeline
- Build agent loop with ReAct framework
- Integrate retrieval with tool calling
"""

from typing import List, Dict, Any
import numpy as np


class SimpleVectorDB:
    """Simplified vector database for RAG."""
    
    def __init__(self):
        self.documents = []
        self.embeddings = []
    
    def add_documents(self, docs: List[str]):
        """Add documents to database."""
        self.documents.extend(docs)
        # Mock embeddings (in production, use sentence-transformers)
        for doc in docs:
            embedding = np.random.randn(384)
            embedding /= np.linalg.norm(embedding)
            self.embeddings.append(embedding)
    
    def retrieve(self, query: str, k: int = 3) -> List[str]:
        """Retrieve top-k relevant documents."""
        # Mock query embedding
        query_emb = np.random.randn(384)
        query_emb /= np.linalg.norm(query_emb)
        
        # Compute similarities
        scores = [np.dot(query_emb, emb) for emb in self.embeddings]
        top_indices = np.argsort(scores)[-k:][::-1]
        
        return [self.documents[i] for i in top_indices]


class RAGAgent:
    """RAG agent with ReAct framework."""
    
    def __init__(self, vector_db: SimpleVectorDB):
        self.vector_db = vector_db
        self.max_iterations = 5
    
    def run(self, query: str) -> str:
        """Run agent loop."""
        print(f"\nQuery: {query}")
        
        for i in range(self.max_iterations):
            print(f"\n--- Iteration {i+1} ---")
            
            # Thought
            print("Thought: I should retrieve relevant documents")
            
            # Action: Retrieve
            print("Action: retrieve()")
            docs = self.vector_db.retrieve(query, k=2)
            
            # Observation
            print(f"Observation: Found {len(docs)} documents")
            for idx, doc in enumerate(docs, 1):
                print(f"  {idx}. {doc[:80]}...")
            
            # Thought: Generate answer
            print("\nThought: I have enough context to answer")
            print("Action: final_answer()")
            
            answer = f"Based on the retrieved documents, the answer is: [generated answer based on {docs[0][:50]}...]"
            return answer
        
        return "Could not answer within iteration limit"


def main():
    """Demonstrate RAG agent."""
    print("=" * 60)
    print("RAG Agent Demo")
    print("=" * 60)
    
    # Setup knowledge base
    db = SimpleVectorDB()
    db.add_documents([
        "Transformers use self-attention to process sequences.",
        "RAG combines retrieval with generation for better accuracy.",
        "Vector databases enable fast semantic search.",
    ])
    
    # Create agent
    agent = RAGAgent(db)
    
    # Run query
    result = agent.run("How do transformers work?")
    
    print("\n" + "=" * 60)
    print(f"Final Answer: {result}")


if __name__ == "__main__":
    main()
