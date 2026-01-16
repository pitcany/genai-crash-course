"""
Lab: Implement Decoding Strategies

Learning objectives:
- Implement greedy, temperature, top-k, and top-p sampling
- Understand tradeoffs between diversity and quality
- Explore beam search for structured generation
"""

import numpy as np
from typing import List, Tuple


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax."""
    exp_logits = np.exp(logits - np.max(logits))
    return exp_logits / exp_logits.sum()


def greedy_decode(logits: np.ndarray) -> int:
    """Greedy decoding: select highest probability token."""
    return int(np.argmax(logits))


def temperature_sample(logits: np.ndarray, temperature: float = 1.0) -> int:
    """Temperature sampling."""
    if temperature == 0:
        return greedy_decode(logits)
    
    scaled_logits = logits / temperature
    probs = softmax(scaled_logits)
    return int(np.random.choice(len(logits), p=probs))


def top_k_sample(logits: np.ndarray, k: int = 50) -> int:
    """Top-k sampling."""
    top_k_indices = np.argsort(logits)[-k:]
    top_k_logits = logits[top_k_indices]
    
    probs = softmax(top_k_logits)
    sampled_idx = np.random.choice(len(top_k_indices), p=probs)
    return int(top_k_indices[sampled_idx])


def top_p_sample(logits: np.ndarray, p: float = 0.9) -> int:
    """Top-p (nucleus) sampling."""
    probs = softmax(logits)
    sorted_indices = np.argsort(probs)[::-1]
    sorted_probs = probs[sorted_indices]
    
    cumsum = np.cumsum(sorted_probs)
    nucleus_size = int((cumsum <= p).sum()) + 1
    
    nucleus_indices = sorted_indices[:nucleus_size]
    nucleus_probs = sorted_probs[:nucleus_size]
    nucleus_probs = nucleus_probs / nucleus_probs.sum()
    
    sampled_idx = np.random.choice(len(nucleus_indices), p=nucleus_probs)
    return int(nucleus_indices[sampled_idx])


def main():
    """Demonstrate decoding strategies."""
    print("Decoding Strategies Comparison")
    
    # Mock logits
    np.random.seed(42)
    vocab_size = 100
    logits = np.random.randn(vocab_size)
    logits[42] = 5.0  # Make token 42 most likely
    
    print(f"\nTrue distribution: peaked at token 42")
    
    # Test strategies
    strategies = [
        ("Greedy", lambda: greedy_decode(logits)),
        ("Temperature=0.5", lambda: temperature_sample(logits, 0.5)),
        ("Temperature=1.0", lambda: temperature_sample(logits, 1.0)),
        ("Top-k (k=10)", lambda: top_k_sample(logits, k=10)),
        ("Top-p (p=0.9)", lambda: top_p_sample(logits, p=0.9)),
    ]
    
    for name, decode_fn in strategies:
        samples = [decode_fn() for _ in range(100)]
        unique = len(set(samples))
        print(f"\n{name}:")
        print(f"  Samples: {samples[:10]}")
        print(f"  Unique tokens: {unique}/100")
        print(f"  Most common: token {max(set(samples), key=samples.count)}")


if __name__ == "__main__":
    main()
