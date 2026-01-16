"""
Lab: Implement Self-Attention from Scratch

Learning objectives:
- Understand the self-attention mechanism mathematically
- Implement attention scoring, scaling, and weighted aggregation
- Visualize attention patterns
- Explore how attention captures dependencies

This is a minimal implementation for educational purposes.
Production systems use optimized implementations from libraries like PyTorch.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple


def self_attention(
    X: np.ndarray,
    W_q: np.ndarray,
    W_k: np.ndarray,
    W_v: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute self-attention.
    
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
    
    Args:
        X: Input sequence (seq_len, d_model)
        W_q: Query projection matrix (d_model, d_k)
        W_k: Key projection matrix (d_model, d_k)
        W_v: Value projection matrix (d_model, d_v)
    
    Returns:
        output: Attention output (seq_len, d_v)
        attention_weights: Attention scores (seq_len, seq_len)
    """
    # Project to Q, K, V
    Q = X @ W_q  # (seq_len, d_k)
    K = X @ W_k  # (seq_len, d_k)
    V = X @ W_v  # (seq_len, d_v)
    
    # Compute attention scores
    d_k = W_q.shape[1]
    scores = Q @ K.T / np.sqrt(d_k)  # (seq_len, seq_len)
    
    # Apply softmax to get attention weights
    attention_weights = softmax(scores, axis=-1)
    
    # Weighted sum of values
    output = attention_weights @ V  # (seq_len, d_v)
    
    return output, attention_weights


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax."""
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def multi_head_attention(
    X: np.ndarray,
    num_heads: int,
    d_model: int,
    d_k: int,
    d_v: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Implement multi-head attention.
    
    Args:
        X: Input sequence (seq_len, d_model)
        num_heads: Number of attention heads
        d_model: Model dimension
        d_k: Key/Query dimension per head
        d_v: Value dimension per head
    
    Returns:
        output: Multi-head attention output (seq_len, d_model)
        attention_weights: List of attention matrices per head
    """
    seq_len = X.shape[0]
    
    # Initialize random projection matrices
    np.random.seed(42)
    heads_output = []
    all_attention_weights = []
    
    for _ in range(num_heads):
        W_q = np.random.randn(d_model, d_k) * 0.01
        W_k = np.random.randn(d_model, d_k) * 0.01
        W_v = np.random.randn(d_model, d_v) * 0.01
        
        head_output, attn_weights = self_attention(X, W_q, W_k, W_v)
        heads_output.append(head_output)
        all_attention_weights.append(attn_weights)
    
    # Concatenate heads
    concat_heads = np.concatenate(heads_output, axis=-1)  # (seq_len, num_heads * d_v)
    
    # Output projection
    W_o = np.random.randn(num_heads * d_v, d_model) * 0.01
    output = concat_heads @ W_o  # (seq_len, d_model)
    
    return output, all_attention_weights


def visualize_attention(attention_weights: np.ndarray, tokens: list):
    """Visualize attention patterns as a heatmap."""
    plt.figure(figsize=(10, 8))
    plt.imshow(attention_weights, cmap='viridis', aspect='auto')
    plt.colorbar(label='Attention Weight')
    plt.xlabel('Key Position')
    plt.ylabel('Query Position')
    plt.title('Self-Attention Weights')
    
    # Add token labels if provided
    if tokens:
        plt.xticks(range(len(tokens)), tokens, rotation=45)
        plt.yticks(range(len(tokens)), tokens)
    
    plt.tight_layout()
    plt.savefig('attention_weights.png', dpi=150)
    print("Saved attention visualization to attention_weights.png")


def main():
    """Run self-attention experiments."""
    
    # Example 1: Simple self-attention
    print("=" * 60)
    print("Example 1: Self-Attention on a Simple Sequence")
    print("=" * 60)
    
    # Create a simple input sequence
    seq_len, d_model = 5, 8
    X = np.random.randn(seq_len, d_model)
    
    # Initialize projection matrices
    d_k = d_v = 4
    np.random.seed(42)
    W_q = np.random.randn(d_model, d_k) * 0.01
    W_k = np.random.randn(d_model, d_k) * 0.01
    W_v = np.random.randn(d_model, d_v) * 0.01
    
    # Compute attention
    output, attention_weights = self_attention(X, W_q, W_k, W_v)
    
    print(f"Input shape: {X.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Attention weights shape: {attention_weights.shape}")
    print(f"\nAttention weights:\n{attention_weights.round(3)}")
    
    # Verify attention weights sum to 1
    row_sums = attention_weights.sum(axis=1)
    print(f"\nRow sums (should be 1.0): {row_sums.round(3)}")
    
    # Example 2: Multi-head attention
    print("\n" + "=" * 60)
    print("Example 2: Multi-Head Attention")
    print("=" * 60)
    
    num_heads = 2
    mha_output, all_attn_weights = multi_head_attention(
        X, num_heads=num_heads, d_model=d_model, d_k=d_k, d_v=d_v
    )
    
    print(f"Multi-head output shape: {mha_output.shape}")
    print(f"Number of attention heads: {num_heads}")
    
    # Example 3: Attention on text-like sequence
    print("\n" + "=" * 60)
    print("Example 3: Attention Visualization")
    print("=" * 60)
    
    tokens = ["The", "cat", "sat", "on", "mat"]
    visualize_attention(attention_weights, tokens)
    
    # Demonstrate key insight: attention captures relationships
    print("\nKey insight:")
    print("Attention weights show which tokens the model focuses on")
    print("when processing each position.")
    print(f"\nWhen processing '{tokens[2]}' (sat), attention to:")
    for i, token in enumerate(tokens):
        print(f"  '{token}': {attention_weights[2, i]:.3f}")


if __name__ == "__main__":
    main()
