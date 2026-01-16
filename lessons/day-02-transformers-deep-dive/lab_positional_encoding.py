"""
Lab: Positional Encodings

Learning objectives:
- Understand why transformers need positional information
- Implement sinusoidal positional encodings
- Explore learned vs. fixed positional encodings
- Understand RoPE (Rotary Position Embeddings)

Positional encodings add sequence order information to the model.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional


def sinusoidal_positional_encoding(
    seq_len: int,
    d_model: int,
    base: int = 10000
) -> np.ndarray:
    """
    Generate sinusoidal positional encodings.
    
    PE(pos, 2i)   = sin(pos / base^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / base^(2i/d_model))
    
    Args:
        seq_len: Maximum sequence length
        d_model: Model dimension (must be even)
        base: Base for frequency scaling (typically 10000)
    
    Returns:
        pos_encoding: Positional encodings (seq_len, d_model)
    """
    assert d_model % 2 == 0, "d_model must be even"
    
    # Create position and dimension indices
    position = np.arange(seq_len)[:, np.newaxis]  # (seq_len, 1)
    div_term = np.exp(
        np.arange(0, d_model, 2) * -(np.log(base) / d_model)
    )  # (d_model/2,)
    
    # Compute sinusoidal encodings
    pos_encoding = np.zeros((seq_len, d_model))
    pos_encoding[:, 0::2] = np.sin(position * div_term)  # Even indices
    pos_encoding[:, 1::2] = np.cos(position * div_term)  # Odd indices
    
    return pos_encoding


def learned_positional_encoding(
    seq_len: int,
    d_model: int,
    seed: Optional[int] = 42
) -> np.ndarray:
    """
    Initialize learned positional encodings (random initialization).
    
    In practice, these would be learned during training.
    
    Args:
        seq_len: Maximum sequence length
        d_model: Model dimension
        seed: Random seed for reproducibility
    
    Returns:
        pos_encoding: Initialized positional embeddings (seq_len, d_model)
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Initialize with small random values
    pos_encoding = np.random.randn(seq_len, d_model) * 0.01
    
    return pos_encoding


def rotary_positional_encoding(
    seq_len: int,
    d_model: int,
    base: int = 10000
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute rotation matrices for RoPE (simplified version).
    
    RoPE applies rotation to query and key vectors based on position.
    
    Args:
        seq_len: Maximum sequence length
        d_model: Model dimension (must be even)
        base: Base for frequency scaling
    
    Returns:
        cos_cached: Cosine rotation cache (seq_len, d_model)
        sin_cached: Sine rotation cache (seq_len, d_model)
    """
    assert d_model % 2 == 0, "d_model must be even"
    
    # Compute inverse frequencies
    inv_freq = 1.0 / (base ** (np.arange(0, d_model, 2) / d_model))
    
    # Compute position * frequency
    position = np.arange(seq_len)[:, np.newaxis]
    freqs = position * inv_freq[np.newaxis, :]  # (seq_len, d_model/2)
    
    # Expand to full dimension
    emb = np.concatenate([freqs, freqs], axis=-1)  # (seq_len, d_model)
    
    cos_cached = np.cos(emb)
    sin_cached = np.sin(emb)
    
    return cos_cached, sin_cached


def visualize_positional_encodings(pos_encoding: np.ndarray, title: str = "Positional Encodings"):
    """Visualize positional encodings as a heatmap."""
    plt.figure(figsize=(12, 6))
    plt.imshow(pos_encoding.T, cmap='RdBu', aspect='auto', vmin=-1, vmax=1)
    plt.colorbar(label='Encoding Value')
    plt.xlabel('Position')
    plt.ylabel('Dimension')
    plt.title(title)
    plt.tight_layout()
    return plt


def compare_encodings(seq_len: int = 50, d_model: int = 64):
    """Compare different positional encoding schemes."""
    
    # Generate encodings
    sinusoidal = sinusoidal_positional_encoding(seq_len, d_model)
    learned = learned_positional_encoding(seq_len, d_model)
    rope_cos, rope_sin = rotary_positional_encoding(seq_len, d_model)
    
    # Visualize
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Sinusoidal
    im1 = axes[0, 0].imshow(sinusoidal.T, cmap='RdBu', aspect='auto', vmin=-1, vmax=1)
    axes[0, 0].set_title('Sinusoidal Positional Encoding')
    axes[0, 0].set_xlabel('Position')
    axes[0, 0].set_ylabel('Dimension')
    plt.colorbar(im1, ax=axes[0, 0])
    
    # Learned
    im2 = axes[0, 1].imshow(learned.T, cmap='RdBu', aspect='auto')
    axes[0, 1].set_title('Learned Positional Encoding (Random Init)')
    axes[0, 1].set_xlabel('Position')
    axes[0, 1].set_ylabel('Dimension')
    plt.colorbar(im2, ax=axes[0, 1])
    
    # RoPE cos
    im3 = axes[1, 0].imshow(rope_cos.T, cmap='RdBu', aspect='auto', vmin=-1, vmax=1)
    axes[1, 0].set_title('RoPE - Cosine Cache')
    axes[1, 0].set_xlabel('Position')
    axes[1, 0].set_ylabel('Dimension')
    plt.colorbar(im3, ax=axes[1, 0])
    
    # RoPE sin
    im4 = axes[1, 1].imshow(rope_sin.T, cmap='RdBu', aspect='auto', vmin=-1, vmax=1)
    axes[1, 1].set_title('RoPE - Sine Cache')
    axes[1, 1].set_xlabel('Position')
    axes[1, 1].set_ylabel('Dimension')
    plt.colorbar(im4, ax=axes[1, 1])
    
    plt.tight_layout()
    plt.savefig('positional_encodings_comparison.png', dpi=150)
    print("Saved comparison to positional_encodings_comparison.png")


def demonstrate_properties():
    """Demonstrate key properties of sinusoidal encodings."""
    
    print("=" * 60)
    print("Property 1: Relative Position Encoding")
    print("=" * 60)
    
    seq_len, d_model = 100, 64
    pe = sinusoidal_positional_encoding(seq_len, d_model)
    
    # Show that relative positions have consistent dot products
    pos_10 = pe[10]
    pos_20 = pe[20]
    pos_30 = pe[30]
    
    # Distance of 10 positions
    sim_10_20 = np.dot(pos_10, pos_20)
    sim_20_30 = np.dot(pos_20, pos_30)
    
    print(f"Similarity PE[10] · PE[20] = {sim_10_20:.4f}")
    print(f"Similarity PE[20] · PE[30] = {sim_20_30:.4f}")
    print(f"Difference: {abs(sim_10_20 - sim_20_30):.6f}")
    print("\nSinusoidal encodings have consistent relative position information!")
    
    print("\n" + "=" * 60)
    print("Property 2: Frequency Spectrum")
    print("=" * 60)
    
    # Plot frequency spectrum for a few dimensions
    fig, ax = plt.subplots(figsize=(12, 4))
    for dim in [0, d_model//4, d_model//2, 3*d_model//4]:
        ax.plot(pe[:50, dim], label=f'Dim {dim}', alpha=0.7)
    
    ax.set_xlabel('Position')
    ax.set_ylabel('Encoding Value')
    ax.set_title('Sinusoidal Encoding Frequencies (Different Dimensions)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('encoding_frequencies.png', dpi=150)
    print("Saved frequency plot to encoding_frequencies.png")
    
    print("\nLower dimensions oscillate faster (high frequency)")
    print("Higher dimensions oscillate slower (low frequency)")
    print("This allows encoding both local and long-range position information!")


def main():
    """Run positional encoding experiments."""
    
    # Basic demonstration
    seq_len, d_model = 20, 16
    
    print("=" * 60)
    print("Generating Positional Encodings")
    print("=" * 60)
    
    pe = sinusoidal_positional_encoding(seq_len, d_model)
    print(f"Shape: {pe.shape}")
    print(f"\nFirst 5 positions, first 8 dimensions:")
    print(pe[:5, :8].round(3))
    
    # Demonstrate properties
    print("\n")
    demonstrate_properties()
    
    # Compare different encoding schemes
    print("\n" + "=" * 60)
    print("Comparing Encoding Schemes")
    print("=" * 60)
    compare_encodings(seq_len=100, d_model=64)
    
    print("\n" + "=" * 60)
    print("Key Takeaways")
    print("=" * 60)
    print("1. Sinusoidal: Fixed, generalizes to unseen lengths, relative position info")
    print("2. Learned: Flexible, but limited to training length")
    print("3. RoPE: Best of both worlds - relative position via rotation")
    print("\nModern models (LLaMA, GPT-NeoX) use RoPE or variants like ALiBi")


if __name__ == "__main__":
    main()
