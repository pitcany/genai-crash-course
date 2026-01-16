"""
Lab: Temperature Exploration

Learning objectives:
- Understand temperature's effect on generation
- Visualize probability distributions
- Find optimal temperature for different tasks
"""

import numpy as np
import matplotlib.pyplot as plt


def plot_temperature_effect(logits: np.ndarray, temperatures: List[float]):
    """Visualize how temperature affects probability distribution."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    
    for idx, temp in enumerate(temperatures):
        if temp == 0:
            probs = np.zeros_like(logits)
            probs[np.argmax(logits)] = 1.0
        else:
            scaled_logits = logits / temp
            exp_logits = np.exp(scaled_logits - np.max(scaled_logits))
            probs = exp_logits / exp_logits.sum()
        
        axes[idx].bar(range(len(probs)), probs)
        axes[idx].set_title(f'Temperature = {temp}')
        axes[idx].set_xlabel('Token')
        axes[idx].set_ylabel('Probability')
    
    plt.tight_layout()
    plt.savefig('temperature_effect.png', dpi=150)
    print("Saved plot to temperature_effect.png")


def main():
    """Explore temperature effects."""
    print("Temperature Exploration\n")
    
    # Create mock logits with one dominant token
    np.random.seed(42)
    logits = np.random.randn(20)
    logits[0] = 3.0  # Make first token most likely
    
    temperatures = [0.0, 0.3, 0.7, 1.0, 1.5, 2.0]
    
    print("Temperature effects:")
    print("  0.0: Deterministic (greedy)")
    print("  0.3: Focused, reliable")
    print("  0.7: Balanced")
    print("  1.0: Natural distribution")
    print("  1.5: Creative")
    print("  2.0: Very random\n")
    
    plot_temperature_effect(logits, temperatures)


if __name__ == "__main__":
    main()
