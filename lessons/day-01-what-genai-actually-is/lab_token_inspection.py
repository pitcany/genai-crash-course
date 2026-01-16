#!/usr/bin/env python3
"""
Day 1 Lab: Inspect Token-Level Behavior

Objective: Load a pretrained model, tokenize input, and inspect logits to
understand how LLMs assign probability to next tokens.

Dependencies:
    pip install torch transformers numpy

What This Demonstrates:
- Tokenization converts text to integer IDs
- The model outputs raw logits (unnormalized scores)
- Softmax converts logits to a probability distribution
- The model is most confident about common continuations (e.g., "Paris")
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import numpy as np


def inspect_token_behavior():
    """Inspect how an LLM assigns probabilities to next tokens"""

    # Load model and tokenizer
    print("Loading model and tokenizer...")
    model_name = "gpt2"  # Small model for speed
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()  # Set to evaluation mode
    print(f"✓ Loaded {model_name}\n")

    # Input text
    text = "The capital of France is"

    # Tokenize
    inputs = tokenizer(text, return_tensors="pt")
    input_ids = inputs["input_ids"]

    print(f"Input text: {text}")
    print(f"Token IDs: {input_ids.tolist()}")
    print(f"Tokens: {[tokenizer.decode([t]) for t in input_ids[0]]}\n")

    # Forward pass (no gradient needed)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

    # Get logits for the last token position (predicting next token)
    last_token_logits = logits[0, -1, :]

    # Convert logits to probabilities
    probs = torch.softmax(last_token_logits, dim=-1)

    # Get top-k most likely next tokens
    top_k = 10
    top_probs, top_indices = torch.topk(probs, top_k)

    print(f"Top {top_k} most likely next tokens:")
    print("=" * 60)
    for i, (prob, idx) in enumerate(zip(top_probs, top_indices), 1):
        token = tokenizer.decode([idx])
        print(f"{i:2d}. '{token:15s}' -> probability: {prob.item():.4f}")

    print("\n" + "=" * 60)

    # Calculate entropy (measure of uncertainty)
    entropy = -torch.sum(probs * torch.log(probs + 1e-10)).item()
    print(f"\nEntropy: {entropy:.4f} nats")
    print("(Lower entropy = more confident prediction)\n")

    # Show some interesting statistics
    print("Distribution Statistics:")
    print(f"  Max probability: {probs.max().item():.4f}")
    print(f"  Median probability: {probs.median().item():.6f}")
    print(f"  Number of tokens with prob > 0.01: {(probs > 0.01).sum().item()}")
    print(f"  Number of tokens with prob > 0.001: {(probs > 0.001).sum().item()}")


def main():
    """Main entry point"""
    print("=" * 60)
    print("Day 1 Lab: Inspect Token-Level Behavior")
    print("=" * 60)
    print()

    inspect_token_behavior()

    print("\n" + "=" * 60)
    print("Lab complete!")
    print("\nKey Takeaways:")
    print("- Token distributions are highly peaked (few tokens dominate)")
    print("- The model is confident about common continuations")
    print("- High probability ≠ correctness (calibration issues)")
    print("- Entropy helps measure model uncertainty")
    print("=" * 60)


if __name__ == "__main__":
    main()
