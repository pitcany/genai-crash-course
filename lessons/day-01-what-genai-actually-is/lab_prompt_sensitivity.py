#!/usr/bin/env python3
"""
Day 1 Mini-Experiment: Prompt Sensitivity

Task: Modify the input prompt and observe how token probabilities change.

Expected Observation: The model's confidence varies by phrasing. Declarative
statements ("The capital of France is") yield higher confidence for "Paris"
than questions.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def test_prompt_sensitivity():
    """Test how prompt phrasing affects model confidence"""

    # Load model and tokenizer
    print("Loading model...")
    model_name = "gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()  # Set to evaluation mode
    print(f"✓ Loaded {model_name}\n")

    # Different phrasings of the same question
    prompts = [
        "The capital of France is",
        "France's capital city is",
        "What is the capital of France?",
        "Paris is the capital of",
    ]

    results = []

    for prompt in prompts:
        # Tokenize
        inputs = tokenizer(prompt, return_tensors="pt")

        # Forward pass
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits

        # Get probabilities for next token
        last_token_logits = logits[0, -1, :]
        probs = torch.softmax(last_token_logits, dim=-1)

        # Get top-5 predictions
        top_k = 5
        top_probs, top_indices = torch.topk(probs, top_k)

        # Store results
        results.append({
            "prompt": prompt,
            "top_tokens": [(tokenizer.decode([idx]), prob.item()) 
                          for prob, idx in zip(top_probs, top_indices)],
            "entropy": -torch.sum(probs * torch.log(probs + 1e-10)).item()
        })

    # Display results
    print("=" * 80)
    print("PROMPT SENSITIVITY ANALYSIS")
    print("=" * 80)
    print()

    for i, result in enumerate(results, 1):
        print(f"Prompt {i}: \"{result['prompt']}\"")
        print(f"Entropy: {result['entropy']:.4f}")
        print("Top 5 predictions:")
        for j, (token, prob) in enumerate(result["top_tokens"], 1):
            print(f"  {j}. '{token:15s}' -> {prob:.4f}")
        print()

    # Analysis
    print("=" * 80)
    print("ANALYSIS")
    print("=" * 80)
    print()

    # Find which prompt has highest confidence for "Paris"
    paris_probs = []
    for result in results:
        # Check if "Paris" is in top predictions
        paris_prob = 0.0
        for token, prob in result["top_tokens"]:
            if "Paris" in token or "paris" in token.lower():
                paris_prob = prob
                break
        paris_probs.append(paris_prob)

    print("Probability of 'Paris' by prompt:")
    for prompt, prob in zip(prompts, paris_probs):
        print(f"  \"{prompt:35s}\" -> {prob:.4f}")

    print()
    print("Key Observations:")
    print("- Declarative statements tend to have lower entropy (more confident)")
    print("- Question format may shift probability distribution")
    print("- Phrasing significantly affects model predictions")
    print("- This is why prompt engineering matters!")


def main():
    """Main entry point"""
    print()
    print("=" * 80)
    print("Day 1 Mini-Experiment: Prompt Sensitivity")
    print("=" * 80)
    print()

    test_prompt_sensitivity()

    print()
    print("=" * 80)
    print("Experiment complete!")
    print("=" * 80)
    print()


if __name__ == "__main__":
    main()
