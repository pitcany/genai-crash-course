"""
Lab: Compare Tokenization Strategies

Learning objectives:
- Compare BPE, WordPiece, and Unigram tokenization
- Understand tokenizer behavior on different inputs
- Explore failure modes and edge cases
- Analyze vocabulary efficiency

This demonstrates why tokenization matters for LLM performance.
"""

from transformers import (
    AutoTokenizer,
    GPT2TokenizerFast,  # BPE
    BertTokenizerFast,  # WordPiece
)
from typing import List, Tuple
import numpy as np


def analyze_tokenization(text: str, tokenizer, tokenizer_name: str):
    """
    Analyze how a tokenizer processes text.
    
    Args:
        text: Input text
        tokenizer: HuggingFace tokenizer
        tokenizer_name: Name for display
    """
    # Tokenize
    tokens = tokenizer.tokenize(text)
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    
    print(f"\n{tokenizer_name}:")
    print(f"  Text: {text}")
    print(f"  Tokens: {tokens}")
    print(f"  Token IDs: {token_ids}")
    print(f"  Num tokens: {len(tokens)}")
    
    # Decode to show reconstruction
    decoded = tokenizer.decode(token_ids)
    print(f"  Decoded: {decoded}")
    
    return tokens, token_ids


def compare_tokenizers_on_examples():
    """Compare different tokenizers on various text examples."""
    
    # Load tokenizers
    print("=" * 60)
    print("Loading Tokenizers")
    print("=" * 60)
    
    tokenizers = {
        "GPT-2 (BPE)": AutoTokenizer.from_pretrained("gpt2"),
        "BERT (WordPiece)": AutoTokenizer.from_pretrained("bert-base-uncased"),
        "T5 (Unigram)": AutoTokenizer.from_pretrained("t5-small"),
    }
    
    print("Loaded 3 tokenizers with different algorithms")
    
    # Test examples
    examples = [
        # Regular text
        "The quick brown fox jumps over the lazy dog.",
        
        # Rare word
        "I love eating marshmallows.",
        
        # Technical term
        "Transformers use self-attention mechanisms.",
        
        # Multilingual (if applicable)
        "Hello, world! 你好世界",
        
        # Code
        "def hello_world(): print('Hello')",
        
        # Numbers and special characters
        "The price is $19.99 for v2.0-beta",
    ]
    
    for i, text in enumerate(examples, 1):
        print("\n" + "=" * 60)
        print(f"Example {i}")
        print("=" * 60)
        
        results = {}
        for name, tokenizer in tokenizers.items():
            tokens, token_ids = analyze_tokenization(text, tokenizer, name)
            results[name] = len(tokens)
        
        # Compare efficiency
        print("\nTokenization Efficiency:")
        for name, count in sorted(results.items(), key=lambda x: x[1]):
            print(f"  {name}: {count} tokens")


def demonstrate_subword_behavior():
    """Demonstrate how subword tokenization handles rare words."""
    
    print("\n" + "=" * 60)
    print("Subword Tokenization: Rare Words")
    print("=" * 60)
    
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    
    examples = [
        ("common", "cat"),
        ("uncommon", "antidisestablishmentarianism"),
        ("nonsense", "xyzabc123qwerty"),
        ("domain-specific", "SolidGoldMagikarp"),  # Famous GPT-3 glitch token
    ]
    
    for category, word in examples:
        tokens = tokenizer.tokenize(word)
        print(f"\n{category.upper()}: '{word}'")
        print(f"  Tokens: {tokens}")
        print(f"  Count: {len(tokens)}")
        
        if len(tokens) > 5:
            print(f"  ⚠️  Rare word split into {len(tokens)} tokens!")


def demonstrate_multilingual_handling():
    """Demonstrate multilingual tokenization."""
    
    print("\n" + "=" * 60)
    print("Multilingual Tokenization")
    print("=" * 60)
    
    # English-trained tokenizer
    gpt2_tok = AutoTokenizer.from_pretrained("gpt2")
    
    # Multilingual tokenizer
    mbert_tok = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")
    
    texts = [
        ("English", "Hello, world!"),
        ("Spanish", "¡Hola, mundo!"),
        ("Chinese", "你好世界"),
        ("Arabic", "مرحبا بالعالم"),
    ]
    
    for lang, text in texts:
        print(f"\n{lang}: {text}")
        
        gpt2_tokens = gpt2_tok.tokenize(text)
        mbert_tokens = mbert_tok.tokenize(text)
        
        print(f"  GPT-2 (English): {len(gpt2_tokens)} tokens")
        print(f"  mBERT (Multilingual): {len(mbert_tokens)} tokens")
        
        if len(gpt2_tokens) > 2 * len(mbert_tokens):
            print(f"  ⚠️  English tokenizer inefficient on {lang}!")


def demonstrate_context_window_impact():
    """Show how tokenization affects context window usage."""
    
    print("\n" + "=" * 60)
    print("Context Window Impact")
    print("=" * 60)
    
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    
    # Same semantic content, different verbosity
    texts = [
        ("Concise", "ML models learn from data."),
        ("Verbose", "Machine learning models learn patterns from training data."),
        ("Very verbose", "Machine learning models are capable of learning complex patterns from large amounts of training data."),
    ]
    
    for style, text in texts:
        tokens = tokenizer.tokenize(text)
        print(f"\n{style}: {text}")
        print(f"  Tokens: {len(tokens)}")
    
    print("\n💡 Insight: Token count ≠ word count!")
    print("Verbose prompts consume more of your context window.")


def analyze_vocabulary_stats():
    """Analyze tokenizer vocabulary statistics."""
    
    print("\n" + "=" * 60)
    print("Vocabulary Statistics")
    print("=" * 60)
    
    tokenizers = {
        "GPT-2": AutoTokenizer.from_pretrained("gpt2"),
        "BERT": AutoTokenizer.from_pretrained("bert-base-uncased"),
        "T5": AutoTokenizer.from_pretrained("t5-small"),
    }
    
    for name, tokenizer in tokenizers.items():
        vocab_size = tokenizer.vocab_size
        print(f"\n{name}:")
        print(f"  Vocabulary size: {vocab_size:,}")
        
        # Sample some tokens
        sample_ids = np.random.randint(0, min(vocab_size, 100), size=5)
        print(f"  Sample tokens (IDs {sample_ids}):")
        for token_id in sample_ids:
            token = tokenizer.decode([token_id])
            print(f"    {token_id}: '{token}'")


def main():
    """Run tokenization comparison experiments."""
    
    # Compare tokenizers
    compare_tokenizers_on_examples()
    
    # Subword behavior
    demonstrate_subword_behavior()
    
    # Multilingual handling
    demonstrate_multilingual_handling()
    
    # Context window impact
    demonstrate_context_window_impact()
    
    # Vocabulary stats
    analyze_vocabulary_stats()
    
    print("\n" + "=" * 60)
    print("Key Takeaways")
    print("=" * 60)
    print("1. BPE (GPT): Byte-level, handles any text, good for multilingual")
    print("2. WordPiece (BERT): Word-level fallback, good for English")
    print("3. Unigram (T5): Probabilistic, flexible segmentation")
    print("\nFailure modes:")
    print("✗ Rare words get split into many tokens → poor embeddings")
    print("✗ Non-English text inefficient with English tokenizers")
    print("✗ Tokenization affects context window capacity")
    print("\nProduction tip: Match tokenizer to your domain and language!")


if __name__ == "__main__":
    main()
