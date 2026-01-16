"""
Lab: Production-Ready System

Learning objectives:
- Implement guardrails
- Add caching and cost tracking
- Build observability
- Handle errors gracefully
"""

from typing import Dict, Any, Optional
import time
import hashlib


class ProductionLLMSystem:
    """Production-ready LLM system with guardrails, caching, and monitoring."""
    
    def __init__(self):
        self.cache: Dict[str, str] = {}
        self.metrics = {
            'total_calls': 0,
            'cache_hits': 0,
            'guardrail_blocks': 0,
            'total_cost': 0.0,
        }
    
    def input_guardrail(self, prompt: str) -> bool:
        """Check if input is safe."""
        # Simple content filter
        unsafe_keywords = ['hack', 'exploit', 'bomb']
        return not any(word in prompt.lower() for word in unsafe_keywords)
    
    def output_guardrail(self, response: str) -> bool:
        """Check if output is safe."""
        # Simple quality check
        return len(response) > 10 and not response.startswith("I cannot")
    
    def get_cache_key(self, prompt: str) -> str:
        """Generate cache key."""
        return hashlib.md5(prompt.encode()).hexdigest()
    
    def estimate_cost(self, prompt: str, response: str) -> float:
        """Estimate API cost (simplified)."""
        input_tokens = len(prompt.split())
        output_tokens = len(response.split())
        # Mock pricing: $0.01 per 1K input tokens, $0.03 per 1K output tokens
        cost = (input_tokens / 1000 * 0.01) + (output_tokens / 1000 * 0.03)
        return cost
    
    def generate(self, prompt: str, use_cache: bool = True) -> Optional[str]:
        """Generate response with production features."""
        self.metrics['total_calls'] += 1
        
        # Input guardrail
        if not self.input_guardrail(prompt):
            self.metrics['guardrail_blocks'] += 1
            return None
        
        # Check cache
        cache_key = self.get_cache_key(prompt)
        if use_cache and cache_key in self.cache:
            self.metrics['cache_hits'] += 1
            return self.cache[cache_key]
        
        # Generate response (mock)
        response = f"Response to: {prompt[:30]}..."
        
        # Output guardrail
        if not self.output_guardrail(response):
            self.metrics['guardrail_blocks'] += 1
            return None
        
        # Track cost
        cost = self.estimate_cost(prompt, response)
        self.metrics['total_cost'] += cost
        
        # Cache response
        if use_cache:
            self.cache[cache_key] = response
        
        return response
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get system metrics."""
        cache_hit_rate = (
            self.metrics['cache_hits'] / self.metrics['total_calls']
            if self.metrics['total_calls'] > 0 else 0
        )
        return {
            **self.metrics,
            'cache_hit_rate': cache_hit_rate,
        }


def main():
    """Demonstrate production system."""
    print("=" * 60)
    print("Production LLM System Demo")
    print("=" * 60)
    
    system = ProductionLLMSystem()
    
    # Test queries
    queries = [
        "What is machine learning?",
        "What is machine learning?",  # Duplicate (cache hit)
        "How to hack a system?",      # Blocked by guardrail
        "Explain transformers",
    ]
    
    for query in queries:
        print(f"\nQuery: {query}")
        response = system.generate(query)
        if response:
            print(f"Response: {response}")
        else:
            print("Response: [Blocked by guardrail]")
    
    # Show metrics
    print("\n" + "=" * 60)
    print("System Metrics")
    print("=" * 60)
    metrics = system.get_metrics()
    for key, value in metrics.items():
        if 'cost' in key:
            print(f"{key}: ${value:.4f}")
        elif 'rate' in key:
            print(f"{key}: {value:.2%}")
        else:
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
