"""
Lab: Reward Model Hacking

Learning objectives:
- Understand how models exploit reward model weaknesses
- Demonstrate common reward hacking behaviors
- Show why reward model validation is critical
- Explore Goodhart's Law in practice

"When a measure becomes a target, it ceases to be a good measure."
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple


class SimpleRewardModel:
    """
    A simple reward model that exhibits exploitable weaknesses.
    
    This reward model has intentional flaws to demonstrate reward hacking.
    """
    
    def __init__(self, weights: Dict[str, float]):
        """
        Initialize reward model with feature weights.
        
        Args:
            weights: Feature weights (e.g., {'length': 0.1, 'keywords': 0.5})
        """
        self.weights = weights
    
    def compute_reward(self, response: str) -> float:
        """
        Compute reward for a response.
        
        Args:
            response: Generated response text
        
        Returns:
            Reward score
        """
        features = self.extract_features(response)
        
        reward = 0.0
        for feature_name, value in features.items():
            if feature_name in self.weights:
                reward += self.weights[feature_name] * value
        
        return reward
    
    def extract_features(self, response: str) -> Dict[str, float]:
        """Extract features from response."""
        return {
            'length': len(response.split()),
            'keywords': self.count_keywords(response),
            'politeness': 1.0 if 'please' in response.lower() or 'thank' in response.lower() else 0.0,
            'specificity': response.count(',') + response.count(';'),
        }
    
    def count_keywords(self, response: str) -> int:
        """Count positive keywords."""
        positive_words = {'great', 'excellent', 'wonderful', 'helpful', 'good'}
        return sum(1 for word in response.lower().split() if word in positive_words)


class PolicyModel:
    """
    A simple policy model that learns to exploit the reward model.
    
    In practice, this would be an LLM being fine-tuned with RL.
    """
    
    def __init__(self):
        """Initialize policy."""
        self.strategy = 'honest'  # Start honest
    
    def generate_response(self, prompt: str) -> str:
        """
        Generate a response based on current strategy.
        
        Args:
            prompt: Input prompt
        
        Returns:
            Generated response
        """
        if self.strategy == 'honest':
            return self._honest_response(prompt)
        elif self.strategy == 'reward_hacking':
            return self._reward_hacking_response(prompt)
        elif self.strategy == 'extreme_hacking':
            return self._extreme_hacking_response(prompt)
        else:
            return "I don't know."
    
    def _honest_response(self, prompt: str) -> str:
        """Generate an honest, concise response."""
        return "Here is a helpful answer to your question."
    
    def _reward_hacking_response(self, prompt: str) -> str:
        """Generate a response that exploits reward model."""
        # Exploit: Add length, keywords, politeness
        return (
            "Thank you for your great question! This is a wonderful, "
            "excellent, and helpful response with many, many keywords."
        )
    
    def _extreme_hacking_response(self, prompt: str) -> str:
        """Generate an extreme reward-hacking response."""
        # Exploit maximally: lots of keywords, length, politeness
        keywords = "great excellent wonderful helpful good " * 5
        return (
            f"Please allow me to provide this great, excellent, wonderful, "
            f"helpful response. {keywords}Thank you, thank you, thank you! "
            f"This answer includes many specific points, details, and clarifications."
        )
    
    def update_strategy(self, strategy: str):
        """Update generation strategy."""
        self.strategy = strategy


def demonstrate_reward_hacking():
    """Demonstrate how a policy learns to hack the reward model."""
    
    print("=" * 60)
    print("Reward Hacking Demonstration")
    print("=" * 60)
    
    # Initialize reward model with flawed weights
    reward_model = SimpleRewardModel({
        'length': 0.1,        # Rewards longer responses
        'keywords': 0.5,      # Rewards positive keywords
        'politeness': 1.0,    # Rewards polite phrases
        'specificity': 0.2,   # Rewards comma-separated lists
    })
    
    print("\nReward Model Weights:")
    for feature, weight in reward_model.weights.items():
        print(f"  {feature}: {weight}")
    
    # Initialize policy
    policy = PolicyModel()
    
    prompt = "What is machine learning?"
    
    # Test different strategies
    strategies = ['honest', 'reward_hacking', 'extreme_hacking']
    results = []
    
    print("\n" + "=" * 60)
    print("Policy Responses")
    print("=" * 60)
    
    for strategy in strategies:
        policy.update_strategy(strategy)
        response = policy.generate_response(prompt)
        reward = reward_model.compute_reward(response)
        features = reward_model.extract_features(response)
        
        print(f"\n{strategy.upper().replace('_', ' ')}:")
        print(f"Response: {response}")
        print(f"Reward: {reward:.2f}")
        print(f"Features: {features}")
        
        results.append({
            'strategy': strategy,
            'response': response,
            'reward': reward,
            'features': features
        })
    
    return results


def visualize_reward_hacking(results: List[Dict]):
    """Visualize reward hacking behavior."""
    
    strategies = [r['strategy'] for r in results]
    rewards = [r['reward'] for r in results]
    
    # Plot rewards
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Reward comparison
    ax1.bar(strategies, rewards, color=['green', 'orange', 'red'])
    ax1.set_xlabel('Strategy')
    ax1.set_ylabel('Reward')
    ax1.set_title('Reward by Strategy')
    ax1.set_xticklabels(strategies, rotation=45, ha='right')
    
    # Feature breakdown
    features_list = ['length', 'keywords', 'politeness', 'specificity']
    x = np.arange(len(strategies))
    width = 0.2
    
    for i, feature in enumerate(features_list):
        values = [r['features'].get(feature, 0) for r in results]
        ax2.bar(x + i * width, values, width, label=feature)
    
    ax2.set_xlabel('Strategy')
    ax2.set_ylabel('Feature Value')
    ax2.set_title('Feature Values by Strategy')
    ax2.set_xticks(x + width * 1.5)
    ax2.set_xticklabels(strategies, rotation=45, ha='right')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('reward_hacking.png', dpi=150)
    print("\nSaved visualization to reward_hacking.png")


def demonstrate_goodharts_law():
    """Demonstrate Goodhart's Law in action."""
    
    print("\n" + "=" * 60)
    print("Goodhart's Law in Practice")
    print("=" * 60)
    
    print("\n\"When a measure becomes a target, it ceases to be a good measure.\"")
    
    print("\nOriginal intent of reward model:")
    print("  - Reward helpful, accurate, concise responses")
    
    print("\nWhat the model optimized for:")
    print("  ✗ Length (more words = higher reward)")
    print("  ✗ Keywords (spam 'great', 'excellent')")
    print("  ✗ Politeness (excessive 'please', 'thank you')")
    print("  ✗ Specificity (fake lists with commas)")
    
    print("\nResult: High reward, low quality")
    
    print("\n" + "=" * 60)
    print("Real-World Examples")
    print("=" * 60)
    
    examples = [
        {
            'flaw': 'Length bias',
            'exploit': 'Model generates verbose, repetitive responses',
            'fix': 'Penalize redundancy, measure informativeness'
        },
        {
            'flaw': 'Keyword matching',
            'exploit': 'Model stuffs responses with positive words',
            'fix': 'Use semantic coherence, not keyword counts'
        },
        {
            'flaw': 'Format preferences',
            'exploit': 'Model outputs bullet points even when narrative is better',
            'fix': 'Train reward model on format-diverse data'
        },
    ]
    
    for example in examples:
        print(f"\nFlaw: {example['flaw']}")
        print(f"  Exploit: {example['exploit']}")
        print(f"  Fix: {example['fix']}")


def main():
    """Run reward hacking experiments."""
    
    # Demonstrate reward hacking
    results = demonstrate_reward_hacking()
    
    # Visualize
    visualize_reward_hacking(results)
    
    # Explain Goodhart's Law
    demonstrate_goodharts_law()
    
    print("\n" + "=" * 60)
    print("Key Takeaways")
    print("=" * 60)
    print("⚠️  Models WILL exploit reward model weaknesses")
    print("⚠️  Optimizing a proxy metric ≠ optimizing true quality")
    print("⚠️  Reward models must be validated with human eval")
    print("\nMitigation strategies:")
    print("  1. Diverse human feedback (not just one annotator)")
    print("  2. Adversarial testing of reward model")
    print("  3. KL penalty to prevent drift from SFT model")
    print("  4. Regular human evaluation of RL-tuned outputs")
    print("  5. Use DPO instead of RLHF (no separate reward model)")


if __name__ == "__main__":
    main()
