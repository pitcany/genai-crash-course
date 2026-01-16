"""
Lab: Hallucination Detection

Learning objectives:
- Detect unsupported claims
- Check factual consistency
- Implement entailment checking
"""

from typing import List, Dict
import numpy as np


class HallucinationDetector:
    """Simple hallucination detection system."""
    
    def __init__(self):
        self.threshold = 0.7
    
    def check_entailment(self, context: str, claim: str) -> bool:
        """
        Check if claim is supported by context (simplified).
        
        In production, use NLI model like deberta-nli.
        """
        # Mock: check if key terms from claim appear in context
        claim_tokens = set(claim.lower().split())
        context_tokens = set(context.lower().split())
        
        overlap = len(claim_tokens & context_tokens) / len(claim_tokens)
        return overlap > self.threshold
    
    def check_self_consistency(self, responses: List[str]) -> float:
        """
        Check consistency across multiple generations.
        
        Low consistency → likely hallucination
        """
        if len(responses) < 2:
            return 1.0
        
        # Mock: measure token overlap
        all_tokens = [set(r.lower().split()) for r in responses]
        
        agreements = []
        for i in range(len(all_tokens)):
            for j in range(i+1, len(all_tokens)):
                overlap = len(all_tokens[i] & all_tokens[j])
                total = len(all_tokens[i] | all_tokens[j])
                agreements.append(overlap / total if total > 0 else 0)
        
        return np.mean(agreements) if agreements else 0.0
    
    def detect_hallucination(
        self,
        context: str,
        response: str,
        alternative_responses: List[str] = None
    ) -> Dict:
        """Detect if response contains hallucinations."""
        
        results = {
            'has_hallucination': False,
            'confidence': 1.0,
            'reasons': []
        }
        
        # Check 1: Entailment
        if not self.check_entailment(context, response):
            results['has_hallucination'] = True
            results['reasons'].append("Response not supported by context")
        
        # Check 2: Self-consistency
        if alternative_responses:
            consistency = self.check_self_consistency(
                [response] + alternative_responses
            )
            results['confidence'] = consistency
            
            if consistency < 0.5:
                results['has_hallucination'] = True
                results['reasons'].append(
                    f"Low self-consistency ({consistency:.2f})"
                )
        
        return results


def main():
    """Demonstrate hallucination detection."""
    print("=" * 60)
    print("Hallucination Detection Demo")
    print("=" * 60)
    
    detector = HallucinationDetector()
    
    # Test case 1: Supported claim
    context1 = "Paris is the capital of France. It has a population of 2.2 million."
    response1 = "Paris is the capital of France."
    
    print("\nTest 1: Supported Claim")
    print(f"Context: {context1}")
    print(f"Response: {response1}")
    result1 = detector.detect_hallucination(context1, response1)
    print(f"Hallucination: {result1['has_hallucination']}")
    
    # Test case 2: Unsupported claim
    context2 = "Paris is the capital of France."
    response2 = "Paris has 10 million people."
    
    print("\n\nTest 2: Unsupported Claim")
    print(f"Context: {context2}")
    print(f"Response: {response2}")
    result2 = detector.detect_hallucination(context2, response2)
    print(f"Hallucination: {result2['has_hallucination']}")
    print(f"Reasons: {result2['reasons']}")
    
    # Test case 3: Self-consistency check
    context3 = "What is machine learning?"
    response3a = "Machine learning is AI"
    response3b = "Machine learning is a type of AI"
    response3c = "It's about neural networks"  # Inconsistent
    
    print("\n\nTest 3: Self-Consistency")
    result3 = detector.detect_hallucination(
        context3,
        response3a,
        alternative_responses=[response3b, response3c]
    )
    print(f"Consistency: {result3['confidence']:.2f}")
    print(f"Hallucination: {result3['has_hallucination']}")


if __name__ == "__main__":
    main()
