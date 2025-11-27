"""
Analyze what patterns the model learns for each domain (restaurant vs bank).

This script shows the learned "regex" patterns - which PII types the model
learns to share for each domain.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List

from pipeline.algorithm_registry import AlgorithmRegistry
from common.config import PII_TYPES, NUM_PII, SCENARIO_NAME2ID, SCENARIOS
from common.mdp import build_state


def analyze_learned_patterns(
    algorithm: str,
    model_path: str,
    num_samples: int = 1000
) -> Dict[str, Dict]:
    """
    Analyze what patterns the model learns for each domain.
    
    Returns:
        Dictionary with learned probabilities and patterns for each domain
    """
    # Load model
    algo_config = AlgorithmRegistry.get(algorithm.lower())
    policy = AlgorithmRegistry.create_policy(algorithm.lower())
    
    try:
        policy.load_state_dict(torch.load(model_path, map_location='cpu'))
        print(f"✅ Loaded {algorithm.upper()} model from: {model_path}")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print("💡 Training a model first...")
        return None
    
    policy.eval()
    
    # Collect probabilities for each domain
    results = {
        "restaurant": {"probs": [], "actions": []},
        "bank": {"probs": [], "actions": []}
    }
    
    # Sample different combinations of PII to see patterns
    with torch.no_grad():
        for scenario_name in ["restaurant", "bank"]:
            scenario_id = SCENARIO_NAME2ID[scenario_name]
            
            # Test with all PII present
            present_mask = [1] * NUM_PII  # All PII present
            state = build_state(present_mask, scenario_id)
            
            # Get model predictions
            if algorithm.lower() == 'vanillarl':
                logits = policy(state)
            else:
                logits, _ = policy(state)
            
            probs = torch.sigmoid(logits)[0]  # [NUM_PII]
            probs_list = probs.cpu().tolist()
            
            # Deterministic actions (threshold 0.5)
            actions = (probs >= 0.5).long().tolist()
            
            results[scenario_name]["probs"] = probs_list
            results[scenario_name]["actions"] = actions
            results[scenario_name]["logits"] = logits[0].cpu().tolist()
    
    return results


def print_learned_patterns(results: Dict[str, Dict]):
    """Print the learned patterns in a readable format."""
    
    print("\n" + "="*80)
    print("LEARNED PATTERNS (Generalized Regex) for Each Domain")
    print("="*80)
    
    for domain in ["restaurant", "bank"]:
        print(f"\n📊 {domain.upper()} Domain:")
        print("-" * 80)
        
        probs = results[domain]["probs"]
        actions = results[domain]["actions"]
        logits = results[domain].get("logits", [0] * len(probs))
        
        # Sort by probability (descending)
        pii_with_data = list(zip(PII_TYPES, logits, probs, actions))
        pii_with_data.sort(key=lambda x: x[2], reverse=True)
        
        print(f"\n{'PII Type':<20} {'Logit':<12} {'Probability':<15} {'Action':<10} {'Decision'}")
        print("-" * 80)
        
        shared_pii = []
        not_shared_pii = []
        
        for pii_type, logit, prob, action in pii_with_data:
            decision = "✅ SHARE" if action == 1 else "❌ DON'T SHARE"
            logit_str = f"{logit:.3f}"
            prob_str = f"{prob:.3f}"
            
            print(f"{pii_type:<20} {logit_str:<12} {prob_str:<15} {action:<10} {decision}")
            
            if action == 1:
                shared_pii.append(pii_type)
            else:
                not_shared_pii.append(pii_type)
        
        # Print learned regex pattern
        print("\n" + "─" * 80)
        print(f"🎯 Learned Pattern (Regex) for {domain.upper()}:")
        print("─" * 80)
        
        if shared_pii:
            print(f"✅ SHARE: {', '.join(shared_pii)}")
        else:
            print("✅ SHARE: (none)")
        
        if not_shared_pii:
            print(f"❌ DON'T SHARE: {', '.join(not_shared_pii)}")
        else:
            print("❌ DON'T SHARE: (none)")
        
        # Print as regex-like pattern
        print(f"\n📝 Regex Pattern: {' | '.join(shared_pii) if shared_pii else '(none)'}")
    
    print("\n" + "="*80)
    print("Summary: Model learns domain-specific sharing rules")
    print("="*80)


def compare_domains(results: Dict[str, Dict]):
    """Compare what's shared in restaurant vs bank."""
    
    print("\n" + "="*80)
    print("DOMAIN COMPARISON")
    print("="*80)
    
    rest_actions = results["restaurant"]["actions"]
    bank_actions = results["bank"]["actions"]
    
    rest_shared = [PII_TYPES[i] for i, a in enumerate(rest_actions) if a == 1]
    bank_shared = [PII_TYPES[i] for i, a in enumerate(bank_actions) if a == 1]
    
    print(f"\nRestaurant shares: {', '.join(rest_shared) if rest_shared else '(none)'}")
    print(f"Bank shares: {', '.join(bank_shared) if bank_shared else '(none)'}")
    
    # Differences
    only_rest = set(rest_shared) - set(bank_shared)
    only_bank = set(bank_shared) - set(rest_shared)
    both = set(rest_shared) & set(bank_shared)
    
    print(f"\n🔍 Differences:")
    if only_rest:
        print(f"  Only in Restaurant: {', '.join(only_rest)}")
    if only_bank:
        print(f"  Only in Bank: {', '.join(only_bank)}")
    if both:
        print(f"  Shared by both: {', '.join(both)}")
    
    print("\n" + "="*80)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Analyze learned patterns for each domain')
    parser.add_argument('--algorithm', type=str, default='grpo',
                       choices=AlgorithmRegistry.list_algorithms(),
                       help='Algorithm to analyze')
    parser.add_argument('--model', type=str, default='models/grpo_model.pt',
                       help='Path to trained model file')
    
    args = parser.parse_args()
    
    # Check if model exists
    model_path = Path(args.model)
    if not model_path.exists():
        model_path = Path("final_project") / args.model
        if not model_path.exists():
            print(f"❌ Model not found: {args.model}")
            print("💡 Train a model first using: python pipeline/train.py --algorithm grpo")
            return
    
    # Analyze patterns
    results = analyze_learned_patterns(args.algorithm, str(model_path))
    
    if results:
        print_learned_patterns(results)
        compare_domains(results)
    else:
        print("\n💡 To train a model, run:")
        print(f"   python pipeline/train.py --algorithm {args.algorithm}")


if __name__ == "__main__":
    main()

