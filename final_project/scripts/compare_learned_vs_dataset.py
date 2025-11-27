"""
Compare what the model learned vs what the dataset says should be shared.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from collections import Counter
import torch

from pipeline.algorithm_registry import AlgorithmRegistry
from common.config import PII_TYPES, NUM_PII, SCENARIO_NAME2ID
from common.mdp import build_state


def analyze_dataset_patterns(dataset_path: str):
    """Analyze what the dataset says should be shared for each domain."""
    df = pd.read_csv(dataset_path)
    
    rest_allowed = []
    bank_allowed = []
    
    for _, row in df.iterrows():
        rest = str(row.get('allowed_restaurant', '')).strip('[]').strip('"')
        bank = str(row.get('allowed_bank', '')).strip('[]').strip('"')
        
        if rest and rest != 'nan':
            rest_allowed.extend([x.strip() for x in rest.split(',') if x.strip()])
        if bank and bank != 'nan':
            bank_allowed.extend([x.strip() for x in bank.split(',') if x.strip()])
    
    rest_counter = Counter(rest_allowed)
    bank_counter = Counter(bank_allowed)
    
    # Get all unique PII types that appear in the dataset (not just >10%)
    rest_unique = set(rest_allowed)
    bank_unique = set(bank_allowed)
    
    return {
        "restaurant": {"all": rest_counter, "common": sorted(rest_unique)},
        "bank": {"all": bank_counter, "common": sorted(bank_unique)}
    }


def analyze_model_patterns(algorithm: str, model_path: str):
    """Analyze what the model learned."""
    algo_config = AlgorithmRegistry.get(algorithm.lower())
    policy = AlgorithmRegistry.create_policy(algorithm.lower())
    
    try:
        policy.load_state_dict(torch.load(model_path, map_location='cpu'))
    except:
        return None
    
    policy.eval()
    
    results = {}
    with torch.no_grad():
        for domain in ["restaurant", "bank"]:
            scenario_id = SCENARIO_NAME2ID[domain]
            present_mask = [1] * NUM_PII
            state = build_state(present_mask, scenario_id)
            
            if algorithm.lower() == 'vanillarl':
                logits = policy(state)
            else:
                logits, _ = policy(state)
            
            probs = torch.sigmoid(logits)[0]
            actions = (probs >= 0.5).long().tolist()
            
            shared = [PII_TYPES[i] for i, a in enumerate(actions) if a == 1]
            results[domain] = shared
    
    return results


def main():
    dataset_path = "690-Project-Dataset.csv"
    model_path = "models/grpo_model.pt"
    
    print("="*80)
    print("COMPARISON: Model Learned Patterns vs Dataset Patterns")
    print("="*80)
    
    # Analyze dataset - get actual allowed PII types
    dataset_patterns = analyze_dataset_patterns(dataset_path)
    
    # Analyze model
    model_patterns = analyze_model_patterns("grpo", model_path)
    
    if not model_patterns:
        print("\n❌ Could not load model. Train first using:")
        print("   python pipeline/train.py --algorithm grpo")
        return
    
    # Expected patterns based on dataset
    expected = {
        "restaurant": {"EMAIL", "PHONE"},  # Restaurant only allows EMAIL and PHONE
        "bank": {"EMAIL", "PHONE", "DATE/DOB", "SSN", "CREDIT_CARD"}  # Bank allows these 5
    }
    
    # Compare
    for domain in ["restaurant", "bank"]:
        print(f"\n{'='*80}")
        print(f"📊 {domain.upper()} Domain")
        print("="*80)
        
        dataset_common = dataset_patterns[domain]["common"]
        model_shared = set(model_patterns[domain])
        expected_set = expected[domain]
        
        print(f"\n📋 Dataset pattern (all unique PII types): {', '.join(sorted(dataset_common))}")
        print(f"✅ Expected pattern: {', '.join(sorted(expected_set))}")
        print(f"🤖 Model learned: {', '.join(sorted(model_shared))}")
        
        # Check what's missing
        missing = expected_set - model_shared
        extra = model_shared - expected_set
        
        if missing:
            print(f"⚠️  Model MISSING: {', '.join(sorted(missing))}")
        if extra:
            print(f"➕ Model EXTRA: {', '.join(sorted(extra))}")
        
        if not missing and not extra:
            print("✅ Perfect match!")
        
        # Show frequencies
        print(f"\n📊 Dataset frequencies:")
        for pii in sorted(expected_set):
            count = dataset_patterns[domain]["all"].get(pii, 0)
            print(f"  {pii}: {count} times")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    main()

