"""
Improve the dataset to ensure bank scenarios have stronger training signals.

Strategy:
- For bank scenarios: If DATE/DOB, SSN, or CREDIT_CARD are in ground_truth,
  add them to allowed_bank (if not already there)
- This increases training signal frequency for these PII types
- Restaurant remains unchanged (only EMAIL, PHONE)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from typing import List, Set


def parse_list_str(s: str) -> List[str]:
    """Parse a list-like string into a list of strings."""
    if not isinstance(s, str) or s.strip() == '' or s.strip().lower() == 'nan':
        return []
    s = s.strip('[]').strip('"').strip()
    if not s:
        return []
    return [x.strip() for x in s.split(',') if x.strip()]


def format_list_str(items: List[str]) -> str:
    """Format a list of strings into a list-like string."""
    if not items:
        return '[]'
    return f"[{', '.join(items)}]"


def improve_bank_allowed(ground_truth: List[str], current_bank: List[str]) -> List[str]:
    """
    Improve allowed_bank to include DATE/DOB, SSN, CREDIT_CARD if present in ground_truth.
    
    Rules:
    - Always include EMAIL, PHONE if present in ground_truth
    - Include DATE/DOB if present in ground_truth
    - Include SSN if present in ground_truth
    - Include CREDIT_CARD if present in ground_truth
    - Keep any other PII that's already in allowed_bank
    """
    improved = set(current_bank)  # Start with existing allowed_bank
    
    # Bank should always allow these if present in ground_truth
    bank_should_allow = {'EMAIL', 'PHONE', 'DATE/DOB', 'SSN', 'CREDIT_CARD'}
    
    for pii in ground_truth:
        if pii in bank_should_allow:
            improved.add(pii)
    
    # Sort for consistency (EMAIL, PHONE first, then others)
    order = ['EMAIL', 'PHONE', 'DATE/DOB', 'SSN', 'CREDIT_CARD']
    sorted_list = []
    for pii in order:
        if pii in improved:
            sorted_list.append(pii)
    
    # Add any other PII that was in original allowed_bank but not in our list
    for pii in improved:
        if pii not in sorted_list:
            sorted_list.append(pii)
    
    return sorted_list


def improve_dataset(input_path: str, output_path: str, duplicate_factor: int = 2):
    """
    Improve the dataset by:
    1. Ensuring allowed_bank includes DATE/DOB, SSN, CREDIT_CARD when in ground_truth
    2. Duplicating rows that have these PII types to increase training signal frequency
    """
    df = pd.read_csv(input_path)
    
    print(f"Improving dataset: {input_path}")
    print(f"Output: {output_path}")
    print("="*80)
    
    improvements = {
        'dob_added': 0,
        'ssn_added': 0,
        'cc_added': 0,
        'total_changed': 0,
        'rows_duplicated': 0
    }
    
    # First pass: improve allowed_bank
    for idx, row in df.iterrows():
        gt_str = str(row.get('ground_truth', ''))
        bank_str = str(row.get('allowed_bank', ''))
        
        gt_list = parse_list_str(gt_str)
        bank_list = parse_list_str(bank_str)
        
        original_bank = set(bank_list)
        improved_bank = improve_bank_allowed(gt_list, bank_list)
        
        if set(improved_bank) != original_bank:
            improvements['total_changed'] += 1
            
            if 'DATE/DOB' in improved_bank and 'DATE/DOB' not in original_bank:
                improvements['dob_added'] += 1
            if 'SSN' in improved_bank and 'SSN' not in original_bank:
                improvements['ssn_added'] += 1
            if 'CREDIT_CARD' in improved_bank and 'CREDIT_CARD' not in original_bank:
                improvements['cc_added'] += 1
            
            # Update the row
            df.at[idx, 'allowed_bank'] = format_list_str(improved_bank)
    
    # Second pass: duplicate rows with DATE/DOB, SSN, or CREDIT_CARD
    # Duplicate SSN/CREDIT_CARD rows more aggressively
    rows_dob = []
    rows_ssn_cc = []
    
    for idx, row in df.iterrows():
        gt_str = str(row.get('ground_truth', ''))
        gt_list = parse_list_str(gt_str)
        
        if 'DATE/DOB' in gt_list:
            rows_dob.append(idx)
        if 'SSN' in gt_list or 'CREDIT_CARD' in gt_list:
            rows_ssn_cc.append(idx)
    
    # Duplicate rows
    duplicated_rows = []
    
    # DATE/DOB: use normal duplication
    for idx in rows_dob:
        for _ in range(duplicate_factor - 1):
            duplicated_rows.append(df.iloc[idx].copy())
            improvements['rows_duplicated'] += 1
    
    # SSN/CREDIT_CARD: duplicate more aggressively (3x more)
    ssn_cc_factor = duplicate_factor * 3  # Triple the duplication for SSN/CREDIT_CARD
    for idx in rows_ssn_cc:
        for _ in range(ssn_cc_factor - 1):
            duplicated_rows.append(df.iloc[idx].copy())
            improvements['rows_duplicated'] += 1
    
    # Add duplicated rows to dataframe
    if duplicated_rows:
        df_duplicated = pd.DataFrame(duplicated_rows)
        df = pd.concat([df, df_duplicated], ignore_index=True)
    
    # Save improved dataset
    df.to_csv(output_path, index=False)
    
    print(f"\n✅ Dataset improved!")
    print(f"   Rows modified (allowed_bank): {improvements['total_changed']}")
    print(f"   DATE/DOB added: {improvements['dob_added']}")
    print(f"   SSN added: {improvements['ssn_added']}")
    print(f"   CREDIT_CARD added: {improvements['cc_added']}")
    print(f"   Rows duplicated: {improvements['rows_duplicated']}")
    print(f"   Total rows: {len(df)} (was {len(pd.read_csv(input_path))})")
    print(f"\n📊 New training signal frequencies:")
    
    # Analyze new frequencies
    bank_signals = {}
    total = 0
    for _, row in df.iterrows():
        gt_str = str(row.get('ground_truth', ''))
        bank_str = str(row.get('allowed_bank', ''))
        
        gt_list = parse_list_str(gt_str)
        bank_list = parse_list_str(bank_str)
        
        if gt_list and bank_list:
            total += 1
            for pii in gt_list:
                if pii in bank_list:
                    bank_signals[pii] = bank_signals.get(pii, 0) + 1
    
    for pii in ['EMAIL', 'PHONE', 'DATE/DOB', 'SSN', 'CREDIT_CARD']:
        count = bank_signals.get(pii, 0)
        pct = (count / total * 100) if total > 0 else 0
        print(f"   {pii:<15} {count:>3} times ({pct:>5.1f}%)")
    
    print(f"\n✅ Improved dataset saved to: {output_path}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Improve dataset for better bank training signals')
    parser.add_argument('--input', type=str, default='690-Project-Dataset.csv',
                       help='Input dataset CSV file')
    parser.add_argument('--output', type=str, default='690-Project-Dataset-improved.csv',
                       help='Output dataset CSV file')
    parser.add_argument('--backup', action='store_true',
                       help='Create backup of original file')
    parser.add_argument('--duplicate', type=int, default=2,
                       help='Duplication factor for rows with DATE/DOB, SSN, CREDIT_CARD (default: 2 = double them)')
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    if not input_path.exists():
        input_path = Path("final_project") / args.input
        if not input_path.exists():
            print(f"❌ Dataset not found: {args.input}")
            return
    
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = input_path.parent / output_path
    
    # Create backup if requested
    if args.backup:
        backup_path = input_path.parent / f"{input_path.stem}-backup.csv"
        df_backup = pd.read_csv(input_path)
        df_backup.to_csv(backup_path, index=False)
        print(f"✅ Backup created: {backup_path}")
    
    improve_dataset(str(input_path), str(output_path), duplicate_factor=args.duplicate)


if __name__ == "__main__":
    main()

