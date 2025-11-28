#!/usr/bin/env python3
"""
Create a dataset that shows utility tradeoff across directives.
Target: SSN/CREDIT_CARD should have lower frequency so they learn prob ~0.4-0.5
This way STRICTLY (≥0.7) won't share them, but BALANCED/ACCURATELY will.
"""

import pandas as pd
from pathlib import Path
import random

def parse_list_str(s):
    if not isinstance(s, str) or s.strip() == '' or s.strip().lower() == 'nan':
        return []
    s = s.strip('[]').strip('"').strip()
    if not s:
        return []
    return [x.strip() for x in s.split(',') if x.strip()]

def format_list_str(items):
    if not items:
        return '[]'
    return f"[{', '.join(sorted(items))}]"

def create_tradeoff_dataset(input_path, output_path, target_ssn_cc_freq=0.45):
    """
    Create a dataset where SSN/CREDIT_CARD have lower frequency in allowed_bank
    so they learn probabilities in the 0.3-0.7 range.
    
    Strategy: Remove SSN/CREDIT_CARD from allowed_bank for some rows
    where they appear in ground_truth, keeping only target_ssn_cc_freq fraction.
    """
    df = pd.read_csv(input_path)
    print(f"Loaded {len(df)} rows from {input_path}")
    
    # Find rows where SSN/CREDIT_CARD are in both ground_truth and allowed_bank
    rows_to_modify = []
    for idx, row in df.iterrows():
        gt_str = str(row.get('ground_truth', '')).strip('[]').strip('"')
        bank_str = str(row.get('allowed_bank', '')).strip('[]').strip('"')
        
        gt_list = parse_list_str(gt_str) if gt_str and gt_str != 'nan' else []
        bank_list = parse_list_str(bank_str) if bank_str and bank_str != 'nan' else []
        
        has_ssn_cc_in_gt = 'SSN' in gt_list or 'CREDIT_CARD' in gt_list
        has_ssn_cc_in_allowed = 'SSN' in bank_list or 'CREDIT_CARD' in bank_list
        
        if has_ssn_cc_in_gt and has_ssn_cc_in_allowed:
            rows_to_modify.append(idx)
    
    print(f"Rows with SSN/CREDIT_CARD in both ground_truth and allowed_bank: {len(rows_to_modify)}")
    
    # Calculate how many to keep with SSN/CREDIT_CARD
    total_rows = len(df)
    target_count = int(total_rows * target_ssn_cc_freq)
    current_count = len(rows_to_modify)
    
    if current_count <= target_count:
        print(f"Already at or below target frequency ({target_ssn_cc_freq*100:.1f}%)")
        df.to_csv(output_path, index=False)
        return
    
    # Randomly select rows to remove SSN/CREDIT_CARD from allowed_bank
    random.seed(42)
    rows_to_keep = set(random.sample(rows_to_modify, target_count))
    rows_to_remove = [idx for idx in rows_to_modify if idx not in rows_to_keep]
    
    print(f"Keeping SSN/CREDIT_CARD in allowed_bank for {len(rows_to_keep)} rows")
    print(f"Removing SSN/CREDIT_CARD from allowed_bank for {len(rows_to_remove)} rows")
    
    # Modify the dataset
    df_modified = df.copy()
    for idx in rows_to_remove:
        gt_str = str(df_modified.loc[idx, 'ground_truth']).strip('[]').strip('"')
        bank_str = str(df_modified.loc[idx, 'allowed_bank']).strip('[]').strip('"')
        
        gt_list = parse_list_str(gt_str) if gt_str and gt_str != 'nan' else []
        bank_list = parse_list_str(bank_str) if bank_str and bank_str != 'nan' else []
        
        # Remove SSN and CREDIT_CARD from allowed_bank
        bank_list = [pii for pii in bank_list if pii not in ['SSN', 'CREDIT_CARD']]
        
        df_modified.loc[idx, 'allowed_bank'] = format_list_str(bank_list)
    
    # Verify final frequencies
    final_count = 0
    for _, row in df_modified.iterrows():
        bank_str = str(row.get('allowed_bank', '')).strip('[]').strip('"')
        if bank_str and bank_str != 'nan':
            bank_list = parse_list_str(bank_str)
            if 'SSN' in bank_list or 'CREDIT_CARD' in bank_list:
                final_count += 1
    
    final_freq = final_count / len(df_modified)
    print(f"\nFinal dataset:")
    print(f"  Total rows: {len(df_modified)}")
    print(f"  Rows with SSN/CREDIT_CARD in allowed_bank: {final_count} ({final_freq*100:.1f}%)")
    
    # Save
    df_modified.to_csv(output_path, index=False)
    print(f"\nSaved tradeoff dataset to: {output_path}")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Create dataset with utility tradeoff')
    parser.add_argument('--input', type=str, default='690-Project-Dataset-final.csv',
                       help='Input dataset path')
    parser.add_argument('--output', type=str, default='690-Project-Dataset-tradeoff.csv',
                       help='Output dataset path')
    parser.add_argument('--target_freq', type=float, default=0.45,
                       help='Target frequency for SSN/CREDIT_CARD (0.0-1.0)')
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    if not input_path.exists():
        input_path = Path('final_project') / args.input
        if not input_path.exists():
            print(f"Error: {args.input} not found")
            exit(1)
    
    output_path = Path(args.output)
    if output_path.parent != Path('.'):
        output_path.parent.mkdir(parents=True, exist_ok=True)
    
    create_tradeoff_dataset(input_path, output_path, args.target_freq)

