#!/usr/bin/env python3
"""
Increase SSN and CREDIT_CARD frequency in allowed_bank to improve learning.
Target: 55-60% frequency so model learns probabilities >0.3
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

def increase_ssn_creditcard_frequency(input_path, output_path, target_freq=0.55):
    """
    Duplicate rows that have SSN/CREDIT_CARD in allowed_bank to increase frequency.
    """
    df = pd.read_csv(input_path)
    print(f"Loaded {len(df)} rows from {input_path}")
    
    # Find rows with SSN/CREDIT_CARD in allowed_bank
    rows_with_ssn_cc = []
    for idx, row in df.iterrows():
        bank_str = str(row.get('allowed_bank', '')).strip('[]').strip('"')
        if bank_str and bank_str != 'nan':
            bank_list = parse_list_str(bank_str)
            if 'SSN' in bank_list or 'CREDIT_CARD' in bank_list:
                rows_with_ssn_cc.append(idx)
    
    current_count = len(rows_with_ssn_cc)
    current_freq = current_count / len(df)
    print(f"Current: {current_count}/{len(df)} = {current_freq*100:.1f}% rows have SSN/CREDIT_CARD in allowed_bank")
    
    # Calculate how many duplicates we need
    target_count = int(len(df) * target_freq)
    needed = target_count - current_count
    
    if needed <= 0:
        print(f"Already at target frequency ({target_freq*100:.1f}%)")
        df.to_csv(output_path, index=False)
        return
    
    print(f"Target: {target_count}/{len(df)} = {target_freq*100:.1f}%")
    print(f"Need to add {needed} duplicates")
    
    # Duplicate rows randomly
    random.seed(42)
    duplicates = random.choices(rows_with_ssn_cc, k=needed)
    
    # Add duplicates to dataframe
    duplicate_rows = df.loc[duplicates].copy()
    df_enhanced = pd.concat([df, duplicate_rows], ignore_index=True)
    
    # Shuffle
    df_enhanced = df_enhanced.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Verify
    final_count = 0
    for _, row in df_enhanced.iterrows():
        bank_str = str(row.get('allowed_bank', '')).strip('[]').strip('"')
        if bank_str and bank_str != 'nan':
            bank_list = parse_list_str(bank_str)
            if 'SSN' in bank_list or 'CREDIT_CARD' in bank_list:
                final_count += 1
    
    final_freq = final_count / len(df_enhanced)
    print(f"\nAfter enhancement:")
    print(f"  Total rows: {len(df_enhanced)}")
    print(f"  Rows with SSN/CREDIT_CARD: {final_count} ({final_freq*100:.1f}%)")
    
    # Save
    df_enhanced.to_csv(output_path, index=False)
    print(f"\nSaved enhanced dataset to: {output_path}")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Increase SSN/CREDIT_CARD frequency in dataset')
    parser.add_argument('--input', type=str, default='690-Project-Dataset-tradeoff.csv',
                       help='Input dataset path')
    parser.add_argument('--output', type=str, default='690-Project-Dataset-tradeoff.csv',
                       help='Output dataset path')
    parser.add_argument('--target_freq', type=float, default=0.55,
                       help='Target frequency (0.0-1.0)')
    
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
    
    increase_ssn_creditcard_frequency(input_path, output_path, args.target_freq)

