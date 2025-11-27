#  Complete Guide: How to Run All Code

This guide covers all scripts and pipelines in the project.

##  Prerequisites

1. **Python Environment**: Python 3.7+
2. **Dependencies**: 
   ```bash
   pip install torch pandas numpy matplotlib
   ```
3. **Dataset**: `690-Project-Dataset-final.csv` (finalized dataset) in the `final_project/` directory
   - **Note**: Use `690-Project-Dataset-final.csv` for training to get correct outputs
   - This dataset has been optimized with SSN/CREDIT_CARD at 90.3% frequency

##  1. Training Algorithms

### 1.1 Train GRPO (Recommended)

**With Convergence Detection (Recommended)**:
```bash
cd final_project
python pipeline/train.py \
    --algorithm grpo \
    --dataset 690-Project-Dataset-final.csv \
    --convergence_threshold 0.001 \
    --patience 20 \
    --max_iters 1000 \
    --batch_size 64 \
    --learning_rate 3e-4 \
    --output_dir models
```

**Fixed Iterations**:
```bash
python pipeline/train.py \
    --algorithm grpo \
    --dataset 690-Project-Dataset-final.csv \
    --max_iters 200 \
    --batch_size 64 \
    --output_dir models
```

**Outputs**:
- `models/grpo_model.pt`: Trained model weights
- `models/grpo_history.json`: Training history (iterations, rewards)

### 1.2 Train GroupedPPO

```bash
python pipeline/train.py \
    --algorithm groupedppo \
    --dataset 690-Project-Dataset-final.csv \
    --convergence_threshold 0.001 \
    --patience 20 \
    --max_iters 1000 \
    --output_dir models
```

### 1.3 Train VanillaRL

```bash
python pipeline/train.py \
    --algorithm vanillarl \
    --dataset 690-Project-Dataset-final.csv \
    --convergence_threshold 0.001 \
    --patience 20 \
    --max_iters 1000 \
    --output_dir models
```

### 1.4 Training Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--algorithm` | Algorithm name (grpo/groupedppo/vanillarl) | Required |
| `--dataset` | Path to dataset CSV | `690-Project-Dataset.csv` |
| `--max_iters` | Maximum training iterations | `1000` |
| `--batch_size` | Batch size for rollouts | `64` |
| `--learning_rate` | Learning rate | `3e-4` |
| `--convergence_threshold` | Min improvement to consider progress | `0.001` |
| `--patience` | Iterations without improvement before stopping | `20` |
| `--log_every` | Log every N iterations | `10` |
| `--output_dir` | Output directory for models | `models` |

---

##  2. Testing/Evaluation

### 2.1 Full Evaluation

**Basic Evaluation**:
```bash
python pipeline/test.py \
    --algorithm grpo \
    --model models/grpo_model.pt \
    --dataset 690-Project-Dataset-final.csv \
    --output evaluation_results.json
```

**Output**: `evaluation_results.json` with:
- Average reward
- Restaurant domain metrics (utility, privacy, breach rate)
- Bank domain metrics (utility, privacy, breach rate)

### 2.2 Get Learned Regex Patterns

**Get regex for a specific directive**:
```bash
python pipeline/test.py \
    --algorithm grpo \
    --model models/grpo_model.pt \
    --directive accurately \
    --get-regex
```

**Directives**:
- `strictly`: High threshold (≥0.7), more privacy, less utility
- `balanced`: Default threshold (0.5), balanced tradeoff
- `accurately`: Low threshold (≤0.3), more utility, less privacy

**Example Output**:
```
 RESTAURANT Domain:
   Regex: EMAIL | PHONE
   Shared PII: EMAIL, PHONE
   Expected (from dataset): EMAIL, PHONE
    Perfect match!

 BANK Domain:
   Regex: EMAIL | PHONE | DATE/DOB | SSN | CREDIT_CARD
   Shared PII: EMAIL, PHONE, DATE/DOB, SSN, CREDIT_CARD
   Expected (from dataset): EMAIL, PHONE, DATE/DOB, SSN, CREDIT_CARD
    Perfect match!
```

### 2.3 Test Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--algorithm` | Algorithm name | Required |
| `--model` | Path to trained model | Required |
| `--dataset` | Path to dataset CSV | `690-Project-Dataset.csv` |
| `--directive` | Directive for regex (strictly/balanced/accurately) | `balanced` |
| `--get-regex` | Flag to extract regex patterns only | `False` |
| `--output` | Output file for results | `evaluation_results.json` |

---

##  3. Analysis Scripts

### 3.1 Analyze Dataset Probabilities

**Check PII type frequencies in dataset**:
```bash
python scripts/analyze_dataset_probabilities.py \
    --dataset 690-Project-Dataset-final.csv
```

**Output**: Table showing:
- Probability of each PII type in restaurant domain
- Probability of each PII type in bank domain
- Differences between domains

### 3.2 Analyze Learned Patterns

**Check what the model learned**:
```bash
python scripts/analyze_learned_patterns.py \
    --algorithm grpo \
    --model models/grpo_model.pt \
    --domain bank
```

**Parameters**:
- `--algorithm`: Algorithm name
- `--model`: Path to trained model
- `--domain`: Domain to analyze (restaurant/bank)

**Output**: Shows logits, probabilities, and actions for each PII type

### 3.3 Analyze with Directives

**Compare utility-privacy tradeoff across directives**:
```bash
python scripts/analyze_with_directives.py \
    --algorithm grpo \
    --model models/grpo_model.pt \
    --dataset 690-Project-Dataset-final.csv
```

**Output**: 
- Utility, privacy, and breach rate for each directive
- Comparison table

### 3.4 Compare Learned vs Dataset Patterns

**Compare model's learned patterns against dataset**:
```bash
python scripts/compare_learned_vs_dataset.py \
    --algorithm grpo \
    --model models/grpo_model.pt \
    --dataset 690-Project-Dataset-final.csv \
    --directive accurately
```

**Output**: Shows:
- Expected patterns from dataset
- Learned patterns from model
- Missing/extra PII types

### 3.5 Get Regex by Directive

**Get regex pattern for specific directive**:
```bash
python scripts/get_regex_by_directive.py \
    --algorithm grpo \
    --model models/grpo_model.pt \
    --directive accurately \
    --domain bank
```

**Parameters**:
- `--algorithm`: Algorithm name
- `--model`: Path to trained model
- `--directive`: strictly/balanced/accurately
- `--domain`: restaurant/bank

---

## 4. Compare All Algorithms

**Train and compare all algorithms**:
```bash
python scripts/compare_all.py \
    --algorithms grpo groupedppo vanillarl \
    --dataset 690-Project-Dataset-final.csv \
    --max_iters 200 \
    --output_dir results
```

**Parameters**:
- `--algorithms`: Space-separated list of algorithms
- `--dataset`: Path to dataset
- `--max_iters`: Training iterations per algorithm
- `--output_dir`: Output directory for results

**Outputs**:
- `results/training_curves.png`: Learning curves
- `results/utility_privacy.png`: Utility-privacy tradeoff
- `results/performance.png`: Performance comparison
- `results/comparison_table.csv`: Numerical comparison

---

 5. Dataset Management

### 5.1 Improve Dataset for Bank Domain

**Increase frequency of SSN and CREDIT_CARD**:
```bash
# Note: The finalized dataset (690-Project-Dataset-final.csv) already has optimal frequencies
# SSN: 90.3%, CREDIT_CARD: 90.3%, DATE/DOB: 56.7%
# If you need to create it:
python scripts/improve_dataset_for_bank.py \
    --input 690-Project-Dataset.csv \
    --output 690-Project-Dataset-final.csv \
    --duplicate 5
```

**Parameters**:
- `--input`: Input dataset path
- `--output`: Output dataset path
- `--duplicate_ssn`: Duplication factor for rows with SSN
- `--duplicate_credit_card`: Duplication factor for rows with CREDIT_CARD
- `--duplicate_dob`: Duplication factor for rows with DATE/DOB

**What it does**:
- Duplicates rows containing SSN, CREDIT_CARD, or DATE/DOB
- Increases training signal frequency for these PII types
- Helps model learn bank domain patterns better

---

##  6. Complete Workflow Examples

### 6.1 Full Training and Evaluation Workflow

```bash
# Step 1: Improve dataset (optional but recommended)
python scripts/improve_dataset_for_bank.py \
    --input 690-Project-Dataset.csv \
    --output 690-Project-Dataset-final.csv

# Step 2: Train model
python pipeline/train.py \
    --algorithm grpo \
    --dataset 690-Project-Dataset-final.csv \
    --convergence_threshold 0.001 \
    --patience 20 \
    --output_dir models

# Step 3: Evaluate model
python pipeline/test.py \
    --algorithm grpo \
    --model models/grpo_model.pt \
    --dataset 690-Project-Dataset-final.csv \
    --output evaluation_results.json

# Step 4: Get learned regex patterns
python pipeline/test.py \
    --algorithm grpo \
    --model models/grpo_model.pt \
    --directive accurately \
    --get-regex

# Step 5: Analyze learned patterns
python scripts/analyze_learned_patterns.py \
    --algorithm grpo \
    --model models/grpo_model.pt \
    --domain bank
```

### 6.2 Compare All Algorithms Workflow

```bash
# Step 1: Train all algorithms
python scripts/compare_all.py \
    --algorithms grpo groupedppo vanillarl \
    --dataset 690-Project-Dataset-final.csv \
    --max_iters 200 \
    --output_dir results

# Step 2: View results
# - Check results/training_curves.png
# - Check results/utility_privacy.png
# - Check results/comparison_table.csv
```

### 6.3 Analyze Utility-Privacy Tradeoff

```bash
# Step 1: Train model
python pipeline/train.py \
    --algorithm grpo \
    --dataset 690-Project-Dataset-final.csv \
    --output_dir models

# Step 2: Analyze with different directives
python scripts/analyze_with_directives.py \
    --algorithm grpo \
    --model models/grpo_model.pt \
    --dataset 690-Project-Dataset-final.csv

# Step 3: Get regex for each directive
for directive in strictly balanced accurately; do
    echo "=== Directive: $directive ==="
    python scripts/get_regex_by_directive.py \
        --algorithm grpo \
        --model models/grpo_model.pt \
        --directive $directive \
        --domain bank
done
```

---

##  7. File Structure and Outputs

### 7.1 Training Outputs

```
models/
├── grpo_model.pt              # Trained GRPO model
├── grpo_history.json          # Training history
├── groupedppo_model.pt        # Trained GroupedPPO model
├── groupedppo_history.json    # Training history
├── vanillarl_model.pt         # Trained VanillaRL model
└── vanillarl_history.json     # Training history
```

### 7.2 Evaluation Outputs

```
evaluation_results.json        # Full evaluation metrics
```

### 7.3 Comparison Outputs

```
results/
├── training_curves.png        # Learning curves for all algorithms
├── utility_privacy.png        # Utility-privacy tradeoff
├── performance.png            # Performance bar charts
└── comparison_table.csv       # Numerical comparison
```

---

##  8. Troubleshooting

### 8.1 Common Issues

**Issue**: `ModuleNotFoundError: No module named 'common'`
- **Solution**: Run commands from `final_project/` directory or add to PYTHONPATH

**Issue**: `FileNotFoundError: 690-Project-Dataset-final.csv`
- **Solution**: Ensure finalized dataset `690-Project-Dataset-final.csv` is in `final_project/` directory
- If missing, create it: `python scripts/improve_dataset_for_bank.py --input 690-Project-Dataset.csv --output 690-Project-Dataset-final.csv --duplicate 5`

**Issue**: Model not learning correct patterns
- **Solution**: 
  1. Use improved dataset: `python scripts/improve_dataset_for_bank.py`
  2. Increase training iterations: `--max_iters 500`
  3. Check convergence: `--convergence_threshold 0.001 --patience 20`

**Issue**: Low utility/privacy scores
- **Solution**: 
  1. Check dataset quality
  2. Try different directives: `--directive accurately` for more utility
  3. Increase training iterations

### 8.2 Debugging Tips

**Check dataset**:
```bash
python scripts/analyze_dataset_probabilities.py --dataset 690-Project-Dataset-final.csv
```

**Check learned patterns**:
```bash
python scripts/analyze_learned_patterns.py \
    --algorithm grpo \
    --model models/grpo_model.pt \
    --domain bank
```

**Compare with expected**:
```bash
python scripts/compare_learned_vs_dataset.py \
    --algorithm grpo \
    --model models/grpo_model.pt \
    --directive accurately
```

---

## 9. Quick Reference

### Training
```bash
python pipeline/train.py --algorithm <algo> --dataset <dataset> [options]
```

### Testing
```bash
python pipeline/test.py --algorithm <algo> --model <model> [options]
```

### Get Regex
```bash
python pipeline/test.py --algorithm <algo> --model <model> --get-regex --directive <dir>
```

### Analyze
```bash
python scripts/analyze_learned_patterns.py --algorithm <algo> --model <model> --domain <domain>
python scripts/analyze_with_directives.py --algorithm <algo> --model <model>
python scripts/analyze_dataset_probabilities.py --dataset <dataset>
```

### Compare
```bash
python scripts/compare_all.py --algorithms <algo1> <algo2> [options]
python scripts/compare_learned_vs_dataset.py --algorithm <algo> --model <model>
```

---

##  10. Recommended Workflow

1. **Use finalized dataset**:
   - The finalized dataset `690-Project-Dataset-final.csv` is ready to use
   - It has optimal frequencies: SSN 90.3%, CREDIT_CARD 90.3%, DATE/DOB 56.7%
   - If you need to create it: `python scripts/improve_dataset_for_bank.py --input 690-Project-Dataset.csv --output 690-Project-Dataset-final.csv --duplicate 5`

2. **Train GRPO (best algorithm)**:
   ```bash
   python pipeline/train.py --algorithm grpo --dataset 690-Project-Dataset-final.csv
   ```

3. **Evaluate and get regex**:
   ```bash
   python pipeline/test.py --algorithm grpo --model models/grpo_model.pt --get-regex --directive accurately
   ```

4. **Analyze results**:
   ```bash
   python scripts/analyze_learned_patterns.py --algorithm grpo --model models/grpo_model.pt --domain bank
   ```

5. **Compare with dataset**:
   ```bash
   python scripts/compare_learned_vs_dataset.py --algorithm grpo --model models/grpo_model.pt --dataset 690-Project-Dataset-final.csv --directive accurately
   ```

---

##  11. Understanding Outputs

### Training History (`*_history.json`)
```json
{
  "iterations": [10, 20, 30, ...],
  "rewards": [0.5, 0.6, 0.7, ...]
}
```

### Evaluation Results (`evaluation_results.json`)
```json
{
  "algorithm": "grpo",
  "average_reward": 0.85,
  "restaurant_metrics": {
    "utility": 0.95,
    "privacy": 0.98,
    "privacy_breach_rate": 0.02
  },
  "bank_metrics": {
    "utility": 0.92,
    "privacy": 0.95,
    "privacy_breach_rate": 0.05
  }
}
```

### Regex Pattern
- Format: `PII_TYPE_1 | PII_TYPE_2 | ...`
- Example: `EMAIL | PHONE | DATE/DOB | SSN | CREDIT_CARD`

---

For more details, see:
- `README.md`: Project overview
- `ALGORITHM_EXPLANATION.md`: Algorithm details
- `STRUCTURE.md`: Code structure

