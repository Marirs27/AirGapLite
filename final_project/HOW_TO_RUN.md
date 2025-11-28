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
    --dataset 690-Project-Dataset.csv \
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
    --dataset 690-Project-Dataset.csv \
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
    --directive strictly \
    --get-regex
```

**Directives**:
- `strictly`: High threshold (≥0.7), more privacy, less utility
- `balanced`: Default threshold (0.5), balanced tradeoff
- `accurately`: Low threshold (≤0.3), more utility, less privacy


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


### 3.2 Analyze with Directives

**Compare utility-privacy tradeoff across directives**:
```bash
python scripts/analyze_with_directives.py \
    --algorithm grpo \
    --model models/grpo_model.pt \
    --dataset 690-Project-Dataset.csv
```

**Output**: 
- Utility, privacy, and breach rate for each directive
- Comparison table


### 3.4 Get Regex by Directive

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
    --dataset 690-Project-Dataset.csv \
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

##  8. Understanding Outputs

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

