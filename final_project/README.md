# RL Pipeline for PII Sharing Decisions

A clean, modular pipeline for training and testing RL algorithms for PII sharing decisions.

##  Project Structure

```
final_project/
├── common/                    # 🔧 Shared code (plug-and-play)
│   ├── config.py             # Configuration constants
│   └── mdp.py                # MDP helpers and utilities
│
├── algorithms/                # 🤖 RL algorithms (modular)
│   ├── grpo/                 # GRPO: Per-PII binary actions
│   ├── groupedppo/           # GroupedPPO: Group actions + PPO
│   └── vanillarl/            # VanillaRL: Group actions + REINFORCE
│
├── pipeline/                  #  Unified pipeline
│   ├── algorithm_registry.py # Algorithm registry
│   ├── train.py              # Training pipeline (with convergence)
│   └── test.py               # Testing pipeline
│
└── scripts/                   #  Analysis scripts
    └── compare_all.py        # Compare all algorithms
```

##  Quick Start

### Train with Convergence Detection

```bash
# Train until convergence (recommended)
python pipeline/train.py --algorithm grpo --patience 20 --convergence_threshold 0.001

# Train for fixed iterations
python pipeline/train.py --algorithm grpo --max_iters 200
```

### Test Algorithm

```bash
python pipeline/test.py \
    --algorithm grpo \
    --model models/grpo_model.pt
```

### Compare All Algorithms

```bash
python scripts/compare_all.py \
    --num_iters 200 \
    --algorithms grpo groupedppo vanillarl
```

##  Training Options

### Convergence Detection (Recommended)

```bash
python pipeline/train.py \
    --algorithm grpo \
    --convergence_threshold 0.001 \  # Minimum improvement
    --patience 20 \                  # Iterations without improvement
    --max_iters 1000                 # Safety limit
```

Training stops when:
- No improvement > threshold for `patience` evaluations, OR
- Reaches `max_iters` iterations

### Fixed Iterations

```bash
python pipeline/train.py \
    --algorithm grpo \
    --max_iters 200
```

##  Available Algorithms

All algorithms use **per-PII binary actions** (0=don't share, 1=share) for each of the 11 PII types:
- **grpo**: Per-PII binary actions with group-based rewards + PPO-style updates with KL regularization
- **groupedppo**: Per-PII binary actions with group-based rewards + PPO with clipping
- **vanillarl**: Per-PII binary actions with group-based rewards + REINFORCE (simplest)

### MDP State-Action Space

**State**: `[present_mask (11), scenario_one_hot (2)]` = 13 dimensions
- `present_mask`: Binary vector indicating which PII types are present (NAME, PHONE, EMAIL, DATE/DOB, company, location, IP, SSN, CREDIT_CARD, age, sex)
- `scenario_one_hot`: One-hot encoding of domain (restaurant=[1,0], bank=[0,1])
- **Important**: The model NEVER sees `allowed_mask` in the state - it must learn domain-specific patterns from rewards

**Action**: Binary vector of length 11
- Each element: 0 (don't share) or 1 (share) for each PII type
- Example: `[0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]` means share PHONE and EMAIL only

**Reward**: Group-based reward computation
- Reward computed per PII group (identity, contact, financial, network, org, demographic)
- Formula: `R = α·utility + β·privacy - complexity_penalty`
- Domain weights: Restaurant (α=0.6, β=0.4), Bank (α=0.7, β=0.3)

## 📈 Outputs

### Training
- `models/{algorithm}_model.pt`: Trained model
- `models/{algorithm}_history.json`: Training history

### Testing
- `evaluation_results.json`: Detailed metrics

### Comparison
- `training_curves.png`: Learning progress
- `utility_privacy.png`: Tradeoff visualization
- `performance.png`: Bar charts
- `comparison_table.csv`: Numerical comparison

##  Adding a New Algorithm

1. Create `algorithms/my_algorithm/` with:
   - `policy.py`: Policy network
   - `train.py`: Training functions
   - `__init__.py`: Exports

2. Register in `pipeline/algorithm_registry.py`

3. Use: `python pipeline/train.py --algorithm my_algorithm`

##  Common Code

All algorithms share:
- `common/config.py`: PII types, groups, scenarios
- `common/mdp.py`: State building, rewards, actions

Update once, all algorithms benefit!

##  Documentation

- **`HOW_TO_RUN.md`**: Complete guide on running all code, scripts, and workflows
- **`ALGORITHM_EXPLANATION.md`**: Detailed explanation of MDP, algorithms, and training flow

##  Dataset

**Finalized Dataset**: `690-Project-Dataset-final.csv`
- **Size**: 15,805 rows
- **Key Features**:
  - SSN frequency: 90.3% (14,274 times)
  - CREDIT_CARD frequency: 90.3% (14,274 times)
  - DATE/DOB frequency: 56.7% (8,964 times)
- **Usage**: Use this dataset for training to ensure all algorithms learn correct patterns
- **Expected Outputs**:
  - Restaurant: EMAIL, PHONE
  - Bank: EMAIL, PHONE, DATE/DOB, SSN, CREDIT_CARD

##  Latest Updates

### State-Action Space (All Algorithms)
- **State**: `[present_mask (11), scenario_one_hot (2)]` = 13 dimensions
  - `present_mask`: Binary vector for 11 PII types (NAME, PHONE, EMAIL, DATE/DOB, company, location, IP, SSN, CREDIT_CARD, age, sex)
  - `scenario_one_hot`: Domain encoding (restaurant=[1,0], bank=[0,1])
  - **No `allowed_mask` in state** - model learns patterns from rewards

- **Action**: Binary vector of length 11
  - Each element: 0 (don't share) or 1 (share) for each PII type
  - All algorithms (GRPO, GroupedPPO, VanillaRL) use the same per-PII binary action space

- **Reward**: Group-based computation
  - Computed per PII group (identity, contact, financial, network, org, demographic)
  - Formula: `R = α·utility + β·privacy - complexity_penalty`
  - Domain weights: Restaurant (α=0.6, β=0.4), Bank (α=0.7, β=0.3)

### Training Pipeline Features
- **Convergence Detection**: Automatic stopping when reward stabilizes
- **Unified Interface**: Same training/test commands for all algorithms
- **Directive System**: Control utility-privacy tradeoff with `--directive` (strictly/balanced/accurately)

### Testing Pipeline Features
- **Regex Extraction**: Get learned patterns with `--get-regex` flag
- **Domain Evaluation**: Separate metrics for restaurant and bank domains
- **Utility-Privacy Metrics**: Comprehensive evaluation of sharing decisions
