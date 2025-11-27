# RL Pipeline for PII Sharing Decisions

A clean, modular pipeline for training and testing RL algorithms for PII sharing decisions.

## 📁 Project Structure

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
├── pipeline/                  # 🚀 Unified pipeline
│   ├── algorithm_registry.py # Algorithm registry
│   ├── train.py              # Training pipeline (with convergence)
│   └── test.py               # Testing pipeline
│
└── scripts/                   # 📊 Analysis scripts
    └── compare_all.py        # Compare all algorithms
```

## 🚀 Quick Start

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

## 🎯 Training Options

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

## 📊 Available Algorithms

- **grpo**: Per-PII binary actions with group-based rewards
- **groupedppo**: Group-based actions (3 per group) with PPO
- **vanillarl**: Group-based actions with REINFORCE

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

## ➕ Adding a New Algorithm

1. Create `algorithms/my_algorithm/` with:
   - `policy.py`: Policy network
   - `train.py`: Training functions
   - `__init__.py`: Exports

2. Register in `pipeline/algorithm_registry.py`

3. Use: `python pipeline/train.py --algorithm my_algorithm`

## 🔧 Common Code

All algorithms share:
- `common/config.py`: PII types, groups, scenarios
- `common/mdp.py`: State building, rewards, actions

Update once, all algorithms benefit!
