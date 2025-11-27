# Project Structure Overview

## 📁 Complete Directory Structure

```
final_project/
│
├── common/                          # 🔧 SHARED CODE (Plug-and-play)
│   ├── __init__.py                 # Exports all common utilities
│   ├── config.py                   # Configuration constants
│   └── mdp.py                      # MDP helpers, reward functions
│
├── algorithms/                      # 🤖 RL ALGORITHMS (Modular)
│   ├── grpo/                       # GRPO: Per-PII binary actions
│   │   ├── __init__.py
│   │   ├── grpo_policy.py
│   │   └── grpo_train.py
│   ├── groupedppo/                 # GroupedPPO: Group actions + PPO
│   │   ├── __init__.py
│   │   ├── grpo_policy.py
│   │   └── grpo_train.py
│   └── vanillarl/                  # VanillaRL: Group actions + REINFORCE
│       ├── __init__.py
│       ├── policy.py
│       └── train.py
│
├── pipeline/                        # 🚀 UNIFIED PIPELINE
│   ├── __init__.py
│   ├── algorithm_registry.py       # Algorithm registry (plug-and-play)
│   ├── train.py                    # Unified training pipeline
│   └── test.py                     # Unified testing pipeline
│
├── scripts/                         # 📊 ANALYSIS SCRIPTS
│   └── compare_all.py              # Compare all algorithms
│
└── 690-Project-Dataset.csv          # Dataset
```

## 🎯 Key Design Principles

### 1. **Common Code (Plug-and-play)**
- All shared utilities in `common/`
- Used by all algorithms
- Easy to update once, affects all algorithms

### 2. **Modular Algorithms**
- Each algorithm in its own folder
- Self-contained (policy + training)
- Easy to add new algorithms

### 3. **Unified Pipeline**
- Same interface for all algorithms
- Switch algorithms with one parameter
- Consistent evaluation metrics

## 🔌 How to Use

### Train Any Algorithm

```bash
# From project root
python pipeline/train.py --algorithm grpo --num_iters 200

# Or from final_project/
cd final_project
python pipeline/train.py --algorithm groupedppo --num_iters 200
```

### Test Any Algorithm

```bash
python pipeline/test.py \
    --algorithm grpo \
    --model models/grpo_model.pt
```

### Compare All

```bash
python scripts/compare_all.py \
    --num_iters 200 \
    --algorithms grpo groupedppo vanillarl
```

## ➕ Adding a New Algorithm

1. **Create folder**: `algorithms/my_algorithm/`
2. **Implement**:
   - `policy.py`: Policy network
   - `train.py`: Training functions
   - `__init__.py`: Exports
3. **Register** in `pipeline/algorithm_registry.py`:

```python
from algorithms.my_algorithm import RulePolicy, load_dataset, rollout, update, evaluate

AlgorithmRegistry.register('my_algorithm', RulePolicy, {
    'init_kwargs': {...},
    'load_dataset': load_dataset,
    'rollout': rollout,
    'update': update,
    'evaluate': evaluate,
    'update_kwargs': {...},
})
```

4. **Use it**:
```bash
python pipeline/train.py --algorithm my_algorithm
```

## 📦 What's in Common/

- **config.py**: PII types, groups, scenarios, hyperparameters
- **mdp.py**: State building, reward computation, action helpers

All algorithms import from `common/` - no duplication!

## 🎨 Benefits

✅ **No Code Duplication**: Common code shared  
✅ **Easy to Extend**: Add new algorithms easily  
✅ **Consistent Interface**: Same API for all  
✅ **Plug-and-Play**: Switch algorithms with one parameter  
✅ **Maintainable**: Update common code once, all benefit  

## 📝 Example: Switching Algorithms

```python
# Same code, different algorithm!
from pipeline import TrainingPipeline

# Train GRPO
pipeline = TrainingPipeline('grpo')
pipeline.load_data('dataset.csv')
pipeline.train(200, 64)

# Train GroupedPPO (just change one parameter!)
pipeline = TrainingPipeline('groupedppo')
pipeline.load_data('dataset.csv')
pipeline.train(200, 64)
```

That's it! The pipeline handles all the differences automatically.

