# Fix: Action 2 Now Works Without `allowed_mask`

## Problem

**Original Issue**: Action 2 ("share allowed subset") required `allowed_mask` which is **not available during real-world inference**. This meant:
- ❌ During training: Action 2 worked (had `allowed_mask`)
- ❌ During inference: Action 2 was broken (no `allowed_mask`)

**User's Question**: "How will it know per PII field?" - The model couldn't make per-PII decisions with only 3 group-level actions!

## Solution

**Action 2 is now learnable!** The policy outputs **per-PII logits** for each group, allowing the model to learn which PII to share.

### Changes Made

1. **Policy Architecture** (`groupedppo/grpo_policy.py`, `vanillarl/policy.py`):
   - Added `pii_heads`: Per-group heads that output logits for each PII type in that group
   - Example: `contact` group has 2 PII types (PHONE, EMAIL), so `pii_heads["contact"]` outputs 2 logits

2. **`apply_group_action` Function** (`common/mdp.py`):
   - **Before**: `apply_group_action(type_indices, present_mask, allowed_mask, action)`
   - **After**: `apply_group_action(type_indices, present_mask, action, pii_logits, threshold=0.5)`
   - Action 2 now uses `pii_logits` to decide which PII to share (sigmoid threshold)

3. **Training/Testing Code**:
   - Updated to pass `pii_logits_by_group` from policy forward pass
   - Updated all `apply_group_action` calls to use new signature

### How It Works Now

**Action 0**: Share none → `[]`

**Action 1**: Share all present → `[all present PII in group]`

**Action 2**: Share learned subset → 
```python
for each PII in group:
    if present and sigmoid(pii_logit) >= threshold:
        share it
```

### Example

**Contact Group** (PHONE, EMAIL):
- Policy outputs: `group_logits = [0.1, 0.8, 0.1]` (action 2 selected)
- Policy outputs: `pii_logits = [2.0, -1.0]` (PHONE=2.0, EMAIL=-1.0)
- Action 2 → sigmoid(2.0)=0.88, sigmoid(-1.0)=0.27
- With threshold=0.5 → Share PHONE only ✅

## Benefits

✅ **Works during inference** - No `allowed_mask` needed!
✅ **Learnable** - Model learns which PII to share for each domain
✅ **Per-PII granularity** - Can make fine-grained decisions within groups
✅ **Backward compatible** - Action 0 and 1 unchanged

## Testing

```bash
# Test policies load correctly
python -c "from algorithms.groupedppo.grpo_policy import RulePolicy; ..."
python -c "from algorithms.vanillarl.policy import RulePolicy; ..."
```

