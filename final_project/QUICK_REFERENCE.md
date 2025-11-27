# Quick Reference: Algorithm Comparison

## 📊 MDP Summary

| Component | Definition | Dimensions |
|-----------|------------|------------|
| **State (s)** | `[present_mask, scenario_one_hot]` | 13 (11 + 2) |
| **Action (a)** | GRPO: `[0,1]^11`<br>GroupedPPO/VanillaRL: `{group: {0,1,2}}` | GRPO: 11<br>Others: 6 groups |
| **Reward (r)** | `α·utility + β·privacy - complexity` | Scalar |

## 🤖 Algorithm Comparison

| Feature | GRPO | GroupedPPO | VanillaRL |
|---------|------|------------|-----------|
| **Action Type** | Per-PII binary | Group-level (3 actions) | Group-level (3 actions) |
| **Policy Output** | 11 Bernoulli logits | 6 × 3 Categorical logits | 6 × 3 Categorical logits |
| **Value Function** | Yes (1 head) | Yes (6 heads) | No |
| **Update Method** | PPO + KL reg | PPO + clipping + entropy | REINFORCE |
| **Complexity** | Medium | High | Low |
| **Learning** | Individual PII patterns | Group patterns | Group patterns |

## 🔄 Training Flow (All Algorithms)

```
1. Sample (row, scenario) from dataset
2. Build state = [present_mask, scenario_one_hot]
3. Policy(state) → actions
4. Apply actions → determine shared PII
5. Compute reward = f(shared, allowed_mask)
6. Update policy: θ ← θ + α·∇J(θ)
7. Repeat until convergence
```

## 📈 Update Methods

### GRPO
```python
advantages = rewards - value_baseline
ratio = exp(new_log_prob - old_log_prob)
loss = -mean(ratio * advantages) + value_loss + kl_penalty
```

### GroupedPPO
```python
ratio = exp(new_log_prob - old_log_prob)
surr1 = ratio * advantage
surr2 = clip(ratio, 0.8, 1.2) * advantage
loss = -min(surr1, surr2) + value_loss - entropy + kl_penalty
```

### VanillaRL
```python
advantages = normalize(rewards)
loss = -mean(log_prob * advantages)  # Simple!
```

## 🎯 Key Insight

**The model NEVER sees `allowed_mask` in the state!**

- State only contains: which PII is present + which domain
- Model must **learn** which PII to share from rewards
- Rewards use `allowed_mask` only for supervision
- Model generalizes to learn domain-specific patterns (regex)

## 📝 Example

**Input:**
- Present: `[NAME, PHONE, EMAIL, SSN]`
- Scenario: `restaurant`
- State: `[1,1,1,0,0,0,0,1,0,0,0, 1,0]`

**GRPO Output:**
- Actions: `[0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]`
- Shared: `[PHONE, EMAIL]`

**GroupedPPO/VanillaRL Output:**
- Actions: `{"contact": 1, "financial": 0, "identity": 0}`
- Shared: `[PHONE, EMAIL]` (from contact group)

**Reward:**
- Allowed for restaurant: `[PHONE, EMAIL]`
- Utility: 2/2 = 1.0 (shared all allowed)
- Privacy: 1.0 (didn't share disallowed)
- Reward: 0.6·1.0 + 0.4·1.0 = 1.0

