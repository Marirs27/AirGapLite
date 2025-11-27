# Algorithm Explanations: MDP, Training, and Flow

## 📊 MDP (Markov Decision Process) Definition

### State (s)
**State vector**: `[present_mask (11 values), scenario_one_hot (2 values)]`
- **present_mask**: Binary vector indicating which PII types are present in the conversation
  - Length: 11 (one for each PII type: NAME, PHONE, EMAIL, DATE/DOB, company, location, IP, SSN, CREDIT_CARD, age, sex)
  - Value: 1 if PII is present, 0 otherwise
- **scenario_one_hot**: One-hot encoding of domain
  - Length: 2 (restaurant=0, bank=1)
  - Example: `[1, 0]` for restaurant, `[0, 1]` for bank
- **Total state dimension**: 13

**Important**: The model NEVER sees the "allowed_mask" in the state. It must learn domain-specific patterns from rewards.

### Action (a)

#### GRPO Algorithm
- **Action space**: Binary vector of length 11
- **Each element**: 0 (don't share) or 1 (share) for each PII type
- **Example**: `[0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]` means share PHONE and EMAIL only

#### GroupedPPO & VanillaRL Algorithms
- **Action space**: Dictionary of group actions
- **Each group** (identity, contact, financial, network, org, demographic) gets one of 3 actions:
  - **0**: Share none from this group
  - **1**: Share all present PII from this group
  - **2**: Share learned subset from this group (based on per-PII logits)
- **Per-PII logits**: The policy outputs logits for each PII type within each group. When action 2 is selected, these logits determine which PII to share (via sigmoid threshold).
- **Example**: `{"contact": 1, "financial": 0, "identity": 2, ...}`
- **Key**: Action 2 is **learnable** - the model learns which PII to share without needing `allowed_mask` during inference!

### Reward (r)

**Reward function**: `R(s, a) = α·utility + β·privacy - complexity_penalty`

Where:
- **Utility**: Fraction of allowed PII that was shared
  - `utility = |shared_allowed| / |allowed|`
- **Privacy**: Fraction of disallowed PII that was NOT shared
  - `privacy = 1 - |shared_disallowed| / |disallowed|`
- **Complexity penalty**: Penalty for sharing too many fields
  - `complexity_penalty = λ · (|shared| / |present|)`
- **Weights** (domain-specific):
  - Restaurant: α=0.6, β=0.4 (more privacy-leaning)
  - Bank: α=0.7, β=0.3 (more utility-leaning)

**Group-based reward** (for GRPO):
- Reward computed per PII group (identity, contact, financial, etc.)
- Average reward across all groups
- Encourages learning consistent group-level patterns

---

## 🤖 Algorithm 1: GRPO (Group Relative Policy Optimization)

### Architecture
```
Input: [present_mask (11), scenario_one_hot (2)]  →  State (13 dim)
         ↓
    [FC(64) → ReLU → FC(64) → ReLU]  →  Shared Encoder
         ↓
    ┌─────────────────┐
    │                 │
Policy Head (11)   Value Head (1)
    │                 │
    ↓                 ↓
Bernoulli(11)      V(s)
```

### Policy Network
- **Shared encoder**: 2-layer MLP (13 → 64 → 64)
- **Policy head**: Linear(64 → 11) outputs Bernoulli logits for each PII
- **Value head**: Linear(64 → 1) outputs state value V(s)

### Action Selection
- For each PII type independently:
  - Compute probability: `p = sigmoid(logit)`
  - Sample or threshold: `action = 1 if p >= threshold else 0`
- Result: Binary vector of length 11

### Training Process

1. **Rollout**:
   ```python
   for each batch:
       sample dataset row
       sample scenario (restaurant/bank)
       build state = [present_mask, scenario_one_hot]
       policy(state) → logits (11), value (1)
       sample actions from Bernoulli(logits)
       compute reward based on group-level matching
   ```

2. **Update** (PPO-style with KL regularization):
   ```python
   advantages = rewards - old_values
   ratio = exp(new_log_prob - old_log_prob)
   policy_loss = -mean(ratio * advantages)
   value_loss = MSE(new_values, rewards)
   kl_penalty = KL(new_probs || old_probs)
   loss = policy_loss + value_coef*value_loss + kl_coef*kl_penalty
   ```

3. **Key Features**:
   - Per-PII binary decisions
   - Group-based rewards (encourages learning patterns)
   - Value function for advantage estimation
   - KL regularization prevents large policy updates

### Detailed Flow
```
1. SAMPLE EXPERIENCE:
   Dataset Row: present=[NAME,EMAIL,PHONE], allowed_restaurant=[EMAIL,PHONE]
   Scenario: "restaurant"
   
2. BUILD STATE:
   present_mask = [1,1,1,0,0,0,0,0,0,0,0]  # NAME,PHONE,EMAIL present
   scenario_one_hot = [1,0]  # restaurant
   state = [1,1,1,0,0,0,0,0,0,0,0, 1,0]  # 13 dim
   
3. POLICY FORWARD:
   state → MLP(64) → hidden(64)
   hidden → policy_head(11) → logits[11]
   logits → sigmoid → probs[11] = [0.01, 0.98, 0.97, ...]
   
4. SAMPLE ACTIONS:
   Sample from Bernoulli(probs) → actions = [0, 1, 1, 0, ...]
   Meaning: Don't share NAME, Share PHONE, Share EMAIL, ...
   
5. COMPUTE REWARD (group-based):
   For "contact" group (PHONE, EMAIL):
     - present: [PHONE, EMAIL]
     - shared: [PHONE, EMAIL]  (both shared)
     - allowed: [PHONE, EMAIL]  (both allowed)
     - utility = 2/2 = 1.0
     - privacy = 1.0 (no disallowed shared)
     - group_reward = 0.6*1.0 + 0.4*1.0 = 1.0
   
   For "identity" group (NAME):
     - present: [NAME]
     - shared: []  (not shared)
     - allowed: []  (not allowed)
     - utility = 1.0 (correctly didn't share)
     - privacy = 1.0
     - group_reward = 1.0
   
   reward = mean([1.0, 1.0, ...]) - complexity_penalty
   
6. UPDATE:
   advantages = reward - value_baseline
   policy_loss = -log_prob * advantages
   value_loss = MSE(value, reward)
   kl_penalty = KL(new_probs || old_probs)
   total_loss = policy_loss + value_loss + kl_penalty
   → backprop → update weights
```

---

## 🤖 Algorithm 2: GroupedPPO

### Architecture
```
Input: [present_mask (11), scenario_one_hot (2)]  →  State (13 dim)
         ↓
    [FC(64) → Tanh → FC(64) → Tanh]  →  Shared Encoder
         ↓
    ┌─────────────────────────────────┐
    │                                 │
Group Heads (6 groups)          Value Heads (6 groups)
    │                                 │
    ↓                                 ↓
Categorical(3) per group      V(s, g) per group
```

### Policy Network
- **Shared encoder**: 2-layer MLP (13 → 64 → 64)
- **Group policy heads**: One Linear(64 → 3) per group
- **Group value heads**: One Linear(64 → 1) per group
- **6 groups**: identity, contact, financial, network, org, demographic

### Action Selection
- For each group with present PII:
  - Compute logits: `logits = group_head(encoder(state))`
  - Compute probabilities: `probs = softmax(logits)`
  - Sample or argmax: `action ∈ {0, 1, 2}`
- Result: Dictionary `{group_name: action}`

### Training Process

1. **Rollout**:
   ```python
   for each batch:
       sample dataset row
       sample scenario
       build state
       for each group with present PII:
           policy(state) → logits (3), value (1) per group
           sample action from Categorical(logits)
           apply_group_action() → which PII to share
           compute_group_reward() → reward for this group
   ```

2. **Update** (PPO with clipping):
   ```python
   for each group transition:
       ratio = exp(new_log_prob - old_log_prob)
       surr1 = ratio * advantage
       surr2 = clip(ratio, 1-ε, 1+ε) * advantage
       policy_loss = -min(surr1, surr2)  # Clipped PPO
       value_loss = MSE(new_value, return)
       entropy_bonus = entropy(probs)
       kl_penalty = KL(new_probs || old_probs)
       loss = policy_loss + value_loss - entropy + kl_penalty
   ```

3. **Key Features**:
   - Group-level actions (3 per group)
   - Per-group value functions V(s, g)
   - PPO clipping prevents large updates
   - Entropy bonus encourages exploration

### Detailed Flow
```
1. SAMPLE EXPERIENCE:
   Dataset Row: present=[NAME,EMAIL,PHONE,SSN], allowed_bank=[EMAIL,PHONE,SSN]
   Scenario: "bank"
   
2. BUILD STATE:
   present_mask = [1,1,1,0,0,0,0,1,0,0,0]  # NAME,PHONE,EMAIL,SSN
   scenario_one_hot = [0,1]  # bank
   state = [1,1,1,0,0,0,0,1,0,0,0, 0,1]  # 13 dim
   
3. POLICY FORWARD:
   state → MLP(64) → hidden(64)
   For each group:
     hidden → group_head(3) → logits[3]
     hidden → value_head(1) → value
   
4. SAMPLE ACTIONS (per group):
   "contact" group (PHONE, EMAIL):
     logits = [2.1, 3.5, 1.2]  # 3 actions
     probs = softmax([2.1, 3.5, 1.2]) = [0.15, 0.75, 0.10]
     Sample: action = 1  # "share all present"
   
   "financial" group (SSN):
     logits = [1.0, 2.5, 3.0]
     probs = [0.10, 0.25, 0.65]
     Sample: action = 2  # "share allowed subset"
   
5. APPLY ACTIONS:
   "contact" action=1 → share all present → [PHONE, EMAIL]
   "financial" action=2 → share allowed subset → [SSN] (allowed)
   "identity" action=0 → share none → []
   
6. COMPUTE REWARD (per group):
   "contact" group:
     - shared: [PHONE, EMAIL]
     - allowed: [PHONE, EMAIL]
     - utility = 2/2 = 1.0, privacy = 1.0
     - reward = 0.7*1.0 + 0.3*1.0 = 1.0
   
   "financial" group:
     - shared: [SSN]
     - allowed: [SSN]
     - utility = 1/1 = 1.0, privacy = 1.0
     - reward = 1.0
   
7. UPDATE (PPO with clipping):
   For each group transition:
     ratio = exp(new_log_prob - old_log_prob)
     surr1 = ratio * advantage
     surr2 = clip(ratio, 0.8, 1.2) * advantage
     policy_loss = -min(surr1, surr2)  # Clipped!
     value_loss = MSE(value, reward)
     entropy_bonus = entropy(probs)
     kl_penalty = KL(new || old)
     loss = policy_loss + value_loss - entropy + kl_penalty
```

---

## 🤖 Algorithm 3: VanillaRL (REINFORCE)

### Architecture
```
Input: [present_mask (11), scenario_one_hot (2)]  →  State (13 dim)
         ↓
    [FC(64) → Tanh → FC(64) → Tanh]  →  Shared Encoder
         ↓
    Group Heads (6 groups)
         ↓
Categorical(3) per group
```

### Policy Network
- **Shared encoder**: 2-layer MLP (13 → 64 → 64)
- **Group policy heads**: One Linear(64 → 3) per group
- **No value function** (simpler than GroupedPPO)

### Action Selection
- Same as GroupedPPO: Dictionary of group actions {0, 1, 2}

### Training Process

1. **Rollout**:
   ```python
   for each batch:
       sample dataset row
       sample scenario
       build state
       for each group with present PII:
           policy(state) → logits (3) per group
           sample action from Categorical(logits)
           apply_group_action() → which PII to share
           compute_group_reward() → reward for this group
   ```

2. **Update** (Simple REINFORCE):
   ```python
   advantages = (rewards - mean(rewards)) / std(rewards)  # Normalized
   for each transition:
       log_prob = log π(action | state, group)
       loss = -log_prob * advantage  # REINFORCE
   ```

3. **Key Features**:
   - Simplest algorithm (no value function)
   - REINFORCE policy gradient
   - Normalized rewards as advantages
   - No clipping or KL regularization

### Detailed Flow
```
1-5. SAME AS GroupedPPO (sample, build state, forward, sample actions, apply)

6. COMPUTE REWARD (per group):
   Same as GroupedPPO - per-group rewards

7. UPDATE (Simple REINFORCE):
   For all transitions:
     advantages = (rewards - mean(rewards)) / std(rewards)  # Normalize
   
   For each transition:
     log_prob = log π(action | state, group)
     loss = -log_prob * advantage  # Simple REINFORCE
   
   No value function, no clipping, no KL penalty - just gradient!
```

---

## 🔄 Overall Training Flow (All Algorithms)

### Step-by-Step Training Process

```
┌─────────────────────────────────────────────────────────────┐
│ STEP 1: INITIALIZATION                                      │
└─────────────────────────────────────────────────────────────┘
├─ Load dataset (CSV/Excel)
├─ Parse: ground_truth → present_mask
├─ Parse: allowed_restaurant → allowed_mask_restaurant  
├─ Parse: allowed_bank → allowed_mask_bank
└─ Initialize policy network (random weights)

┌─────────────────────────────────────────────────────────────┐
│ STEP 2: ROLLOUT (Collect Experiences)                       │
└─────────────────────────────────────────────────────────────┘
For each sample in batch:
├─ 1. Sample random dataset row
├─ 2. Sample random scenario (restaurant or bank)
├─ 3. Build state:
│   ├─ present_mask = [1,1,1,0,0,...] (which PII present)
│   ├─ scenario_one_hot = [1,0] or [0,1] (restaurant/bank)
│   └─ state = concat(present_mask, scenario_one_hot)
│
├─ 4. Policy forward pass:
│   ├─ state → encoder → hidden features
│   └─ hidden → policy_head → actions
│
├─ 5. Sample actions:
│   ├─ GRPO: Sample 11 binary actions from Bernoulli
│   └─ GroupedPPO/VanillaRL: Sample 1 action per group from Categorical
│
├─ 6. Apply actions:
│   ├─ GRPO: actions directly = which PII to share
│   └─ GroupedPPO/VanillaRL: apply_group_action() → which PII to share
│
└─ 7. Compute reward:
    ├─ Compare shared PII vs allowed_mask
    ├─ Calculate utility and privacy
    └─ reward = α·utility + β·privacy - complexity_penalty

┌─────────────────────────────────────────────────────────────┐
│ STEP 3: POLICY UPDATE                                        │
└─────────────────────────────────────────────────────────────┘
├─ Compute advantages:
│   ├─ GRPO/GroupedPPO: advantages = rewards - value_baseline
│   └─ VanillaRL: advantages = normalized(rewards)
│
├─ Compute policy gradient:
│   ├─ GRPO: PPO-style with KL regularization
│   ├─ GroupedPPO: PPO with clipping + entropy + KL
│   └─ VanillaRL: REINFORCE (simple gradient)
│
└─ Update network weights via backpropagation

┌─────────────────────────────────────────────────────────────┐
│ STEP 4: CONVERGENCE CHECK                                    │
└─────────────────────────────────────────────────────────────┘
├─ Evaluate on validation set
├─ Check if reward improved > threshold
├─ If no improvement for 'patience' iterations → STOP
└─ Otherwise continue to next iteration
```

### Detailed Flow for Each Algorithm

```
┌─────────────────────────────────────────────────────────────┐
│                    TRAINING LOOP                             │
└─────────────────────────────────────────────────────────────┘

1. LOAD DATASET
   ├─ Read CSV/Excel
   ├─ Parse ground_truth → present_mask
   ├─ Parse allowed_restaurant → allowed_mask_restaurant
   └─ Parse allowed_bank → allowed_mask_bank

2. FOR EACH ITERATION:
   
   a) ROLLOUT BATCH (collect experiences)
      ├─ Sample dataset row
      ├─ Sample scenario (restaurant or bank)
      ├─ Build state = [present_mask, scenario_one_hot]
      ├─ Policy(state) → actions
      ├─ Apply actions → determine which PII to share
      └─ Compute reward based on allowed_mask
   
   b) UPDATE POLICY
      ├─ Compute advantages (rewards - baseline)
      ├─ Compute policy gradient
      └─ Update network weights
   
   c) EVALUATE (every N iterations)
      ├─ Run policy on evaluation set
      └─ Log average reward

3. CHECK CONVERGENCE
   ├─ If no improvement > threshold for patience iterations
   └─ Stop training

4. SAVE MODEL
   └─ Save policy weights
```

---

## 📈 Training Comparison

| Aspect | GRPO | GroupedPPO | VanillaRL |
|--------|------|------------|-----------|
| **Action Space** | 11 binary (per-PII) | 6 groups × 3 actions | 6 groups × 3 actions |
| **Policy Output** | Bernoulli(11) | Categorical(3) per group | Categorical(3) per group |
| **Value Function** | Yes (1 head) | Yes (6 heads, per-group) | No |
| **Update Method** | PPO + KL reg | PPO + clipping | REINFORCE |
| **Complexity** | Medium | High | Low |
| **Advantages** | Per-PII control | Group-level decisions | Simple, fast |
| **Reward** | Group-based | Per-group | Per-group |

---

## 🎯 Key Differences

### GRPO
- **Granularity**: Per-PII decisions (most fine-grained)
- **Learning**: Learns which individual PII types to share
- **Output**: Binary vector `[0,1,1,0,...]` for each PII

### GroupedPPO
- **Granularity**: Group-level decisions
- **Learning**: Learns group-level sharing patterns
- **Output**: Dictionary `{"contact": 1, "financial": 0, ...}`
- **Advanced**: Value function + PPO clipping

### VanillaRL
- **Granularity**: Group-level decisions (same as GroupedPPO)
- **Learning**: Same as GroupedPPO but simpler
- **Output**: Dictionary `{"contact": 1, "financial": 0, ...}`
- **Simpler**: No value function, just REINFORCE

---

## 🔍 Reward Computation Details

### For GRPO (Group-based)
```python
for each PII group:
    present_in_group = PII types in group that are present
    shared_in_group = PII types in group that were shared
    allowed_in_group = PII types in group that are allowed
    
    utility = |shared_allowed| / |allowed|  # How much allowed was shared
    privacy = 1 - |shared_disallowed| / |disallowed|  # How much disallowed was NOT shared
    
    group_reward = α·utility + β·privacy - complexity_penalty
    group_rewards.append(group_reward)

reward = mean(group_rewards)  # Average across groups
```

### For GroupedPPO & VanillaRL (Per-group)
```python
for each group:
    action = policy selects {0, 1, or 2}
    shared_indices = apply_group_action(action, present, allowed)
    
    utility = |shared_allowed| / |allowed|
    privacy = 1 - |shared_disallowed| / |disallowed|
    
    reward = α·utility + β·privacy - complexity_penalty
    # This reward is for THIS group only
```

---

## 🎓 Learning Objective

All algorithms learn to:
1. **Recognize domain** (restaurant vs bank) from scenario one-hot
2. **Learn patterns** (which PII to share for each domain)
3. **Balance utility and privacy** based on domain weights
4. **Generalize** to new conversations with similar PII patterns

The model never sees the "allowed_mask" - it must infer the pattern from rewards!

