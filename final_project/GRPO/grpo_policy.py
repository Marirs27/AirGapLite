"""Neural policy for the GRPO Rule Agent (per-PII Bernoulli head)."""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.config import NUM_PII, NUM_SCENARIOS


class RulePolicy(nn.Module):
    """Simple MLP policy with:
        - Input: state = [PII-present mask, scenario one-hot]
        - Output:
            * Bernoulli logits for each PII (length = NUM_PII)
            * State-value baseline V(s)
    """

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        state_dim = NUM_PII + NUM_SCENARIOS

        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.policy_head = nn.Linear(hidden_dim, NUM_PII)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            state: [B, state_dim] or [state_dim]

        Returns:
            logits: [B, NUM_PII]  (Bernoulli logits per PII)
            value:  [B]           (scalar value per state)
        """
        if state.dim() == 1:
            state = state.unsqueeze(0)

        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        logits = self.policy_head(x)
        value = self.value_head(x).squeeze(-1)
        return logits, value

    @torch.no_grad()
    def act(self, state, deterministic: bool = True):
        """Sample or threshold actions for a *single* state.

        Returns:
            List[int] of length NUM_PII with 0/1 decisions.
        """
        if not isinstance(state, torch.Tensor):
            state = torch.tensor(state, dtype=torch.float32)

        logits, _ = self.forward(state)
        probs = torch.sigmoid(logits)[0]  # [NUM_PII]

        if deterministic:
            actions = (probs >= 0.5).long()
        else:
            dist = torch.distributions.Bernoulli(probs=probs)
            actions = dist.sample().long()

        return actions.tolist()
