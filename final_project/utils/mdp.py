"""
MDP helpers and manual decision interface for the GRPO Rule Agent.

IMPORTANT:
    - The policy chooses an action for every individual PII type
      (0 = do not share, 1 = share).
    - Grouping into identity/contact/financial/network is used only
      when printing decisions for humans.
"""

from dataclasses import dataclass
from typing import Dict, List

import torch

from utils.config import (
    PII_TYPES,
    TYPE2IDX,
    NUM_PII,
    GROUP2TYPEIDX,
    SCENARIO_NAME2ID,
    NUM_SCENARIOS,
)


@dataclass
class ManualInput:
    """
    What you pass from `manual_demo_before_after.py` for a single scenario.

    - present_fields: which PII types are present in the user's utterance
    - scenario_name:  "restaurant" or "bank"
    - allowed_fields_*: these are the policy goals for that scenario, used
      only for evaluation/debug – the agent NEVER sees them in its state.
    """

    present_fields: List[str]
    scenario_name: str
    allowed_fields_restaurant: List[str]
    allowed_fields_bank: List[str]


@dataclass
class DecisionOutput:
    scenario_name: str
    # For backwards compatibility with your existing demo script, we still
    # expose group-level actions (0=share none, 1=share all present,
    # 2=share subset), even though internally the policy acts per-PII.
    actions_by_group: Dict[str, int]
    shared_fields_by_group: Dict[str, List[str]]
    present_fields: List[str]


def fields_to_mask(fields: List[str]) -> List[int]:
    mask = [0] * NUM_PII
    for f in fields:
        if f in TYPE2IDX:
            mask[TYPE2IDX[f]] = 1
    return mask


def mask_to_fields(mask: List[int]) -> List[str]:
    return [PII_TYPES[i] for i, v in enumerate(mask) if v == 1]


def build_state(present_mask: List[int], scenario_id: int) -> torch.Tensor:
    """Concatenate PII-present mask with scenario one-hot.

    State dimension = NUM_PII + NUM_SCENARIOS.
    """
    scenario_oh = [0] * NUM_SCENARIOS
    scenario_oh[scenario_id] = 1
    state_vec = present_mask + scenario_oh
    return torch.tensor(state_vec, dtype=torch.float32)


def decide_sharing_for_manual_input(
    policy,
    manual: ManualInput,
    deterministic: bool = True,
) -> DecisionOutput:
    """
    Run the learned policy on a hand-crafted scenario.

    The agent:
      - Sees: which PII types are present + the scenario (restaurant/bank)
      - Outputs: a binary decision per PII (share / do not share)
    """

    present_mask = fields_to_mask(manual.present_fields)
    scenario_id = SCENARIO_NAME2ID[manual.scenario_name]

    # Build state and get per-PII 0/1 actions from the policy.
    state = build_state(present_mask, scenario_id)
    action_mask = policy.act(state, deterministic=deterministic)  # List[int], len = NUM_PII

    # Convert per-PII actions into group-level actions for pretty-printing.
    actions_by_group: Dict[str, int] = {}
    shared_fields_by_group: Dict[str, List[str]] = {}

    for group_name, type_indices in GROUP2TYPEIDX.items():
        # PII present in this group for this conversation
        present_indices = [i for i in type_indices if present_mask[i] == 1]
        if not present_indices:
            # No signal in this group for this example.
            actions_by_group[group_name] = 0
            shared_fields_by_group[group_name] = []
            continue

        shared_indices = [i for i in present_indices if action_mask[i] == 1]
        shared_fields = [PII_TYPES[i] for i in shared_indices]

        if not shared_indices:
            action_code = 0
        elif len(shared_indices) == len(present_indices):
            action_code = 1
        else:
            action_code = 2

        actions_by_group[group_name] = action_code
        shared_fields_by_group[group_name] = shared_fields

    return DecisionOutput(
        scenario_name=manual.scenario_name,
        actions_by_group=actions_by_group,
        shared_fields_by_group=shared_fields_by_group,
        present_fields=manual.present_fields,
    )
