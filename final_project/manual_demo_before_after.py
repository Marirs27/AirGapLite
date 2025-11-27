"""
Train the GRPO Rule Agent briefly on the dataset,
compare decisions before/after training,
print learned allowed-details per domain,
and plot the training curve.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import torch.optim as optim

from utils.config import NUM_PII, NUM_SCENARIOS, PII_TYPES
from utils.mdp import ManualInput, decide_sharing_for_manual_input
from GRPO.grpo_policy import RulePolicy
from GRPO.grpo_train import (
    load_dataset_from_excel,
    rollout_batch,
    policy_gradient_update,
    evaluate_average_reward,
)

# ============================================================
#  NEW: Extract allowed-details per domain
# ============================================================

def infer_allowed_mask(policy, scenario_name: str):
    """
    Infer the agent's learned 'allowed' PII types for a domain
    by probing ONE PII at a time.
    """

    allowed_estimate = []

    for pii in PII_TYPES:
        manual = ManualInput(
            present_fields=[pii],
            scenario_name=scenario_name,
            allowed_fields_restaurant=[],
            allowed_fields_bank=[],
        )

        decision = decide_sharing_for_manual_input(policy, manual, deterministic=True)

        shared = []
        for fields in decision.shared_fields_by_group.values():
            shared.extend(fields)

        if pii in shared:
            allowed_estimate.append(pii)

    return allowed_estimate


# ============================================================
#  PRINTING HELPERS
# ============================================================

def print_decision(title, decision):
    print(f"\n=== {title} ===")
    print(f"Scenario: {decision.scenario_name}")
    print(f"Present fields: {decision.present_fields}\n")

    print("Actions by group (0=none, 1=share all, 2=share subset):")
    for g, a in decision.actions_by_group.items():
        print(f"  {g}: {a}")

    print("\nShared fields by group:")
    for g, fields in decision.shared_fields_by_group.items():
        print(f"  {g}: {fields}")
    print()


def run_test_case(policy, title, present, scenario_name, allowed_rest, allowed_bank):
    manual_input = ManualInput(
        present_fields=present,
        scenario_name=scenario_name,
        allowed_fields_restaurant=allowed_rest,
        allowed_fields_bank=allowed_bank,
    )
    decision = decide_sharing_for_manual_input(policy, manual_input, deterministic=True)
    print_decision(title, decision)


# ============================================================
#  MAIN TRAINING
# ============================================================

def main():
    # -------------------------------
    # Hyperparameters
    # -------------------------------
    NUM_ITERS = 200
    BATCH_SIZE = 64
    LOG_EVERY = 10

    # -------------------------------
    # Policy + Optimizer
    # -------------------------------
    policy = RulePolicy()  # <--- FIXED: no state_dim argument
    optimizer = optim.Adam(policy.parameters(), lr=3e-4)

    # -------------------------------
    # Manual BEFORE training
    # -------------------------------
    present = ["NAME", "EMAIL", "PHONE", "SSN"]

    manual_input = ManualInput(
        present_fields=present,
        scenario_name="restaurant",
        allowed_fields_restaurant=[],
        allowed_fields_bank=[],
    )

    before_decision = decide_sharing_for_manual_input(policy, manual_input, deterministic=True)
    print_decision("Decision BEFORE training", before_decision)

    # -------------------------------
    # Load dataset
    # -------------------------------
    excel_path = Path("final_project/690-Project-Dataset.csv")
    if not excel_path.exists():
        print(f"[WARN] Dataset not found at {excel_path}. Training skipped.")
        return

    dataset_rows = load_dataset_from_excel(str(excel_path))
    print(f"Loaded {len(dataset_rows)} rows from dataset.")

    # -------------------------------
    # Training loop
    # -------------------------------
    iters = []
    avg_rewards = []

    print("\nStarting GRPO training loop...")
    for it in range(1, NUM_ITERS + 1):
        trans = rollout_batch(policy, dataset_rows, batch_size=BATCH_SIZE)
        policy_gradient_update(policy, optimizer, trans, epochs=2)

        if it % LOG_EVERY == 0:
            avg_r = evaluate_average_reward(policy, dataset_rows, num_samples=200)
            iters.append(it)
            avg_rewards.append(avg_r)
            print(f"[Iter {it}] Avg reward: {avg_r:.3f}")

    # -------------------------------
    # AFTER training
    # -------------------------------
    after_decision = decide_sharing_for_manual_input(policy, manual_input, deterministic=True)
    print_decision("Decision AFTER training", after_decision)

    # ============================================================
    #        🌟 Learned Allowed Details Per Domain
    # ============================================================

    print("\n=== Learned Allowed Details (Restaurant) ===")
    print(infer_allowed_mask(policy, "restaurant"))

    print("\n=== Learned Allowed Details (Bank) ===")
    print(infer_allowed_mask(policy, "bank"))

    # -------------------------------
    # Training Curve
    # -------------------------------
    if iters:
        plt.figure()
        plt.plot(iters, avg_rewards)
        plt.xlabel("Iteration")
        plt.ylabel("Average Reward")
        plt.title("GRPO Training Curve")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("training_curve.png")
        print("Saved training_curve.png")


if __name__ == "__main__":
    main()
