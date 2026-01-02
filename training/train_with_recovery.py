import torch
from recovery.auto_recovery import AutoRecoverySystem

def train_with_recovery(attacks, policy):
    recovery_system = AutoRecoverySystem()
    rewards = []

    for a in attacks:
        state = torch.tensor([[a]], dtype=torch.float32)

        probs = policy(state)
        action = torch.argmax(probs).item()

        success, mttr = recovery_system.execute(action, a == 1)

        # Reward shaping
        if a == 1 and success:
            reward = 5     # attack prevented
        elif a == 0 and action == 0:
            reward = 2     # correct benign
        else:
            reward = -3    # failure

        rewards.append(reward)

    return rewards, recovery_system.recovery_log
