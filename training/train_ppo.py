# training/train_ppo.py
import torch
import torch.optim as optim
from torch.distributions import Categorical
from agents.ppo_agent import PPOPolicy

def train_ppo(attacks, epochs=3, rollout_size=4096, gamma=0.99):
    """
    Memory-safe PPO-style policy gradient over the attack sequence:
    - Process the sequence in rollouts (mini-batches) to avoid huge tensors.
    - Loss: -(log_prob * normalized advantage). Advantage is reward-normalized per rollout.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = PPOPolicy(act_dim=2).to(device)
    optimizer = optim.Adam(policy.parameters(), lr=1e-3)

    reward_history = []

    n = len(attacks)
    for epoch in range(epochs):
        total_reward = 0.0

        for start in range(0, n, rollout_size):
            end = min(start + rollout_size, n)
            log_probs = []
            rewards = []

            for a in attacks[start:end]:
                state = torch.tensor([[float(a)]], dtype=torch.float32, device=device)
                logits = policy(state)
                dist = Categorical(logits=logits)
                action = dist.sample()
                log_prob = dist.log_prob(action)

                # reward aligned with env
                if action.item() == 1 and a == 1:
                    r = 2.0
                elif action.item() == 0 and a == 0:
                    r = 1.0
                else:
                    r = -2.0

                log_probs.append(log_prob)
                rewards.append(r)
                total_reward += r

            log_probs = torch.stack(log_probs)                                          # [T]
            rewards_t = torch.tensor(rewards, dtype=torch.float32, device=log_probs.device)

            # normalized advantage per rollout
            advantage = (rewards_t - rewards_t.mean()) / (rewards_t.std() + 1e-8)

            loss = -(log_probs * advantage).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        reward_history.append(total_reward)

    return reward_history
