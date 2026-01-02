# training/train_maddpg.py
import torch
import torch.optim as optim
from env.cyber_env import CyberEnv
from agents.maddpg_agent import Actor

def train_maddpg(attacks, n_agents=3):
    """
    Simplified multi-actor training:
    - Each actor proposes an action (logits).
    - Majority-vote discrete action is applied in env.
    - Each actor updates to increase its chosen action logit weighted by reward.
    """
    env = CyberEnv(attacks)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    actors = [Actor(act_dim=2).to(device) for _ in range(n_agents)]
    opts = [optim.Adam(actor.parameters(), lr=1e-3) for actor in actors]

    # Robust reset handling for Gymnasium vs legacy
    reset_out = env.reset()
    if isinstance(reset_out, tuple) and len(reset_out) == 2:
        obs, _ = reset_out
    else:
        obs = reset_out

    rewards = []
    terminated = False
    while not terminated:
        state_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)

        logits_list = [actor(state_t) for actor in actors]          # each [1,2]
        actions = [int(torch.argmax(l).item()) for l in logits_list]
        action = max(set(actions), key=actions.count)

        step_out = env.step(action)
        # Gymnasium: (obs, reward, terminated, truncated, info)
        if isinstance(step_out, tuple) and len(step_out) == 5:
            next_obs, reward, terminated, _, _ = step_out
        else:
            next_obs, reward, terminated, _ = step_out

        for i, logits in enumerate(logits_list):
            chosen_logit = logits[0, actions[i]]
            loss = -chosen_logit * float(reward)
            opts[i].zero_grad()
            loss.backward()
            opts[i].step()

        rewards.append(float(reward))
        obs = next_obs

    return rewards
