import torch
from env.cyber_env import CyberEnv
from agents.dqn_agent import DQN

def train_dqn(attacks):
    env = CyberEnv(attacks)
    model = DQN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    rewards = []
    state = env.reset()

    for _ in range(len(attacks)):
        state_tensor = torch.tensor(state, dtype=torch.float32)
        q_values = model(state_tensor)
        action = torch.argmax(q_values).item()

        next_state, reward, done, _ = env.step(action)

        # Convert reward to tensor
        reward_tensor = torch.tensor([reward], dtype=torch.float32)

        # Simple loss: negative Q-value for chosen action
        loss = -q_values[action]

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        rewards.append(reward)
        state = next_state
        if done:
            break

    return rewards
