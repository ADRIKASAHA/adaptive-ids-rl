# agents/ppo_agent.py
import torch
import torch.nn as nn

class PPOPolicy(nn.Module):
    def __init__(self, obs_dim=1, act_dim=2):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, act_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        logits = self.fc3(x)  # logits for Categorical
        return logits
