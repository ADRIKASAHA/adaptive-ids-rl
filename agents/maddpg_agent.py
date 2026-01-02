# agents/maddpg_agent.py
import torch
import torch.nn as nn

class Actor(nn.Module):
    def __init__(self, obs_dim=1, act_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, act_dim)
        )

    def forward(self, x):
        return self.net(x)  # logits
