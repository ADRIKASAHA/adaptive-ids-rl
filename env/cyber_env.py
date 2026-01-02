import gymnasium as gym
import numpy as np
#from gym import spaces
from gymnasium import spaces

class CyberEnv(gym.Env):
    def __init__(self, attack_labels):
        self.attack_labels = attack_labels
        self.index = 0
        self.observation_space = spaces.Box(0, 1, shape=(1,))
        self.action_space = spaces.Discrete(4)

    def reset(self):
        self.index = 0
        return np.array([self.attack_labels[self.index]])

    def step(self, action):
        attack = self.attack_labels[self.index]

        # reward logic (real detection-based)
        if attack == 1 and action != 0:
            reward = 10
        elif attack == 1 and action == 0:
            reward = -10
        else:
            reward = 1

        self.index += 1
        done = self.index >= len(self.attack_labels) - 1
        return np.array([attack]), reward, done, {}
