# main.py
import pandas as pd
from agents.ppo_agent import PPOPolicy
from training.train_dqn import train_dqn
from training.train_ppo import train_ppo
from training.train_maddpg import train_maddpg

# Auto-Recovery
from training.train_with_recovery import train_with_recovery

# Graphs
from evaluation.generate_graphs import generate_all_graphs
from evaluation.recovery_graphs import (
    recovery_effectiveness_graph,
    mttr_graph
)
# ==========================
# LOAD REAL CSV DATA
# ==========================
df = pd.read_csv("data/ddos.csv")
# Adjust column name if your CSV doesn't have a leading space
label_col = " Label" if " Label" in df.columns else "Label"
attacks = (df[label_col] != "BENIGN").astype(int).tolist()

# ==========================
# TRAIN DQN
# ==========================
dqn_rewards = train_dqn(attacks)
print("DQN Training complete | Total Reward:", sum(dqn_rewards))

# ==========================
# TRAIN PPO (memory-safe rollouts)
# ==========================
ppo_rewards = train_ppo(attacks, epochs=3, rollout_size=4096)
print("PPO Training complete | Total Reward:", sum(ppo_rewards))

# ==========================
# TRAIN MADDPG (simplified majority-vote)
# ==========================
maddpg_rewards = train_maddpg(attacks, n_agents=3)
print("MADDPG Training complete | Total Reward:", sum(maddpg_rewards))

# ==========================
# AUTO-RECOVERY EXECUTION
# ==========================
print("\nStarting Auto-Recovery Execution...")

# Use PPO policy for recovery decisions
ppo_policy = PPOPolicy()

recovery_rewards, recovery_logs = train_with_recovery(
    attacks,
    ppo_policy
)

print("Auto-Recovery completed")
print("Total recovery actions:", len(recovery_logs))

# ==========================
# GENERATE ALL GRAPHS
# ==========================
print("\nGenerating graphs...")

# RL performance graphs
generate_all_graphs(
    attacks,
    dqn_rewards,
    ppo_rewards,
    maddpg_rewards
)

# Recovery graphs
recovery_effectiveness_graph(recovery_logs)
mttr_graph(recovery_logs)

print("\n✅ Project execution finished successfully")
print("📁 Check the 'results/' folder for all PNG graphs")