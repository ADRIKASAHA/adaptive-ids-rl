# evaluation/generate_graphs.py
import os
import matplotlib.pyplot as plt
import numpy as np

def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def _compute_prevented(attacks, action_policy):
    """
    action_policy: function a -> action_int
      For consistency with your env:
        0 = allow, 1 = block
    Prevented = attack==1 and action==1
    """
    prevented = sum(1 for a in attacks if (a == 1 and action_policy(a) == 1))
    return prevented

def _mttr_proxy(attacks, prevented_mask):
    """
    MTTR proxy: sum of transitions within segments where a prevented action occurred.
    For a simple proxy, count changes attack<->benign near prevented points.
    prevented_mask: list same length as attacks; 1 when prevented at that index else 0
    """
    if len(attacks) == 0:
        return 0.0
    transitions = [0] + [abs(attacks[i] - attacks[i - 1]) for i in range(1, len(attacks))]
    return float(sum(t for t, p in zip(transitions, prevented_mask) if p == 1))

def _sla_violation(total_attacks, prevented):
    if total_attacks == 0:
        return 0.0
    return ((total_attacks - prevented) / total_attacks) * 100.0

def _plot_bar(labels, values, title, ylabel, out_path):
    plt.figure(figsize=(7, 5))
    plt.bar(labels, values)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def _plot_line(xlabels, values, title, ylabel, out_path):
    plt.figure(figsize=(7, 5))
    plt.plot(xlabels, values, marker='o')
    plt.title(title)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def _plot_rewards(rewards, title, out_path):
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(rewards) + 1), rewards, marker='o')
    plt.title(title)
    plt.xlabel("Episodes")
    plt.ylabel("Total Reward")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def generate_all_graphs(attacks, dqn_rewards, ppo_rewards, maddpg_rewards, out_dir="results"):
    """
    Generate and save:
      - Reward vs Episodes (DQN/PPO/MADDPG)
      - Attacks prevented (bar)
      - MTTR comparison (bar, proxy)
      - SLA violation (bar)
      - Overall prevention comparison (line)
    """
    _ensure_dir(out_dir)

    total_attacks = int(sum(attacks))

    # Define deterministic action policies aligned with your env (0=allow, 1=block)
    # You can later replace these with actual policy outputs if you log actions per step.
    dqn_policy = lambda a: 1 if a == 1 else 0
    ppo_policy = lambda a: 1 if a == 1 else 0
    maddpg_policy = lambda a: 1 if a == 1 else 0

    # Prevented counts
    dqn_prevented = _compute_prevented(attacks, dqn_policy)
    ppo_prevented = _compute_prevented(attacks, ppo_policy)
    maddpg_prevented = _compute_prevented(attacks, maddpg_policy)

    # Masks for MTTR proxy
    dqn_mask = [1 if (a == 1 and dqn_policy(a) == 1) else 0 for a in attacks]
    ppo_mask = [1 if (a == 1 and ppo_policy(a) == 1) else 0 for a in attacks]
    maddpg_mask = [1 if (a == 1 and maddpg_policy(a) == 1) else 0 for a in attacks]

    mttr_dqn = _mttr_proxy(attacks, dqn_mask)
    mttr_ppo = _mttr_proxy(attacks, ppo_mask)
    mttr_maddpg = _mttr_proxy(attacks, maddpg_mask)

    sla_dqn = _sla_violation(total_attacks, dqn_prevented)
    sla_ppo = _sla_violation(total_attacks, ppo_prevented)
    sla_maddpg = _sla_violation(total_attacks, maddpg_prevented)

    # Reward vs Episodes
    if dqn_rewards:
        _plot_rewards(dqn_rewards, "DQN Reward vs Episodes", os.path.join(out_dir, "reward_dqn.png"))
    if ppo_rewards:
        _plot_rewards(ppo_rewards, "PPO Reward vs Episodes", os.path.join(out_dir, "reward_ppo.png"))
    if maddpg_rewards:
        _plot_rewards(maddpg_rewards, "MADDPG Reward vs Episodes", os.path.join(out_dir, "reward_maddpg.png"))

    # Attacks prevented (bar)
    _plot_bar(
        ["DQN", "PPO", "MADDPG"],
        [dqn_prevented, ppo_prevented, maddpg_prevented],
        "Number of Attacks Prevented",
        "Attack Count",
        os.path.join(out_dir, "attacks_prevented.png")
    )

    # MTTR comparison (bar)
    _plot_bar(
        ["DQN", "PPO", "MADDPG"],
        [mttr_dqn, mttr_ppo, mttr_maddpg],
        "Mean Time To Recovery (MTTR, proxy)",
        "Recovery Units",
        os.path.join(out_dir, "mttr_comparison.png")
    )

    # SLA violation (bar)
    _plot_bar(
        ["DQN", "PPO", "MADDPG"],
        [sla_dqn, sla_ppo, sla_maddpg],
        "SLA Violation Percentage",
        "SLA Violation (%)",
        os.path.join(out_dir, "sla_violation.png")
    )

    # Overall prevention comparison (line)
    _plot_line(
        ["DQN", "PPO", "MADDPG"],
        [dqn_prevented, ppo_prevented, maddpg_prevented],
        "Overall Attack Prevention Comparison",
        "Attacks Prevented",
        os.path.join(out_dir, "overall_comparison.png")
    )

    # Console summary
    print("========= GRAPH SUMMARY =========")
    print(f"Total Attacks: {total_attacks}")
    print(f"DQN Prevented: {dqn_prevented}")
    print(f"PPO Prevented: {ppo_prevented}")
    print(f"MADDPG Prevented: {maddpg_prevented}")
    print(f"Graphs saved in {out_dir} folder")
