import matplotlib.pyplot as plt
import os

def recovery_effectiveness_graph(logs):
    os.makedirs("results", exist_ok=True)

    success = sum(1 for l in logs if l["success"])
    failed = len(logs) - success

    plt.figure()
    plt.bar(["Recovered", "Failed"], [success, failed])
    plt.title("Auto-Recovery Effectiveness")
    plt.savefig("results/recovery_effectiveness.png")
    plt.close()
def mttr_graph(logs):
    mttr_values = [l["mttr"] for l in logs]

    plt.figure()
    plt.plot(mttr_values)
    plt.title("Mean Time To Recovery (MTTR)")
    plt.xlabel("Recovery Events")
    plt.ylabel("Time (seconds)")
    plt.savefig("results/mttr_recovery.png")
    plt.close()
