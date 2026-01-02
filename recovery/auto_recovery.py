import time

class AutoRecoverySystem:
    def __init__(self):
        self.recovery_log = []

    def execute(self, action, is_attack):
        """
        action: RL agent action
        is_attack: ground truth from CSV
        """

        start_time = time.time()

        if not is_attack:
            recovery = "No Action"
            success = True

        elif action == 1:
            recovery = "IP Blocked"
            success = True

        elif action == 2:
            recovery = "Service Restarted"
            success = True

        elif action == 3:
            recovery = "VM Isolated"
            success = True

        elif action == 4:
            recovery = "Configuration Rolled Back"
            success = True

        else:
            recovery = "Recovery Failed"
            success = False

        end_time = time.time()

        mttr = round(end_time - start_time, 4)

        self.recovery_log.append({
            "action": recovery,
            "success": success,
            "mttr": mttr
        })

        return success, mttr
