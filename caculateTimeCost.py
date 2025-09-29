
def CaculateTimeCost(machinesList):
    """
    按论文第三节B、第四节B计算makespan（最大完工时间）：
    1. 遍历所有机器的已完成工序，获取工序结束时间；
    2. 遍历所有机器的当前时间（未完成工序的当前进度）；
    3. 取所有时间的最大值作为makespan，加1e-6避免为0（兜底）。
    """
    all_times = []
    for machine in machinesList:
        # 1. 加入机器当前时间（论文第三节B：机器状态的核心属性）
        all_times.append(machine.currentTime)
        # 2. 加入机器已完成工序的结束时间（论文第三节B：工序状态的核心属性）
        for opera in machine.assignedOpera:  # assignedOpera为机器已完成的工序列表
            if opera.completed:  # 仅统计已完成工序（论文第四节B的makespan定义）
                all_times.append(opera.endTime)
    # 3. 计算最大值，加1e-6确保为正（避免初始状态全0的情况）
    makespan = max(all_times) if all_times else 1e-6
    makespan = max(makespan, 1e-6)  # 兜底：确保绝对不为0
    return makespan