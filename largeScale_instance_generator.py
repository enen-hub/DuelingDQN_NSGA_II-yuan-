# 自动生成大规模柔性作业车间调度实例
# 输出与现有数据集格式一致的JSON文件


import json
import os
import random
import numpy as np
from typing import Dict, Tuple


def instance_generator(
        save_dir: str,
        scale_name: str,
        seed: int,
        total_jobs: int,
        total_machines: int,
        min_ops_per_job: int,
        max_ops_per_job: int,
        min_process_time: int,
        max_process_time: int
) -> str:
    """
    生成大规模DFJSS实例，保存为JSON文件（与现有数据集格式对齐）
    :param save_dir: 实例保存根目录
    :param scale_name: 规模名称（如"200x20"，表示200工件20机器）
    :param seed: 随机种子（确保实例可复现）
    :param total_jobs: 总工件数
    :param total_machines: 总机器数
    :param min_ops_per_job: 每个工件最少工序数
    :param max_ops_per_job: 每个工件最多工序数
    :param min_process_time: 最小加工时间
    :param max_process_time: 最大加工时间
    :return: 生成的实例文件路径
    """
    # 1. 初始化随机种子（确保实例可复现）
    random.seed(seed)
    np.random.seed(seed)

    # 2. 创建保存目录（按规模分组，如"save_dir/200x20"）
    scale_save_dir = os.path.join(save_dir, scale_name)
    os.makedirs(scale_save_dir, exist_ok=True)

    # 3. 生成机器列表（与现有数据集的机器格式对齐）
    machines = []
    for mac_idx in range(total_machines):
        machines.append({
            "name": f"M{mac_idx + 1}",
            "time": 0,  # 初始时间
            "status": "normal"  # 机器状态：正常
        })

    # 4. 生成工件列表（含工序信息，与现有数据集的工件格式对齐）
    initial_jobs = []
    for job_id in range(1, total_jobs + 1):
        # 随机生成当前工件的工序数（在min-max之间）
        op_count = random.randint(min_ops_per_job, max_ops_per_job)
        for op_id in range(1, op_count + 1):
            # 随机选择2-4台机器作为当前工序的可选机器（模拟柔性特性）
            candidate_mac_count = random.randint(2, 4)
            candidate_macs = random.sample([f"M{idx + 1}" for idx in range(total_machines)], candidate_mac_count)
            # 为每台可选机器分配随机加工时间
            candidate_machine_dict = {}
            for mac_name in candidate_macs:
                candidate_machine_dict[mac_name] = random.randint(min_process_time, max_process_time)

            # 构造工序信息（与现有数据集的工序格式对齐）
            initial_jobs.append({
                "idItinerary": job_id,
                "idOperation": op_id,
                "itinerary": f"Job{job_id}",
                "colorOfItinerary": f"#{random.randint(0, 0xFFFFFF):06X}",  # 随机颜色
                "machine": candidate_machine_dict,
                "duration": list(candidate_machine_dict.values())[0]  # 默认加工时间（取第一个可选机器的时间）
            })

    # 5. 构造实例完整数据（与现有数据集的JSON结构完全对齐）
    instance_data = {
        "instance_info": {
            "scale": scale_name,
            "seed": seed,
            "generate_time": f"{random.randint(2023, 2024)}-{random.randint(1, 12):02d}-{random.randint(1, 28):02d}",
            "total_jobs": total_jobs,
            "total_machines": total_machines,
            "total_ops": len(initial_jobs)
        },
        "machines": machines,
        "initial_jobs": initial_jobs,
        "dynamic_new_itineraries": []  # 动态工件列表（默认空，可后续补充）
    }

    # 6. 保存实例文件（文件名格式：dfjss_dataset_规模_种子.json）
    save_filename = f"dfjss_dataset_{scale_name}_seed{seed}.json"
    save_path = os.path.join(scale_save_dir, save_filename)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(instance_data, f, ensure_ascii=False, indent=2)

    print(f"✅ 大规模实例生成完成：")
    print(f"  路径：{save_path}")
    print(f"  信息：{total_jobs}工件-{total_machines}机器 | {len(initial_jobs)}道工序 | 种子{seed}")
    return save_path


# 测试用例（直接运行该文件生成示例实例）
if __name__ == "__main__":
    # 生成"100x10"规模实例（100工件，10机器）
    instance_generator(
        save_dir="./large_scale_instances",
        scale_name="100x10",
        seed=1001,
        total_jobs=100,
        total_machines=10,
        min_ops_per_job=3,
        max_ops_per_job=5,
        min_process_time=2,
        max_process_time=10
    )