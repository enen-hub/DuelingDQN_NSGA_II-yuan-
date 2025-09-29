# 加入动态插入工件
# 功能：1.从指定文件(如Json)中提取动态工件的数据
#      2. 格式对齐与校验

import json
import os
from typing import List, Dict
from copy import deepcopy


def readInsertTaskData(dynamic_data_path: str) -> List[Dict]:
    """
    读取动态插入工件数据，输出标准化动态工序列表（适配后续解析与调度）
    :param dynamic_data_path: 动态工件文件路径（JSON格式，含多个动态工件）
    :return: 标准化动态工序列表，每个元素为一道动态工序的信息
    """
    # 1. 校验文件有效性
    if not os.path.exists(dynamic_data_path):
        raise FileNotFoundError(f"动态工件文件不存在：{dynamic_data_path}")
    if not dynamic_data_path.endswith(".json"):
        raise ValueError(f"动态工件文件需为JSON格式，当前：{dynamic_data_path}")

    # 2. 读取JSON文件（假设文件结构：{"dynamic_tasks": [{"arrival_time": 10, "job_id": 3, ...}, ...]}）
    with open(dynamic_data_path, "r", encoding="utf-8") as f:
        raw_dynamic_data = json.load(f)
    raw_dynamic_tasks = raw_dynamic_data.get("dynamic_tasks", [])
    if not raw_dynamic_tasks:
        raise ValueError(f"动态工件文件无有效数据：{dynamic_data_path}")

    # 3. 标准化动态工序数据（与parseData输出的标准化工序格式对齐）
    standardized_dynamic_tasks = []
    for task_idx, raw_task in enumerate(raw_dynamic_tasks):
        # 基础字段校验与补充（缺失字段用默认值）
        task = deepcopy(raw_task)
        # 动态工件核心字段：到达时间（必须存在）
        task["arrival_time"] = int(task.get("arrival_time", 0))
        if task["arrival_time"] < 0:
            raise ValueError(f"动态工序{task_idx + 1}到达时间不能为负：{task['arrival_time']}")

        # 工件/工序标识字段（与初始工件对齐）
        task["job_id"] = int(
            task.get("job_id", max([t.get("job_id", 0) for t in standardized_dynamic_tasks], default=0)) + 1)
        task["op_id"] = int(task.get("op_id", 1))  # 动态工件默认从工序1开始
        task["job_name"] = task.get("job_name", f"DynamicJob_{task['job_id']}")

        # 可选机器与加工时间（过滤无效机器，补充默认加工时间）
        raw_candidate_macs = task.get("candidate_machines", {})
        valid_candidate_macs = {}
        for mac_name, dur in raw_candidate_macs.items():
            dur = int(dur) if isinstance(dur, (int, float)) else 1
            if dur > 0:
                valid_candidate_macs[mac_name] = dur
        # 若无可选机器，默认标记为待分配（后续调度时补充）
        task["candidate_machines"] = valid_candidate_macs if valid_candidate_macs else {"to_assign": 1}
        task["candidate_durations"] = list(valid_candidate_macs.values()) if valid_candidate_macs else [1]

        # 状态标记（动态工件专属：未到达/已到达/已完成）
        task["is_dynamic"] = True  # 标记为动态工件
        task["arrival_status"] = "not_arrived"  # 初始状态：未到达
        task["completed"] = False  # 工序完成状态：初始未完成

        standardized_dynamic_tasks.append(task)

    # 4. 按到达时间升序排ks.append(task)

    # 4. 按到达时间升序排序（确保调度时按时间顺序处理动态工件）
    standardized_dynamic_tasks.sort(key=lambda x: x["arrival_time"])

    print(
        f"✅ 读取动态工件完成：共{len(standardized_dynamic_tasks)}道动态工序 | 最早到达时间：{standardized_dynamic_tasks[0]['arrival_time']}")
    return standardized_dynamic_tasks


# 测试用例（直接运行该文件验证）
if __name__ == "__main__":
    # 测试文件路径（需替换为你的动态工件JSON文件路径）
    test_dynamic_path = "dynamic_tasks_example.json"
    # 生成示例动态工件文件（仅测试用，实际无需此步骤）
    example_dynamic_data = {
        "dynamic_tasks": [
            {"arrival_time": 15, "job_id": 3, "op_id": 1, "candidate_machines": {"M2": 4, "M3": 5}},
            {"arrival_time": 20, "job_id": 4, "op_id": 1, "candidate_machines": {"M1": 3, "M4": 6}},
            {"arrival_time": 10, "job_id": 3, "op_id": 2, "candidate_machines": {"M3": 2, "M5": 3}}
        ]
    }
    with open(test_dynamic_path, "w", encoding="utf-8") as f:
        json.dump(example_dynamic_data, f, indent=2)

    # 调用函数验证
    try:
        dynamic_tasks = readInsertTaskData(test_dynamic_path)
        print("\n标准化动态工序示例（前2个）：")
        for task in dynamic_tasks[:2]:
            print(
                f"  工件{task['job_id']}工序{task['op_id']}：到达时间{task['arrival_time']} | 可选机器{task['candidate_machines']}")
    finally:
        # 删除测试文件（可选）
        if os.path.exists(test_dynamic_path):
            os.remove(test_dynamic_path)