# 从文件.Json中读取原始数据，并返回元信息、工件列表、机器列表
import os
import json
import re
import random
from typing import List, Dict, Tuple, Optional, Union
from clJob import Job
from clMachine import Machine


def _read_single_fjs_file(file_path: str) -> Tuple[Dict, List[Job], List[Machine]]:
    """辅助函数：读取单个FJS JSON文件，返回 (元信息, Job实体列表, Machine实体列表)"""
    try:
        # 1. 解析文件路径中的规模和种子信息（适配生成脚本的文件名格式：dfjss_10x6_seed0.json）
        scale_match = re.search(r"(\d+x\d+)", file_path, re.IGNORECASE)  # 忽略大小写，适配"10×6"或"10x6"
        seed_match = re.search(r"seed(\d+)\.json", file_path)
        if not scale_match or not seed_match:
            raise ValueError(f"无法从文件路径{file_path}解析规模（如10x6）或种子信息")
        scale = scale_match.group(1).replace("×", "x")  # 统一为"10x6"格式
        seed = int(seed_match.group(1))

        # 2. 读取原始JSON数据
        with open(file_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        # 3. 解析 Machine 实体列表（严格匹配 clMachine.py 的 __init__ 定义：aName + time）
        machines = []
        machine_name_to_id = {}
        for idx, raw_mac in enumerate(raw_data.get("machines", [])):
            # 提取 Machine 必需参数：优先用JSON中的"name"（生成脚本存储的键），其次用"machineName"
            mac_name = raw_mac.get("name", raw_mac.get("machineName", f"M{idx + 1}"))
            # 提取机器时间：优先用"currentTime"（clMachine.py的属性），其次用"initial_time"（生成脚本存储的键）
            mac_current_time = raw_mac.get("currentTime", raw_mac.get("initial_time", 0))

            # 实例化 Machine 实体（严格匹配 __init__(aName, time) 参数）
            machine = Machine(aName=mac_name, time=mac_current_time)

            # 补充故障相关属性（适配动态场景逻辑）
            machine.has_fault = raw_mac.get("status") == "fault"  # 生成脚本中用"status"标识故障
            machine.fault_time = raw_mac.get("fault_time", 0)
            machine.repair_time = raw_mac.get("repair_time", 0)
            machine.runAning = 0 if machine.has_fault else 1  # 1=正常，0=故障（匹配clMachine.py）

            # 初始化已分配工序列表（避免后续调度时属性缺失）
            if not hasattr(machine, "assignedOpera"):
                machine.assignedOpera = []

            machine_name_to_id[mac_name] = idx
            machines.append(machine)

        # 4. 内部辅助：解析单个作业为 Job 实体（补充 aDueDate 参数）
        def _parse_job(raw_job: Dict, job_index: int, is_dynamic: bool, arrival_time: int = 0) -> Job:
            """解析单个作业字典为 Job 实体，严格匹配 __init__(..., aDueDate) 参数"""
            # 4.1 解析候选机器（确保非空，适配生成脚本的"candidate_machines"或"machine"键）
            raw_candidate_macs = raw_job.get("candidate_machines", raw_job.get("machine", {}))
            candidate_machines = {}
            for mac_name, dur in raw_candidate_macs.items():
                if mac_name in machine_name_to_id and isinstance(dur, (int, float)):
                    candidate_machines[mac_name] = int(dur)

            # 4.2 无可用机器时分配默认机器（避免调度逻辑异常）
            if not candidate_machines:
                if not machines:
                    raise ValueError(f"作业{job_index + 1}无可用机器：机器列表为空")
                default_mac = machines[0]
                default_mac_name = default_mac.name
                if default_mac_name not in machine_name_to_id:
                    machine_name_to_id[default_mac_name] = len(machine_name_to_id)
                candidate_machines[default_mac_name] = 1  # 默认加工时间1
                print(f"⚠️  作业{job_index + 1}无候选机器，分配默认机器：{default_mac_name}（加工时间1）")

            # 4.3 提取 Job 必需参数（含 aDueDate，匹配生成脚本的"due_date"键）
            aItineraryName = raw_job.get("itinerary", f"Job{job_index + 1}")
            aItineraryColor = raw_job.get("colorOfItinerary", f"#{random.randint(0, 0xFFFFFF):06X}")
            aTaskNumber = int(raw_job.get("idOperation", 1))  # 工序ID
            aItineraryNumber = int(raw_job.get("idItinerary", job_index + 1))  # 工件ID
            aMachineName = candidate_machines  # 候选机器字典
            aDuration = next(iter(candidate_machines.values()))  # 默认加工时间
            aDueDate = int(raw_job.get("due_date", aDuration * 1.2))  # 交货期（生成脚本存储的键）

            # 4.4 实例化 Job 实体（严格按 __init__ 参数顺序传入，含 aDueDate）
            job = Job(
                aItineraryName=aItineraryName,
                aItineraryColor=aItineraryColor,
                aTaskNumber=aTaskNumber,
                aItineraryNumber=aItineraryNumber,
                aMachineName=aMachineName,
                aDuration=aDuration,
                aDueDate=aDueDate  # 补充缺失的 aDueDate 参数
            )

            # 4.5 补充作业其他属性（适配调度逻辑）
            job.is_dynamic = is_dynamic
            job.arrival_time = arrival_time if is_dynamic else 0
            job.assignedMachine = ""  # 初始未分配机器
            job.completed = False     # 初始未完成
            job.completedRatio = 0    # 初始完成比例
            job.remainingOps = int(raw_job.get("remaining_ops", 0))  # 剩余工序数

            return job

        # 5. 解析静态作业（initial_jobs：生成脚本中的静态作业键）
        static_jobs = []
        for raw_job in raw_data.get("initial_jobs", []):
            static_jobs.append(_parse_job(
                raw_job=raw_job,
                job_index=len(static_jobs),
                is_dynamic=False
            ))

        # 6. 解析动态作业（dynamic_events：生成脚本中的动态事件键，从 new_itinerary.tasksList 提取）
        dynamic_jobs = []
        for raw_dyn in raw_data.get("dynamic_events", []):
            if raw_dyn["event_type"] == "new_job_arrival" and "new_itinerary" in raw_dyn:
                new_itinerary = raw_dyn["new_itinerary"]
                arrival_time = raw_dyn.get("arrival_time", 0)
                for task in new_itinerary.get("tasksList", []):
                    dynamic_jobs.append(_parse_job(
                        raw_job=task,
                        job_index=len(static_jobs) + len(dynamic_jobs),
                        is_dynamic=True,
                        arrival_time=arrival_time
                    ))

        all_jobs = static_jobs + dynamic_jobs

        # 7. 构建元信息（包含规模、种子、作业/机器数量）
        raw_info = {
            "metadata": {
                "scale": scale,
                "seed": seed,
                "source_file": file_path,
                "machine_count": len(machines),
                "static_job_count": len(static_jobs),
                "dynamic_job_count": len(dynamic_jobs),
                "total_job_count": len(all_jobs),
                "dynamic_event_types": [e["event_type"] for e in raw_data.get("dynamic_events", [])]
            }
        }

        print(f"✅ 成功读取: {os.path.basename(file_path)} | 作业数: {len(all_jobs)} | 机器数: {len(machines)}")
        return raw_info, all_jobs, machines

    except Exception as e:
        raise RuntimeError(f"读取文件{os.path.basename(file_path)}失败: {str(e)}") from e


def readData(data_source: str,
             is_batch: bool = False,
             max_samples: Optional[int] = None) -> Union[
    Tuple[Dict, List[Job], List[Machine]],
    Tuple[List[Dict], List[List[Job]], List[List[Machine]]]
]:
    """
    读取FJS调度数据（单个文件或批量文件）- 适配 Job(aDueDate) 和生成脚本格式
    :param data_source: 单个JSON文件路径或目录路径
    :param is_batch: 是否批量读取
    :param max_samples: 批量读取的最大样本数（None表示无限制）
    :return: 单文件模式返回 (元信息, Job列表, Machine列表)；批量模式返回 (元信息列表, Job列表列表, Machine列表列表)
    """
    # 验证数据源有效性
    if not os.path.exists(data_source):
        raise FileNotFoundError(f"数据源不存在: {data_source}")

    if is_batch:
        # 批量读取：遍历目录下所有符合格式的JSON文件
        if not os.path.isdir(data_source):
            raise NotADirectoryError(f"批量读取需传入目录路径: {data_source}")

        # 匹配生成脚本的文件名格式：dfjss_10x6_seed0.json（允许"×"或"x"）
        json_pattern = re.compile(r"dfjss_\d+[x×]\d+_seed\d+\.json", re.IGNORECASE)
        json_files = []
        for root, _, files in os.walk(data_source):  # 递归遍历子目录
            for filename in files:
                if json_pattern.match(filename):
                    json_files.append(os.path.join(root, filename))

        # 检查是否找到文件
        if not json_files:
            raise ValueError(f"目录{data_source}中未找到符合格式的JSON文件（格式要求：dfjss_规模_seed编号.json）")

        # 按种子编号排序（确保读取顺序一致）
        json_files.sort(key=lambda x: int(re.search(r"seed(\d+)\.json", x).group(1)))

        # 限制最大样本数
        if max_samples and len(json_files) > max_samples:
            json_files = json_files[:max_samples]

        print(f"📂 批量读取模式: 目录{os.path.basename(data_source)} | 找到{len(json_files)}个文件 | 加载{len(json_files)}个样本")

        # 批量存储结果
        all_raw_info = []
        all_jobs = []
        all_machines = []
        for file_path in json_files:
            info, jobs, machines = _read_single_fjs_file(file_path)
            all_raw_info.append(info)
            all_jobs.append(jobs)
            all_machines.append(machines)

        print(f"✅ 批量读取完成: 共加载{len(all_raw_info)}个样本")
        return all_raw_info, all_jobs, all_machines

    else:
        # 单文件读取：验证文件格式
        if not os.path.isfile(data_source) or not data_source.endswith(".json"):
            raise ValueError(f"单文件读取需传入JSON文件路径: {data_source}")
        if not re.search(r"dfjss_\d+[x×]\d+_seed\d+\.json", data_source, re.IGNORECASE):
            print(f"⚠️  文件名格式非标准（建议：dfjss_规模_seed编号.json），仍尝试读取")

        print(f"📄 单文件读取模式: 读取{os.path.basename(data_source)}")
        return _read_single_fjs_file(data_source)


# 测试代码（验证单文件和批量读取）
if __name__ == "__main__":
    # 1. 单文件读取测试（替换为你的实际文件路径）
    single_file = r"E:\xuexi\xiangmu\chejiandiaodu\shenduQwangluo\Dueling_NSGAII\dataset\10×6\dfjss_10x6_seed0.json"
    try:
        info, jobs, machines = readData(single_file)
        print(f"\n【单文件测试结果】")
        print(f"元信息: {info['metadata']}")

        # 你使用了 f-string，这是正确的解决方案！
        print(f"首个作业(ID: {jobs[0]['id']})（交货期: {jobs[0].due_date}）")
        print(f"首个机器: {machines[0]}（状态: {'故障' if machines[0].has_fault else '正常'}）")

    except Exception as e:
        print(f"\n【单文件测试失败】{e}")

    # 2. 批量读取测试（替换为你的实际目录路径）
    batch_dir = r"E:\xuexi\xiangmu\chejiandiaodu\shenduQwangluo\Dueling_NSGAII\dataset\10×6"
    try:
        all_info, all_jobs_list, all_machines_list = readData(batch_dir, is_batch=True, max_samples=2)
        print(f"\n【批量测试结果】")
        print(f"总样本数: {len(all_info)}")
        for i, (info, jobs, machines) in enumerate(zip(all_info, all_jobs_list, all_machines_list)):
            print(f"样本{i+1}: 规模{info['metadata']['scale']} | 作业数{len(jobs)} | 机器数{len(machines)}")
    except Exception as e:
        print(f"\n【批量测试失败】{e}")