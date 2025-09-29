# file: scheduling_metrics.py
import torch
from collections import defaultdict
import numpy as np


# --- 辅助函数：将机器名映射到整数ID ---
def _get_machine_id_map(all_schedules_flat):
    unique_machines = sorted(list(set(op.assignedMachine for op in all_schedules_flat if op.assignedMachine is not None)))
    return {name: i for i, name in enumerate(unique_machines)}

# --- 辅助函数：将工件ID映射到整数ID ---
def _get_job_id_map(all_schedules_flat, all_jobs_data):
    all_itineraries = set(op.idItinerary for op in all_schedules_flat)
    for job_data_dict in all_jobs_data: # 遍历所有jobs_data字典
        all_itineraries.update(job_data_dict.keys())
    unique_itineraries = sorted(list(all_itineraries))
    return {it: i for i, it in enumerate(unique_itineraries)}


# --- 批量计算 cmax ---
def batch_calculate_cmax(batch_final_schedules_flat: list, batch_idx_map: torch.Tensor, device="cpu"):
    """
    批量计算Cmax。
    Args:
        batch_final_schedules_flat: 所有个体final_schedule展平后的列表。
        batch_idx_map: 每个工序所属的个体索引张量。
        device: 计算设备。
    Returns:
        torch.Tensor: 每个个体的Cmax张量。
    """
    if not batch_final_schedules_flat:
        return torch.tensor([], dtype=torch.float32, device=device)

    # 从Python对象列表中提取endTime属性 (CPU)
    end_times_list = [op.endTime for op in batch_final_schedules_flat]

    # 将Python列表转换为PyTorch张量并移动到指定设备 (CPU -> GPU)
    end_times_tensor = torch.tensor(end_times_list, dtype=torch.float32, device=device)

    # 找到每个个体的最大完工时间
    # batch_idx_map 告诉每个 end_time 属于哪个批次中的个体
    # torch_scatter.scatter_max 是最理想的，但这里使用 torch.max 和索引模拟
    
    # 假设 batch_idx_map 已经从 NSGAII 端传来，并且是 contiguous
    num_individuals = batch_idx_map.max().item() + 1 if batch_idx_map.numel() > 0 else 0
    if num_individuals == 0:
        return torch.tensor([], dtype=torch.float32, device=device)

    # 初始化每个个体的Cmax为负无穷
    batch_cmax_tensor = torch.full((num_individuals,), float('-inf'), device=device)
    
    # 使用 scatter_max_ (如果可用，但不是内置的) 或手动迭代 / 排序
    # 手动迭代：按批次索引分组并取最大值
    # 这仍然包含一个Python循环，但循环次数是 batch_size 而不是 final_schedule 长度
    # 更高效的方法是先对 batch_idx_map 和 end_times_tensor 排序，然后用unique_consecutive分组
    
    # 这里用一个简单的迭代实现，如果 batch_size 不大，尚可接受
    for i in range(num_individuals):
        current_individual_end_times = end_times_tensor[batch_idx_map == i]
        if current_individual_end_times.numel() > 0:
            batch_cmax_tensor[i] = torch.max(current_individual_end_times)
        else:
            batch_cmax_tensor[i] = 0.0 # 如果某个个体没有工序，Cmax为0

    return batch_cmax_tensor # 返回一个张量，每个元素是一个个体的Cmax


# --- 批量计算 ltotal ---
def batch_calculate_ltotal(batch_final_schedules_flat: list, batch_idx_map: torch.Tensor, device="cpu"):
    """
    批量计算Ltotal。
    Args:
        batch_final_schedules_flat: 所有个体final_schedule展平后的列表。
        batch_idx_map: 每个工序所属的个体索引张量。
        device: 计算设备。
    Returns:
        torch.Tensor: 每个个体的Ltotal张量。
    """
    if not batch_final_schedules_flat:
        return torch.tensor([], dtype=torch.float32, device=device)

    # 1. CPU 端数据提取和映射
    op_durations_flat = []
    op_machine_names_flat = []

    machine_name_to_id = _get_machine_id_map(batch_final_schedules_flat)
    num_unique_machines_global = len(machine_name_to_id)

    for op in batch_final_schedules_flat:
        if op.assignedMachine is not None:
            op_durations_flat.append(op.duration)
            op_machine_names_flat.append(op.assignedMachine)
        # else: 如果没有机器，不计入负载，但 batch_idx_map 仍应包含其个体索引

    if not op_durations_flat:
        num_individuals = batch_idx_map.max().item() + 1 if batch_idx_map.numel() > 0 else 0
        return torch.zeros(num_individuals, dtype=torch.float32, device=device)


    # 2. 将数据转换为GPU张量 (CPU -> GPU)
    durations_tensor = torch.tensor(op_durations_flat, dtype=torch.float32, device=device)
    machine_ids_tensor = torch.tensor([machine_name_to_id[name] for name in op_machine_names_flat],
                                      dtype=torch.long, device=device)
    
    # 筛选掉没有机器分配的工序对应的个体索引
    valid_batch_idx_map = batch_idx_map[torch.tensor([op.assignedMachine is not None for op in batch_final_schedules_flat], device=device)]


    # 3. 在GPU上使用scatter_add_进行并行累加
    num_individuals = batch_idx_map.max().item() + 1 if batch_idx_map.numel() > 0 else 0
    batch_ltotal_tensor = torch.zeros(num_individuals, dtype=torch.float32, device=device)

    # 这里需要更复杂的逻辑来处理每个个体的 machine_load
    # 思路：为每个个体-机器对累加 duration
    # 创建一个大的 (num_individuals * num_unique_machines_global) 形状的张量
    # 然后用scatter_add_填充，最后对每个个体求和
    
    # 为每个工序生成一个唯一的 (individual_idx, machine_id) 组合索引
    # 例如：(0, machine_id_for_op1), (0, machine_id_for_op2), (1, machine_id_for_op3)
    # 这个组合索引需要映射到 (0 to num_individuals * num_unique_machines_global - 1) 的单一索引
    
    combined_indices = valid_batch_idx_map * num_unique_machines_global + machine_ids_tensor
    
    # 创建一个用于累加的张量
    temp_machine_loads_per_individual = torch.zeros(num_individuals * num_unique_machines_global, dtype=torch.float32, device=device)
    temp_machine_loads_per_individual.scatter_add_(dim=0, index=combined_indices, src=durations_tensor)
    
    # 重新塑形并对每个个体求和
    individual_machine_loads = temp_machine_loads_per_individual.view(num_individuals, num_unique_machines_global)
    batch_ltotal_tensor = torch.sum(individual_machine_loads, dim=1) # 对每个个体求和

    return batch_ltotal_tensor


# --- 批量计算 ttotal ---
def batch_calculate_ttotal(batch_final_schedules_flat: list, batch_jobs_data_flat: list, batch_idx_map: torch.Tensor, device="cpu"):
    """
    批量计算Ttotal。警告：此函数逻辑复杂，GPU化可能不带来性能提升，甚至可能更慢。
    Args:
        batch_final_schedules_flat: 所有个体final_schedule展平后的列表。
        batch_jobs_data_flat: 所有个体jobs_data字典展平后的列表（或类似结构）。
        batch_idx_map: 每个工序所属的个体索引张量。
        device: 计算设备。
    Returns:
        torch.Tensor: 每个个体的Ttotal张量。
    """
    if not batch_final_schedules_flat:
        return torch.tensor([], dtype=torch.float32, device=device)

    # 1. CPU 端数据提取和映射
    itinerary_to_idx = _get_job_id_map(batch_final_schedules_flat, batch_jobs_data_flat)
    num_unique_itineraries_global = len(itinerary_to_idx) # 全局唯一的工件ID数量

    op_itineraries_flat = []
    op_end_times_flat = []
    for op in batch_final_schedules_flat:
        op_itineraries_flat.append(op.idItinerary)
        op_end_times_flat.append(op.endTime)
    
    # 2. 转换为 GPU 张量 (CPU -> GPU)
    op_itinerary_indices_flat = torch.tensor([itinerary_to_idx[it] for it in op_itineraries_flat],
                                            dtype=torch.long, device=device)
    op_end_times_tensor_flat = torch.tensor(op_end_times_flat, dtype=torch.float32, device=device)

    num_individuals = batch_idx_map.max().item() + 1 if batch_idx_map.numel() > 0 else 0
    batch_ttotal_tensor = torch.zeros(num_individuals, dtype=torch.float32, device=device)
    
    if num_individuals == 0:
        return batch_ttotal_tensor

    # 3. 为每个个体准备其对应的 due_dates_tensor
    # 这部分比较复杂，因为每个个体的 jobs_data 可能不同
    # 简化的方法是：构建一个所有 unique_itineraries_global 的 due_date 字典，
    # 然后从中提取每个个体的 due_date。
    
    # 创建一个全局的 due_date 张量
    global_due_dates_tensor = torch.zeros(num_unique_itineraries_global, dtype=torch.float32, device=device)
    for it_name, it_idx in itinerary_to_idx.items():
        # 这里需要从 batch_jobs_data_flat 中找到对应的 due_date
        # 简化：假设所有 jobs_data 都可以合并成一个全局字典
        # 实际操作中，jobs_data是per-individual的，需要更精细的处理
        for jobs_data_dict in batch_jobs_data_flat: # 这里需要找到与当前个体对应的jobs_data
            if it_name in jobs_data_dict and "due_date" in jobs_data_dict[it_name]:
                global_due_dates_tensor[it_idx] = jobs_data_dict[it_name]["due_date"]
                break # 找到第一个就用，或者取min/max，取决于逻辑

    # 4. 计算每个工件的最终完工时间 (在GPU上模拟 defaultdict 的 max 更新)
    # 这需要处理 per-individual 的工件完工时间
    # 创建一个 (num_individuals, num_unique_itineraries_global) 的张量
    # 存储每个个体中每个工件的完工时间
    per_individual_job_completion_times = torch.full(
        (num_individuals, num_unique_itineraries_global), 
        float('-inf'), device=device
    )

    # 为每个 (个体索引, 工件索引) 对生成一个组合索引
    # (batch_idx_map, op_itinerary_indices_flat)
    
    # 筛选掉没有任何工序的个体
    # 这里需要确保 batch_idx_map 和 op_itinerary_indices_flat 是对齐的
    
    combined_op_indices = batch_idx_map * num_unique_itineraries_global + op_itinerary_indices_flat
    
    # 使用 scatter_max 找到每个 (个体, 工件) 对的最大完工时间
    # 这需要 torch_scatter 库，或非常复杂的内置 torch 操作。
    # 模拟方法：
    # 1. 扁平化
    # 2. 排序 (combined_op_indices)
    # 3. unique_consecutive 分组
    # 4. 循环分组取 max
    
    # 扁平化的操作数，只考虑有工序的部分
    valid_op_count = op_itinerary_indices_flat.numel()
    
    # 使用scatter_reduce或手动迭代（这里采用手动迭代，假设 valid_op_count 不会超大）
    # 对于每个工序，更新其对应个体中该工件的完工时间
    for k in range(valid_op_count):
        ind_idx = batch_idx_map[k]
        it_idx = op_itinerary_indices_flat[k]
        end_time = op_end_times_tensor_flat[k]
        per_individual_job_completion_times[ind_idx, it_idx] = \
            torch.max(per_individual_job_completion_times[ind_idx, it_idx], end_time)

    # 5. 在GPU上计算每个个体的总延迟
    # 对于每个个体，计算其所有工件的延迟，然后求和
    for ind_idx in range(num_individuals):
        # 当前个体的工件完工时间
        current_individual_completion_times = per_individual_job_completion_times[ind_idx, :]
        # 筛选出有实际完工时间的工件（非-inf）
        valid_completion_times_mask = current_individual_completion_times != float('-inf')
        
        if valid_completion_times_mask.any():
            # 获取对应的截止日期
            current_due_dates = global_due_dates_tensor # (这里简化，假设所有个体的due_date都是一致的全局due_date)
                                                      # 实际需要根据jobs_data_for_this_individual获取
                                                      # 或者在global_due_dates_tensor中只填充当前个体有的itinerary的due_date
            
            # 只有有实际完成时间的工件才计算延迟
            tardiness_for_individual_jobs = torch.max(
                torch.tensor(0.0, device=device), 
                current_individual_completion_times[valid_completion_times_mask] - current_due_dates[valid_completion_times_mask]
            )
            batch_ttotal_tensor[ind_idx] = torch.sum(tardiness_for_individual_jobs)
        else:
            batch_ttotal_tensor[ind_idx] = 0.0 # 如果个体没有任何工序，总延迟为0

    return batch_ttotal_tensor # 返回每个个体的Ttotal张量


# 原始的非批量版本可以保留作为fallback或单例测试，但不会在NSGAII中使用
def calculate_cmax_single(final_schedule: list, device="cpu"):
    if not final_schedule: return 0.0
    end_times_list = [op.endTime for op in final_schedule]
    end_times_tensor = torch.tensor(end_times_list, dtype=torch.float32, device=device)
    return torch.max(end_times_tensor).item()

def calculate_ltotal_single(final_schedule: list, device="cpu"):
    if not final_schedule:
        return torch.tensor(0.0, device=device).item()

    op_durations = []
    op_machine_names = []
    
    # 收集数据 (CPU 部分)
    machine_name_to_id = _get_machine_id_map(final_schedule)
    num_unique_machines = len(machine_name_to_id)

    for op in final_schedule:
        if op.assignedMachine is not None:
            op_durations.append(op.duration)
            op_machine_names.append(op.assignedMachine)

    if not op_durations:
        return torch.tensor(0.0, device=device).item()

    # 数据传输到 GPU
    durations_tensor = torch.tensor(op_durations, dtype=torch.float32, device=device)
    machine_ids_tensor = torch.tensor([machine_name_to_id[name] for name in op_machine_names],
                                      dtype=torch.long, device=device)

    # GPU 计算
    machine_loads_tensor = torch.zeros(num_unique_machines, dtype=torch.float32, device=device)
    machine_loads_tensor.scatter_add_(dim=0, index=machine_ids_tensor, src=durations_tensor)

    total_ltotal_tensor = torch.sum(machine_loads_tensor)

    return total_ltotal_tensor.item()


def calculate_ttotal_single(final_schedule:list,jobs_data:dict, device="cpu"):
    """ 计算总延迟时间（Total Tardiness,T_total） (CPU 版本，保留以供参考)"""
    if not final_schedule:
        return 0.0
    job_completion_times = defaultdict(float)
    for op in final_schedule:
        if op.endTime > job_completion_times[op.idItinerary]:
            job_completion_times[op.idItinerary] = op.endTime
    total_tardiness = 0.0
    for job_id,completion_time in job_completion_times.items():
        try:
            due_date = jobs_data[job_id]["due_date"]
            tardiness = max(0,completion_time - due_date)
            total_tardiness += tardiness
        except KeyError:
            print(
                f"Warning: Job ID '{job_id}' or its due date not found in jobs_data. Skipping for T_total calculation.")
    return total_tardiness