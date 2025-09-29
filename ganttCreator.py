

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import List
from copy import deepcopy
from clMachine import Machine  
from random import randint


def createGanttChart(machines: List[Machine], save_path: str = "gantt_chart.png") -> None:
    """
    生成调度结果的甘特图：可视化每台机器的工序加工安排
    :param machines: 训练后含工序信息的 Machine 实体列表
    :param save_path: 甘特图保存路径（默认保存为 gantt_chart.png）
    """
    # 1. 过滤无效机器（无已分配工序的机器不展示）
    valid_machines = [mac for mac in machines if hasattr(mac, "assignedOpera") and mac.assignedOpera]
    if not valid_machines:
        raise ValueError("无有效工序数据，无法生成甘特图（请先执行调度训练）")

    # 2. 初始化图表（设置大小、分辨率）
    plt.figure(figsize=(12, 0.8 * len(valid_machines)), dpi=300)
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']  # 避免中文乱码（如需中文可替换为 'SimHei'）

    # 3. 定义颜色映射（不同工件用不同颜色，避免重复）
    job_color_map = {}  # {工件名: 颜色代码}
    def get_job_color(job_name: str) -> str:
        if job_name not in job_color_map:
            # 生成随机RGB颜色（避免过暗）
            r = randint(50, 200)
            g = randint(50, 200)
            b = randint(50, 200)
            job_color_map[job_name] = f"#{r:02x}{g:02x}{b:02x}"
        return job_color_map[job_name]

    # 4. 绘制甘特图（逐机器、逐工序绘制）
    y_pos = range(len(valid_machines))  # 纵轴位置（每台机器占一行）
    max_end_time = 0  # 记录最大结束时间（用于设置横轴范围）

    for idx, machine in enumerate(valid_machines):
        machine_name = machine.name  # 机器名（如 "M1"）
        # 遍历机器已分配的工序（按开始时间排序）
        sorted_ops = sorted(machine.assignedOpera, key=lambda x: x.startTime)

        for op in sorted_ops:
            # 提取工序关键信息（需与你的 Job 类字段对齐）
            job_name = op.itinerary  # 工件名（如 "Job1"）
            op_name = f"{job_name}_Op{op.idOperation}"  # 工序名（如 "Job1_Op1"）
            start_time = op.startTime  # 工序开始时间
            end_time = op.endTime  # 工序结束时间
            duration = end_time - start_time  # 工序加工时长

            # 绘制工序色块（矩形）
            rect = mpatches.Rectangle(
                (start_time, idx - 0.3),  # 左下角坐标（x=开始时间，y=机器行位置-偏移）
                duration,  # 矩形宽度（加工时长）
                0.6,       # 矩形高度（机器行高度的60%，避免拥挤）
                facecolor=get_job_color(job_name),
                edgecolor="black",
                linewidth=0.5
            )
            plt.gca().add_patch(rect)

            # 在色块中间添加工序名和时长（避免文字溢出）
            text_x = start_time + duration / 2  # 文字x坐标（色块中间）
            text_y = idx  # 文字y坐标（机器行中间）
            plt.text(
                text_x, text_y,
                f"{op_name}\n({duration})",
                ha="center", va="center",  # 水平/垂直居中
                fontsize=8, fontweight="bold"
            )

            # 更新最大结束时间
            if end_time > max_end_time:
                max_end_time = end_time

    # 5. 设置图表标签与样式
    plt.yticks(y_pos, [mac.name for mac in valid_machines], fontsize=10)  # 纵轴：机器名
    plt.xlabel("Time (Processing Duration)", fontsize=12, fontweight="bold")  # 横轴：时间
    plt.title("DFJSS Scheduling Gantt Chart", fontsize=14, fontweight="bold", pad=20)  # 标题

    # 设置横轴范围（留10%余量，避免最后一个工序紧贴边缘）
    plt.xlim(0, max_end_time * 1.1)
    # 隐藏顶部和右侧边框，让图表更简洁
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)

    # 6. 添加图例（工件名→颜色映射）
    legend_handles = [
        mpatches.Patch(color=color, label=job_name)
        for job_name, color in job_color_map.items()
    ]
    plt.legend(
        handles=legend_handles,
        loc="upper right",  # 图例位置（右上角）
        bbox_to_anchor=(1.25, 1),  # 调整图例位置，避免遮挡图表
        fontsize=8
    )

    # 7. 保存图表（bbox_inches="tight" 避免图例被截断）
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()

    print(f"✅ 甘特图已保存至：{save_path}")
    print(f"📊 图表信息：共{len(valid_machines)}台机器 | 最大完工时间：{max_end_time}")


# ---------------------- 测试用例（与训练流程联动） ----------------------
if __name__ == "__main__":
    from GA_traniner import off_train_QNGA
    from policyNet import Policy
    from get_fjs import readData
    from parseData import parseData
    from convert import convert_sample_to_entities

    # 1. 准备训练数据（读取→解析→实体转换）
    test_data_path = r"E:\xuexi\xiangmu\chejiandiaodu\shenduQwangluo\dataset\10x6\dfjss_dataset_10x6_seed0.json"
    raw_info, raw_jobs, raw_machines = readData(test_data_path)
    parsed_info, parsed_jobs, parsed_machines = parseData(raw_info, raw_jobs, raw_machines)
    temp_sample = {
        "machines": parsed_machines,
        "static_jobs": [j for j in parsed_jobs if not j["is_dynamic"]],
        "dynamic_jobs": [j for j in parsed_jobs if j["is_dynamic"]]
    }
    machines, itineraries = convert_sample_to_entities(temp_sample)
    jobsList = [job for itin in itineraries for job in itin.tasksList]

    # 2. 执行一次调度训练（获取含工序信息的 Machine 列表）
    policy = Policy(in_features=8, gcn_hidden=64, num_heads=4, fc_hidden=32)
    trained_policy, makespan_history = off_train_QNGA(
        policy=policy,
        jobsList=jobsList,
        machinesList=machines,
        maxIter=1  # 仅训练1轮，快速获取调度结果
    )

    # 3. 生成甘特图
    createGanttChart(machines, save_path="/root/autodl-tmp/result/GanttChart/test_gantt_chart.png")