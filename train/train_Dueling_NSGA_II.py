# 解决 OpenMP 库冲突问题 - 必须在所有导入之前设置
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

import json
import torch
import csv
from datetime import datetime

from matplotlib import pyplot as plt
current_dir = os.path.dirname(os.path.abspath(__file__))
import sys
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from config import PARAMS
from data_loader import readData
from PolicyNet import Policy
from Dueling_NSGA_II import off_train_DuelingNSGA2
import numpy as np


def save_metrics_summary(log_dir, history, config, train_time):
    """将训练的所有三个目标的关键指标总结并保存为JSON文件。"""
    makespan_list = history.get('makespan', [])
    ltotal_list = history.get('ltotal', [])
    ttotal_list = history.get('ttotal', [])

    best_makespan = min(makespan_list) if makespan_list else float('inf')
    avg_makespan = np.mean(makespan_list) if makespan_list else float('inf')
    best_ltotal = min(ltotal_list) if ltotal_list else float('inf')
    avg_ltotal = np.mean(ltotal_list) if ltotal_list else float('inf')
    best_ttotal = min(ttotal_list) if ttotal_list else float('inf')
    avg_ttotal = np.mean(ttotal_list) if ttotal_list else float('inf')

    # <--- 对 config 的引用需要修正 --->
    metrics = {
        "experiment_config": {
            "model_type": config["model"]["type"],
            "instance_path": config["data"]["train_instance_path"],
        },
        "results": {
            "best_makespan": float(best_makespan),
            "average_makespan": float(avg_makespan),
            "best_ltotal": float(best_ltotal),
            "average_ltotal": float(avg_ltotal),
            "best_ttotal": float(best_ttotal),
            "average_ttotal": float(avg_ttotal),
            "training_time_seconds": float(train_time),
        },
        "full_history": {
            "makespan": [float(x) for x in makespan_list],
            "ltotal": [float(x) for x in ltotal_list],
            "ttotal": [float(x) for x in ttotal_list],
        }
    }

    metrics_path = os.path.join(log_dir, "metrics_summary.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"   - 关键指标已保存至: {os.path.basename(metrics_path)}")
    return {"makespan": best_makespan, "ltotal": best_ltotal, "ttotal": best_ttotal}


def plot_convergence_curves(log_dir, history, config):
    """绘制并保存所有三个目标的收敛曲线图（使用子图）。"""
    epochs = range(len(history.get('makespan', [])))

    fig, axes = plt.subplots(3, 1, figsize=(12, 18), sharex=True)
    fig.suptitle(
        f"Training Convergence Curves - {config['model']['type']}\nInstance: {os.path.basename(config['data']['train_instance_path'])}",
        fontsize=16)

    if 'makespan' in history and history['makespan']:
        axes[0].plot(epochs, history['makespan'], label="Makespan (Cmax)", color="blue")
        axes[0].axhline(y=min(history['makespan']), color='r', linestyle='--',
                        label=f"Best: {min(history['makespan']):.2f}")
        axes[0].set_ylabel("Makespan")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

    if 'ltotal' in history and history['ltotal']:
        axes[1].plot(epochs, history['ltotal'], label="Total Load (Ltotal)", color="green")
        axes[1].axhline(y=min(history['ltotal']), color='r', linestyle='--',
                        label=f"Best: {min(history['ltotal']):.2f}")
        axes[1].set_ylabel("Total Load")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

    if 'ttotal' in history and history['ttotal']:
        axes[2].plot(epochs, history['ttotal'], label="Total Tardiness (Ttotal)", color="purple")
        axes[2].axhline(y=min(history['ttotal']), color='r', linestyle='--',
                        label=f"Best: {min(history['ttotal']):.2f}")
        axes[2].set_ylabel("Total Tardiness")
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

    plt.xlabel("Epoch")
    curve_path = os.path.join(log_dir, "convergence_curves.png")
    plt.savefig(curve_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"   - 收敛曲线图已保存至: {os.path.basename(curve_path)}")


# -----------------------------------------------------------------------------
# 主执行函数 (整合了所有逻辑)
# -----------------------------------------------------------------------------
def main_experiment_runner():

    config = PARAMS

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
 
    experiment_name = f"{config['model']['type']}_{timestamp}"
    log_dir = os.path.join(project_root, "result", "logs", experiment_name)
    os.makedirs(log_dir, exist_ok=True)

    log_file_path = os.path.join(log_dir, "training_log.csv")

    print("--- Dueling-NSGA-II 实验开始 ---")
    print(f"实验名称: {experiment_name}")
    print(f"结果将保存在: {log_dir}")
    print("-" * 60)

    # --- 3. 加载数据 ---
    try:
        _, jobs_list, machines_list = readData(config["data"]["train_instance_path"])
        print(f"✅ 成功加载数据: {config['data']['train_instance_path']}")
    except Exception as e:
        print(f"❌ 数据加载失败: {e}")
        return

    # --- 4. 调用训练引擎 ---
    start_time = datetime.now()

    trained_policy, history = off_train_DuelingNSGA2(
        config=config,
        jobsList=jobs_list,
        machinesList=machines_list,
        log_path=log_file_path
    )

    train_time = (datetime.now() - start_time).total_seconds()

    # --- 5. 实验结果处理与保存 ---
    print("\n===== 保存实验结果 =====")

    # 保存最终模型
    model_save_path = os.path.join(log_dir, "final_policy_model.pth")
    torch.save(trained_policy.state_dict(), model_save_path)
    print(f"   - 最终模型已保存至: {os.path.basename(model_save_path)}")

    # 保存关键指标总结
    best_metrics = save_metrics_summary(log_dir, history, config, train_time)

    # 绘制并保存收敛曲线
    plot_convergence_curves(log_dir, history, config)

    # --- 6. 打印最终总结 ---
    print("-" * 60)
    print("🎉 实验全部完成!")
    print(f"本次实验最优结果:")
    print(f"   - Best Makespan (Cmax): {best_metrics['makespan']:.2f}")
    print(f"   - Best Total Load (Ltotal): {best_metrics['ltotal']:.2f}")
    print(f"   - Best Total Tardiness (Ttotal): {best_metrics['ttotal']:.2f}")


# --- 程序主入口 ---
if __name__ == "__main__":
    main_experiment_runner()
    