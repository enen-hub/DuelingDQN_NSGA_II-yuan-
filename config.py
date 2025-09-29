PARAMS = {
    # --- 模型架构参数 (Model Architecture) ---
    "model": {
        "type": "Policy",  # 模型类型, 可选 "DuelingPolicy" 或 "SpatioTemporalPolicy"
        "raw_feat_dim": 11,               # 原始节点特征维度
        "embed_dim": 32,                  # 嵌入层维度
        "gcn_hidden": 64,                # GCN隐藏层维度
        "num_heads": 8,                  # 注意力头数
        "lstm_hidden": 64,               # LSTM隐藏层维度 (仅SpatioTemporalPolicy使用)
    },
    
    # --- 训练过程参数 (Training Process) ---
    "training": {
        "device": "cuda:0",              # 计算设备, "cuda:0" or "cpu"
        "max_iter": 1000,                # 训练的总轮次 (epochs)
        "learning_rate": 1e-5,           # 优化器学习率
        "batch_size": 64,                # 经验回放的批次大小
        "gamma": 0.9,                    # 折扣因子
        "memory_capacity": 100000,        # 经验回放池容量
    },

    # --- Agent探索策略参数 (Agent Exploration) ---
    "agent": {
        "epsilon_start": 0.9,            # 初始探索率
        "epsilon_end": 0.01,             # 最终探索率
        "epsilon_decay": 0.001,          # 探索率衰减步长
    },

    # --- NSGA-II "老师" 参数 (NSGA-II Teacher) ---
    "nsga2": {
        "population_size": 20,           # 种群大小
        "crossover_prob": 0.8,           # 交叉概率
        "mutation_prob": 0.1,            # 变异概率
        "max_generations": 100,          # 最大演化代数
    },

    # --- 目标权重 (Objective Weights for NSGA-II Reward) ---
    "weights": {
        "cmax": 0.5,
        "ltotal": 0.3,
        "ttotal": 0.2,
    },
    
    # --- 数据集路径 ---
    "data": {
        "train_instance_path": r"E:\xiazai\Dueling_NSGAII\dataset\10×6\dfjss_10x6_seed0.json",
        "test_instance_dir": r"E:\xiazai\Dueling_NSGAII\dataset\10×6"
    }
}
