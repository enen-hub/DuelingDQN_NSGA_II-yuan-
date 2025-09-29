


import torch
import copy
from CreatDisjunctiveGraph import creatDisjunctiveGraph


def get_features_of_node(disjunctive_graph, machine_list, device="cuda:0"):
    node_features = []
    machine_time_map = {machine.name: machine.currentTime for machine in machine_list}
    all_features = []

    for node_name in disjunctive_graph.nodes:
        node_data = disjunctive_graph.nodes[node_name]
        # 1. 补充节点类型标识（One-hot：S=0, E=1, 工序=2）
        if node_name == "S":  # 假设源节点名为"S"
            node_type = [1, 0, 0]
            # 虚拟节点特征：固定值（无工序属性）
            feat = node_type + [0, 0, 0, 0, 0, 0, 0]
            all_features.append(feat)
        elif node_name == "E":  # 假设汇节点名为"E"
            node_type = [0, 1, 0]
            feat = node_type + [0, 0, 0, 0, 0, 0, 0]
            all_features.append(feat)
        elif 'keyword' in node_data and hasattr(node_data['keyword'], 'idOperation'):
            # 2. 工序节点：保留原有特征，添加节点类型
            node_type = [0, 0, 1]
            job = node_data['keyword']
            feat = node_type + [
                1 if job.completed else 0,
                job.priority,
                job.idOperation,
                job.idItinerary,
                job.duration,
                job.duration / (machine_time_map.get(job.assignedMachine,
                                                     1e-6) + 1e-6) if job.assignedMachine is not None else job.duration,
                len(job.machine),
                1 if job.assignedMachine is not None else 0
            ]
            all_features.append(feat)

    if not all_features:
        raise ValueError("析取图中未找到有效Job节点！")

    # 关键优化：所有张量操作直接在GPU上进行
    feat_array = torch.tensor(all_features, dtype=torch.float32, device=device)  # 直接创建在GPU
    feat_min = feat_array.min(dim=0)[0]
    feat_max = feat_array.max(dim=0)[0]
    feat_range = torch.where(feat_max == feat_min, 1.0, feat_max - feat_min)

    # 归一化并生成最终特征（全程GPU操作）
    normalized_feats = (feat_array - feat_min) / feat_range
    normalized_feats = torch.nan_to_num(
        normalized_feats,
        nan=0.5,
        posinf=1.0,
        neginf=0.0
    )

    return normalized_feats  # 已在GPU上，无需再次迁移


def get_adjacent_matrix(disjunctive_graph, device="cuda:0"):
    node_list = list(disjunctive_graph.nodes)
    num_nodes = len(node_list)
    node_to_idx = {node_name: idx for idx, node_name in enumerate(node_list)}
    edges = []

    for u, v, edge_attrs in disjunctive_graph.edges(data=True):
        if u not in node_to_idx or v not in node_to_idx:
            continue
        u_idx = node_to_idx[u]
        v_idx = node_to_idx[v]
        # 1. 按论文区分边类型权重
        if edge_attrs.get('type') == 'CONJUNCTIVE':  # 连接弧（同一工件工序）
            weight = 0.0  # 论文要求连接弧权重为0
        elif edge_attrs.get('type') == 'DISJUNCTIVE':  # 析取弧（同一机器工序）
            weight = edge_attrs.get('processing_time', 1.0)  # 论文要求权重为处理时间
        else:
            weight = 1.0  # 默认权重
        edges.append((u_idx, v_idx, weight))
        # 2. 双向边处理（仅析取弧）
        if edge_attrs.get('type') == 'DISJUNCTIVE':
            edges.append((v_idx, u_idx, weight))

    # 赋值权重（而非固定1.0）
    adj_matrix = torch.zeros((num_nodes, num_nodes), dtype=torch.float32, device=device)
    if edges:
        u_indices, v_indices, weights = zip(*edges)
        adj_matrix[u_indices, v_indices] = torch.tensor(weights, device=device)

    return adj_matrix


def get_embeddings(
        job_list,
        machine_list,
        embed_layer,  # 传入预定义的嵌入层（而非内部创建）
        device="cuda:0"
):
    if not job_list:
        raise ValueError("工序列表不能为空")
    if not hasattr(job_list[0], 'idOperation'):
        raise TypeError("job_list元素必须是Job实例")
    if not isinstance(embed_layer, torch.nn.Linear):
        raise TypeError("embed_layer必须是torch.nn.Linear实例")

    job_list_copy = copy.deepcopy(job_list)
    machine_list_copy = copy.deepcopy(machine_list)
    disjunctive_graph = creatDisjunctiveGraph(job_list_copy, machine_list_copy)

    # 检查有效Job节点
    job_node_count = 0
    for node_name in disjunctive_graph.nodes:
        node_data = disjunctive_graph.nodes[node_name]
        if 'keyword' in node_data and hasattr(node_data['keyword'], 'idOperation'):
            job_node_count += 1
    if job_node_count == 0:
        raise ValueError(f"析取图中无有效Job节点！")

    # 提取特征并嵌入（使用外部传入的嵌入层）
    raw_features = get_features_of_node(disjunctive_graph, machine_list_copy, device=device)
    embedded_features = embed_layer(raw_features)  # 复用同一个嵌入层
    adj_matrix = get_adjacent_matrix(disjunctive_graph, device=device)

    return {
        "node_features": embedded_features.unsqueeze(0),  # 增加 batch 维度
        "adj_matrix": adj_matrix.unsqueeze(0),
        "disjunctive_graph": disjunctive_graph,
        "num_nodes": len(job_list_copy)}