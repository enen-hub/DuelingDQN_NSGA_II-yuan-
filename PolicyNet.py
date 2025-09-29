import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import dense_to_sparse
from config import PARAMS
from  caculateTimeCost  import CaculateTimeCost
from torch_geometric.nn import GCNConv,TransformerConv,global_mean_pool


class Policy(nn.Module):
    def __init__(self, device="cuda:0"):
        super(Policy, self).__init__()
        raw_feat_dim = PARAMS["model"]["raw_feat_dim"]
        embed_dim = PARAMS["model"]["embed_dim"]
        gcn_hidden = PARAMS["model"]["gcn_hidden"]
        num_heads = PARAMS["model"]["num_heads"]
        lstm_hidden = PARAMS["model"]["lstm_hidden"]
        num_actions = 7 
        self.device = device
        self.device = device
        self.num_actions = num_actions
        self.lstm_hidden_dim = lstm_hidden

        # 确保GCN隐藏维度可以被注意力头数整除
        assert gcn_hidden % num_heads == 0, "gcn_hidden must be divisible by num_heads"

        # --- 空间特征提取主干 (Spatial Feature Extractor) ---
        self.feat_embed = nn.Linear(raw_feat_dim, embed_dim)
        self.gcn1 = GCNConv(embed_dim, gcn_hidden)
        self.gcn2 = GCNConv(gcn_hidden, gcn_hidden)
        self.attn = TransformerConv(
            in_channels=gcn_hidden,
            out_channels=gcn_hidden // num_heads,
            heads=num_heads
        )

        # --- 时间序列处理器 (Temporal Processor) ---
        # 使用LSTMCell，因为它适合处理强化学习中逐时间步到来的数据。
        # 输入维度是GNN输出的图嵌入向量维度 (gcn_hidden)。
        # 输出维度是LSTM的隐藏状态维度 (lstm_hidden)。
        self.lstm_cell = nn.LSTMCell(input_size=gcn_hidden, hidden_size=lstm_hidden)

        # --- Dueling架构决策头 (Decision Head) ---
        # 决策头的输入现在是LSTM的输出隐藏状态 h_t，维度为 lstm_hidden。
        self.advantage_stream = nn.Sequential(
            nn.Linear(lstm_hidden, lstm_hidden),  # 输入维度变为lstm_hidden
            nn.ReLU(),
            nn.Linear(lstm_hidden, self.num_actions)
        )
        self.value_stream = nn.Sequential(
            nn.Linear(lstm_hidden, lstm_hidden),  # 输入维度变为lstm_hidden
            nn.ReLU(),
            nn.Linear(lstm_hidden, 1)
        )

        # 权重初始化
        self._init_weights()

    def _init_weights(self):
        """为网络中的所有可学习参数进行初始化"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, GCNConv):
                nn.init.kaiming_normal_(m.lin.weight, mode='fan_in', nonlinearity='relu')
            elif isinstance(m, TransformerConv):
                if hasattr(m, 'lin_k'): nn.init.xavier_uniform_(m.lin_k.weight)
                if hasattr(m, 'lin_v'): nn.init.xavier_uniform_(m.lin_v.weight)
                if hasattr(m, 'lin_q'): nn.init.xavier_uniform_(m.lin_q.weight)
            elif isinstance(m, nn.LSTMCell):
                # 对LSTM的权重进行初始化
                nn.init.xavier_uniform_(m.weight_ih)
                nn.init.xavier_uniform_(m.weight_hh)
                if m.bias:
                    nn.init.zeros_(m.bias_ih)
                    nn.init.zeros_(m.bias_hh)

    def forward(self, node_features, adj_matrix, hidden_state):
        """
        前向传播过程。
        Args:
            node_features (Tensor): 当前状态的节点特征。
            adj_matrix (Tensor): 当前状态的邻接矩阵。
            hidden_state (tuple): 上一个时间步的LSTM隐藏状态 (h_prev, c_prev)。
        Returns:
            tuple: (q_values, state_value, advantage_values, new_hidden_state)
        """
        h_prev, c_prev = hidden_state

        # --- 1. 空间特征提取 ---
        x = F.relu(self.feat_embed(node_features))
        edge_index, edge_weight = dense_to_sparse(adj_matrix)
        x = F.relu(self.gcn1(x, edge_index, edge_weight))
        x = F.dropout(x, p=0.2, training=self.training)
        x = F.relu(self.gcn2(x, edge_index, edge_weight))
        x = self.attn(x, edge_index)

        # 全局池化，得到当前时刻的图嵌入向量 (空间快照)
        # 维度: (1, gcn_hidden)
        graph_embedding = global_mean_pool(x, torch.zeros(x.size(0), dtype=torch.long, device=self.device))

        # --- 2. 时间信息融合 ---
        # 将当前空间快照和历史记忆传入LSTM
        # h_new 和 c_new 分别是新的隐藏状态和细胞状态
        # 维度: h_new, c_new 均为 (1, lstm_hidden)
        h_new, c_new = self.lstm_cell(graph_embedding, (h_prev, c_prev))

        # --- 3. 基于时空信息进行决策 ---
        # Dueling头接收融合了历史信息的隐藏状态 h_new
        state_value = self.value_stream(h_new)
        advantage_values = self.advantage_stream(h_new)

        # --- 4. Q值重组 ---
        q_values = state_value + (advantage_values - advantage_values.mean(dim=1, keepdim=True))

        # 调整输出形状
        q_values = q_values.squeeze(0)
        state_value = state_value.squeeze(0)
        advantage_values = advantage_values.squeeze(0)

        # 返回决策值和新的隐藏状态，以便在下一时间步使用
        return q_values, state_value, advantage_values, (h_new, c_new)

    def init_hidden_state(self, batch_size=1):
        """
        为一轮新的调度(episode)初始化LSTM的隐藏状态和细胞状态。
        """
        # 返回两个全零的张量
        h0 = torch.zeros(batch_size, self.lstm_hidden_dim).to(self.device)
        c0 = torch.zeros(batch_size, self.lstm_hidden_dim).to(self.device)
        return (h0, c0)