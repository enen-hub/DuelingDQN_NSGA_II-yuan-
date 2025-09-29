# file: nsga2.py
import numpy as np
import random
from collections import defaultdict, deque
from copy import deepcopy
from embeddingModel import get_features_of_node,get_adjacent_matrix
from sortedcontainers import SortedDict
from caculateTimeCost import CaculateTimeCost
from PolicyNet import Policy
from config import PARAMS
import torch
import csv
from torch import nn
from torch.distributions import Categorical
from scheduling_metrics import batch_calculate_cmax, batch_calculate_ltotal, batch_calculate_ttotal, calculate_cmax_single,calculate_ltotal_single, calculate_ttotal_single
from CreatDisjunctiveGraph import creatDisjunctiveGraph,sameJob_op
from herisDispRules import *
dispatchingRules = ['algorithmSPT', 'algorithmLPT', 'algorithmFOPNR', 'algorithmMORPNR', 'algorithmSR',
                        'algorithmLR', 'randomSolution']
GAMMA = 0.9



class Individual:
    """NSGA-II个体类：存储染色体和多目标信息"""

    def __init__(self, chromosome):
        self.chromosome = chromosome  # 工序分配方案
        self.objectives = []  # [Cmax, Ltotal, Ttotal]
        self.rank = 0  # Pareto等级
        self.crowding_distance = 0.0  # 拥挤度
        

class NSGAII:
    def __init__(self, device=None):
        # 保持与原GA一致的参数结构，适配多目标需求
        self.dim = 0  # 染色体长度（空闲机器数量）
        self.N = 20  # 种群大小（与原GA一致）
        self.pc = 0.8  # 交叉概率
        self.pm = 0.1  # 变异概率
        self.maxFEs = 20  # 最大迭代次数
        self.idel_machine = []  # 空闲机器列表
        self.candidate_queue = {}  # 候选工序列表

        # 设备配置（与原GA保持一致）
        if device is None:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        print(f"[NSGA-II] 数值计算设备: {self.device}")


    def calculate_objectives(self, population, current_idel_machine, current_candidate_queue, current_step_t):
        """
        批量计算种群中所有个体的三个目标值 [Cmax, Ltotal, Ttotal]。
        Args:
            population: 待评估的个体列表。
            current_idel_machine: 当前可用的空闲机器列表。
            current_candidate_queue: 当前的候选工序队列。
            current_step_t: 当前的调度时间步。
        """
        all_final_schedules_flat = []
        all_jobs_data_list = [] # 用于收集每个个体的jobs_data字典
        op_individual_idx_map = [] # 记录展平后每个工序属于哪个个体

        # 1. 解码染色体，模拟工序分配，并收集所有个体的调度结果
        for ind_idx, individual in enumerate(population):
            # 每个个体都需要一个独立的模拟环境，防止相互影响
            # 因此，这里需要对 machines 和 candidate_queue 进行 deepcopy
            idel_machine_for_sim = deepcopy(current_idel_machine)
            candidate_queue_for_sim = deepcopy(current_candidate_queue)
            
            current_individual_schedule = []
            current_individual_jobs_data = {}

            for j in range(self.dim): # self.dim 是空闲机器数量
                if individual.chromosome[j] >= 0:
                    machine_to_assign = idel_machine_for_sim[j]
                    op_index_in_candidates = int(individual.chromosome[j])
                    
                    # 确保候选队列存在且索引有效
                    if machine_to_assign.name in candidate_queue_for_sim and \
                       op_index_in_candidates < len(candidate_queue_for_sim[machine_to_assign.name]):
                        
                        op_to_process = candidate_queue_for_sim[machine_to_assign.name][op_index_in_candidates]
                        
                        # 再次深拷贝工序，确保模拟不影响其他工序对象
                        simulated_op = deepcopy(op_to_process) 
                        simulated_op.startTime = current_step_t # 使用传入的当前时间步
                        simulated_op.completed = True
                        simulated_op.assignedMachine = machine_to_assign.name
                        simulated_op.duration = simulated_op.machine[machine_to_assign.name]
                        simulated_op.endTime = simulated_op.startTime + simulated_op.duration
                        
                        current_individual_schedule.append(simulated_op)
                        current_individual_jobs_data[simulated_op.idItinerary] = {"due_date": simulated_op.due_date}
                    # else: 染色体上的索引无效或无可用机器，跳过此工序

            all_final_schedules_flat.extend(current_individual_schedule)
            all_jobs_data_list.append(current_individual_jobs_data)
            op_individual_idx_map.extend([ind_idx] * len(current_individual_schedule))

        op_individual_idx_map_tensor = torch.tensor(op_individual_idx_map, dtype=torch.long, device=self.device)

        # 2. 批量计算目标值
        batch_cmax_results = batch_calculate_cmax(all_final_schedules_flat, op_individual_idx_map_tensor, device=self.device)
        batch_ltotal_results = batch_calculate_ltotal(all_final_schedules_flat, op_individual_idx_map_tensor, device=self.device)
        batch_ttotal_results = batch_calculate_ttotal(all_final_schedules_flat, all_jobs_data_list, op_individual_idx_map_tensor, device=self.device)
        
        # 3. 将结果分散回 Individual 对象
        for ind_idx, individual in enumerate(population):
            # 确保结果张量有足够的维度
            if ind_idx < batch_cmax_results.numel(): # 检查是否有对应的计算结果
                individual.objectives = [
                    batch_cmax_results[ind_idx].item(),
                    batch_ltotal_results[ind_idx].item(),
                    batch_ttotal_results[ind_idx].item()
                ]
            else:
                # 如果某个个体没有模拟出任何工序，其目标值为0
                individual.objectives = [0.0, 0.0, 0.0]

        return population # 返回更新后的种群

    def non_dominated_sorting(self, population):
        """非支配排序：为每个个体分配Pareto等级 (Numpy 向量化版本)"""
        num_individuals = len(population)
        if num_individuals == 0:
            return {}

        # 1. 将所有个体的目标值转换为一个Numpy数组
        objectives_matrix = np.array([ind.objectives for ind in population])

        # 初始化支配计数和被支配列表
        # n_p[i] 存储个体 i 被多少个其他个体支配 (domination_count_for_p)
        n_p = np.zeros(num_individuals, dtype=int)
        
        # S_p[i] 存储个体 i 支配的个体的索引列表 (dominated_by_p_indices)
        S_p = [[] for _ in range(num_individuals)]

        # 2. 向量化计算支配关系
        # (num_individuals, 1, num_objectives) vs (1, num_individuals, num_objectives)
        obj_p = objectives_matrix[:, None, :] # objectives of p
        obj_q = objectives_matrix[None, :, :] # objectives of q

        # p_le_q_all: p 的所有目标均不劣于 q (p_i <= q_i for all i)
        p_le_q_all = (obj_p <= obj_q).all(axis=2)
        
        # p_lt_q_any: p 的至少一个目标优于 q (p_i < q_i for at least one i)
        p_lt_q_any = (obj_p < obj_q).any(axis=2)

        # dominates_matrix[i, j] = True if individual i dominates individual j
        dominates_matrix = p_le_q_all & p_lt_q_any

        # 3. 填充 n_p 和 S_p
        for p_idx in range(num_individuals):
            for q_idx in range(num_individuals):
                if p_idx == q_idx: # Skip self-comparison
                    continue
                
                if dominates_matrix[p_idx, q_idx]:
                    S_p[p_idx].append(q_idx) # p_idx 支配 q_idx
                elif dominates_matrix[q_idx, p_idx]: # q_idx 支配 p_idx
                    n_p[p_idx] += 1 # p_idx 被 q_idx 支配

        # 4. 分配Pareto等级 (使用List for fronts for easier manipulation, then map back to dict)
        ranks_map = {ind: 0 for ind in population}
        fronts = [[] for _ in range(num_individuals)] # fronts[k] will store individuals of rank k

        # Find the first front (individuals with n_p = 0)
        F1_indices = np.where(n_p == 0)[0].tolist()
        for idx in F1_indices:
            fronts[0].append(population[idx])
            ranks_map[population[idx]] = 0 # Assign rank 0

        current_front_idx = 0
        while fronts[current_front_idx]:
            Q_next_front = [] # Individuals for the next front
            for p in fronts[current_front_idx]:
                p_idx = population.index(p) # Get index of p
                for q_idx in S_p[p_idx]: # For all individuals q that p dominates
                    n_p[q_idx] -= 1 # Decrement the domination count for q
                    if n_p[q_idx] == 0: # If q is now non-dominated by remaining individuals
                        Q_next_front.append(population[q_idx])
                        ranks_map[population[q_idx]] = current_front_idx + 1 # Assign next rank

            current_front_idx += 1
            if Q_next_front:
                fronts[current_front_idx].extend(Q_next_front)
            else:
                break # No more individuals for the next front
        
        # Ensure all individuals have a rank assigned
        # Any remaining individuals (should not happen if all are connected in some way)
        # will have default rank 0 or previous rank if not reached.
        # This part assumes all individuals will eventually be assigned a front.

        return ranks_map

    def crowding_distance(self, front):
        
        num_individuals = len(front)
        num_objectives = 3 # 固定为3个目标

        # 初始化距离字典
        distance = {ind: 0.0 for ind in front}

        if num_individuals <= 2:
            for ind in front:
                distance[ind] = float('inf')
            return distance
        
        indices_to_individuals = {i: ind for i, ind in enumerate(front)}
        individual_to_indices = {ind: i for i, ind in enumerate(front)} # 反向映射

        objective_values = np.array([ind.objectives for ind in front])
        
    
        crowding_distances = np.zeros(num_individuals, dtype=float)

   
        for i in range(num_objectives):
          
            current_obj_values = objective_values[:, i]

            # 按照当前目标维度对个体进行排序 (返回排序后的索引)
            sorted_indices = np.argsort(current_obj_values)
            
            # 将个体按照排序后的顺序重新排列
            sorted_obj_values = current_obj_values[sorted_indices]

            min_val = sorted_obj_values[0]
            max_val = sorted_obj_values[-1]

            # 处理目标值无差异的情况
            if max_val - min_val == 0:
                # 如果所有值都相同，则该维度对拥挤度贡献为0，或者所有个体无穷大（如果只有一个前沿）
                # 这里我们将其保持为0，边界个体设为inf
                # 后面会将边界个体设置为无穷大
                pass 
            else:
                # 中间个体拥挤度计算
                # 使用切片进行向量化操作
                # (sorted_obj_values[2:] - sorted_obj_values[:-2]) 是 (x_{j+1} - x_{j-1})
                # crowding_distances[sorted_indices[1:-1]] 是中间个体的距离，通过索引赋值
                crowding_distances[sorted_indices[1:-1]] += \
                    (sorted_obj_values[2:] - sorted_obj_values[:-2]) / (max_val - min_val)
        
        # 3. 边界个体拥挤度设为无穷大
        # 排序后的第一个和最后一个个体（在每个目标维度上）
        # 无论哪个维度是边界，其对应的个体都应获得无穷大拥挤度
        for i in range(num_objectives):
            sorted_indices = np.argsort(objective_values[:, i])
            # 第一个和最后一个个体的原始索引
            crowding_distances[sorted_indices[0]] = float('inf')
            crowding_distances[sorted_indices[-1]] = float('inf')
            
        # 4. 将Numpy数组的距离映射回Individual对象
        for idx, ind in indices_to_individuals.items():
            distance[ind] = crowding_distances[idx]

        return distance

    def initialize_population(self):
        """初始化种群：与原GA逻辑一致，为每个空闲机器分配候选工序"""
        population = []
        for _ in range(self.N):
            chromosome = np.zeros(self.dim, dtype=int)
            for j in range(self.dim):
                machine = self.idel_machine[j]
                candidates = self.candidate_queue[machine.name]
                if candidates:
                    # 随机选择未完成的工序（与原GA逻辑一致）
                    available_indices = [idx for idx, op in enumerate(candidates) if not op.completed]
                    if available_indices:
                        chromosome[j] = random.choice(available_indices)
                    else:
                        chromosome[j] = -1  # 无可用工序
                else:
                    chromosome[j] = -1
            population.append(Individual(chromosome))
        return population

    def select(self, population):
        """选择操作：基于Pareto等级和拥挤度"""
        # 非支配排序
        ranks = self.non_dominated_sorting(population)
        for ind in population:
            ind.rank = ranks[ind]

        # 计算拥挤度
        fronts = defaultdict(list)
        for ind in population:
            fronts[ind.rank].append(ind)
        for front in fronts.values():
            crowd_dist = self.crowding_distance(front)
            for ind in front:
                ind.crowding_distance = crowd_dist[ind]

        # 按Pareto等级和拥挤度排序，选择前N个个体
        population_sorted = sorted(population, key=lambda x: (x.rank, -x.crowding_distance))
        return population_sorted[:self.N]

    def crossover(self, parent1, parent2):
        """交叉操作：单点交叉（与原GA逻辑一致）"""
        if random.random() > self.pc:
            return parent1, parent2
        
        # 修复边界条件：当染色体长度为1时，无法进行交叉
        if self.dim <= 1:
            return parent1, parent2
        
        point = random.randint(1, self.dim - 1)
        child1_chrom = np.concatenate([parent1.chromosome[:point], parent2.chromosome[point:]])
        child2_chrom = np.concatenate([parent2.chromosome[:point], parent1.chromosome[point:]])
        return Individual(child1_chrom), Individual(child2_chrom)

    def mutate(self, individual):
        """变异操作：随机替换基因（与原GA逻辑一致）"""
        if random.random() > self.pm:
            return individual
        
        # 添加边界条件检查：当没有空闲机器时，无法进行变异
        if self.dim <= 0:
            return individual
        
        mutated_chrom = individual.chromosome.copy()
        idx = random.randint(0, self.dim - 1)  # 随机选择变异位置
        machine = self.idel_machine[idx]
        candidates = self.candidate_queue[machine.name]
        if candidates:
            # 选择不同的未完成工序
            available_indices = [i for i, op in enumerate(candidates) if not op.completed and i != mutated_chrom[idx]]
            if available_indices:
                mutated_chrom[idx] = random.choice(available_indices)
        return Individual(mutated_chrom)

    def nsga2_trainer(self, b_s_, b_r):
        """核心训练函数：与原GA_trainer流程一致，输出多目标优化结果"""
        # Step 1: 解析状态
        jobsList = b_s_['jobs']
        machinesList = b_s_['machines']
        pro_time = b_s_['time']
        step_t = list(pro_time.keys())[0] # 当前时间步
        sameJobList = sameJob_op(jobsList)

        # Step 2: 筛选空闲机器和候选工序 (这些是当前 DRL 状态的真实信息)
        self.idel_machine = []
        self.candidate_queue = {}
        for machine in machinesList:
            if machine.currentTime <= step_t:
                self.idel_machine.append(machine)
        # 筛选候选工序（满足前序约束）
        no_processed_machine = []
        for machine in self.idel_machine:
            self.candidate_queue[machine.name] = []
            for job in jobsList:
                if machine.name in job.machine and not job.completed:
                    taskID = job.idOperation
                    process = False
                    if taskID > 1:
                        sameJobs = sameJobList[job.itinerary]
                        preOpera = sameJobs[taskID - 2]
                        if preOpera.completed:
                            process = True
                    if taskID == 1:
                        process = True
                    if process:
                        self.candidate_queue[machine.name].append(job)
            if not self.candidate_queue[machine.name]:
                no_processed_machine.append(machine)
        for mac in no_processed_machine:
            self.idel_machine.remove(mac)
        self.dim = len(self.idel_machine) # 染色体长度 = 可用空闲机器数量
        
        # 处理没有空闲机器的情况
        if self.dim == 0:
            default_individual = Individual(np.array([]))
            default_individual.objectives = [0.0, 0.0, 0.0]
            # 返回一个包含单个默认个体和一个空的最佳染色体
            return [default_individual], np.array([])
        
        # 处理单机器情况（现在也可以通过批量评估处理，但为了效率可保留简化逻辑）
        if self.dim == 1:
            machine = self.idel_machine[0]
            candidates = self.candidate_queue[machine.name]
            # 选择综合目标最优的工序
            best_op = min(candidates, key=lambda op:
            (op.machine[machine.name],
             op.machine[machine.name],
             max(0, (step_t + op.machine[machine.name]) - op.due_date))
                          )
            bestP_chromosome = np.array([candidates.index(best_op)])
            
            # 为这个单机器情况创建一个临时种群，并调用批量评估
            temp_population = [Individual(bestP_chromosome)]
            evaluated_temp_population = self.calculate_objectives(
                temp_population, self.idel_machine, self.candidate_queue, step_t
            )
            
            best_individual = evaluated_temp_population[0]
            
            return [best_individual], bestP_chromosome

        # 多机器情况：完整NSGA-II流程
        population = self.initialize_population()
        
        # 评估初始种群 (现在使用新的批量调用方式)
        population = self.calculate_objectives(
            population, self.idel_machine, self.candidate_queue, step_t
        )

        # ... (best_objectives 和 best_chrom 初始化不变) ...

        # 迭代优化
        for t_gen in range(self.maxFEs): # 避免与传入的 t 参数混淆
            # 选择
            parents = self.select(population)
            # 交叉
            offspring = []
            for i in range(0, self.N, 2):
                if i + 1 >= self.N:
                    offspring.append(parents[i])
                    break
                child1, child2 = self.crossover(parents[i], parents[i + 1])
                offspring.extend([child1, child2])
            
            # 变异 (offspring 列表中的个体可能会变异)
            mutated_offspring = []
            for ind in offspring:
                mutated_offspring.append(self.mutate(ind))
            
            # 批量评估子代 (包括可能变异的)
            mutated_offspring = self.calculate_objectives(
                mutated_offspring, self.idel_machine, self.candidate_queue, step_t
            )

            # 合并父代和子代 (现在是 mutates_offspring)
            population = parents + mutated_offspring
                
            # 为下一次选择做准备 (select 内部会完成非支配排序和拥挤度计算)
            population = self.select(population)

        # 找到Pareto前沿的最优染色体用于更新环境（如果需要）
        final_front = [ind for ind in population if ind.rank == 0]
        if not final_front:
            final_front = population # 如果没有找到 rank 0 的，就用整个种群
        
        # 选择一个最佳个体作为 nsga2_trainer 的输出
        # 这里可以选择 sum(objectives) 最小的，或者其他策略
        best_ind = min(final_front, key=lambda x: sum(x.objectives))
        best_chrom = best_ind.chromosome

        return [best_ind], best_chrom # nsga2_trainer 通常返回最佳个体及其染色体

    def _get_reward(self, objectives):
        """将多目标转换为奖励（值越大越好）"""
        cmax, ltotal, ttotal = objectives
        # 归一化目标（避免量级差异）
        norm_cmax = cmax / (cmax + 1e-8)
        norm_ltotal = ltotal / (ltotal + 1e-8)
        norm_ttotal = ttotal / (ttotal + 1e-8)
        # 加权求和（可调整权重）
        combined = 0.4 * norm_cmax + 0.3 * norm_ltotal + 0.3 * norm_ttotal
        return 1.0 / (1.0 + combined)  # 奖励与综合目标成反比

    def forward(self, b_s_):
        """前向传播接口：与原GA.forward一致"""
        reward, best_chrom, = self.nsga2_trainer(b_s_, b_r=0)  # b_r为即时奖励，可调整
        # （此处省略更新调度状态的逻辑，与原GA一致）
        return reward, ...  # 返回与原GA相同的输出结构



class DuelingNSGA2Agent:
    def __init__(self, policy, nsga2_trainer, device, weights):
        self.device = device
        
        assert hasattr(policy, 'lstm_cell'), "Policy must be a SpatioTemporalPolicy with an lstm_cell"
        
        self.eval_net = policy.to(device)
        
        self.nsga2 = nsga2_trainer
        self.weights = weights

        self.optimizer = torch.optim.Adam(self.eval_net.parameters(), lr=PARAMS["training"]["learning_rate"])
        self.loss_func = nn.MSELoss()
        self.memory = deque(maxlen=PARAMS["training"]["memory_capacity"])
        self.target_cache = {}

        self.BATCH_SIZE = PARAMS["training"]["batch_size"]
        self.GAMMA = PARAMS["training"]["gamma"]
        self.EPSILON = PARAMS["agent"]["epsilon_start"] 
        self.E_greedy_decrement = PARAMS["agent"]["epsilon_decay"]
        self.epsilon_zero_div = 1e-9 
        self.learn_step_counter = 0
        

   
    def choose_action(self, node_features, adj_matrix, hidden_state):

        self.eval_net.eval() 
        with torch.no_grad():
            q_values, _, _, new_hidden_state = self.eval_net(node_features, adj_matrix, hidden_state)
        self.eval_net.train() 

        temperature = 0.1
        action_pro = torch.softmax(q_values / temperature, dim=0)
        
        if np.random.uniform() < self.EPSILON:
            m = torch.distributions.Categorical(action_pro)
            action = m.sample().item()
        else:
            action = torch.argmax(action_pro).item()
        
        self.EPSILON = max(0.01, self.EPSILON - self.E_greedy_decrement)
        
        
        return action, new_hidden_state

   
    def _calculate_dqn_targets_from_nsga(self, population):
        # 过滤掉空染色体的个体
        valid_population = [ind for ind in population if len(ind.chromosome) > 0]
        
        # 如果没有有效的个体，返回默认值
        if not valid_population:
            return 0.0, {}
        
        population_metrics = np.array([ind.objectives for ind in valid_population])
        pareto_front_metrics = np.array([ind.objectives for ind in valid_population if ind.rank == 0])
        if len(pareto_front_metrics) == 0:
            pareto_front_metrics = population_metrics

        cmax_star, ltotal_star, ttotal_star = np.min(pareto_front_metrics, axis=0)
        cmax_avg, ltotal_avg, ttotal_avg = np.mean(population_metrics, axis=0)
        
        v_target = (self.weights['cmax'] * (cmax_star / (cmax_avg + self.epsilon_zero_div)) +
                    self.weights['ltotal'] * (ltotal_star / (ltotal_avg + self.epsilon_zero_div)) +
                    self.weights['ttotal'] * (ttotal_star / (ttotal_avg + self.epsilon_zero_div)))

        action_groups = defaultdict(list)
        for i, ind in enumerate(valid_population):
            action = ind.chromosome[0]
            action_groups[action].append(population_metrics[i])
        
        overall_avg_metrics = np.mean(population_metrics, axis=0)
        a_target = {}
        for action, metrics_list in action_groups.items():
            avg_action_metrics = np.mean(np.array(metrics_list), axis=0)
            imp_c = (overall_avg_metrics[0] - avg_action_metrics[0]) / (overall_avg_metrics[0] + self.epsilon_zero_div)
            imp_l = (overall_avg_metrics[1] - avg_action_metrics[1]) / (overall_avg_metrics[1] + self.epsilon_zero_div)
            imp_t = (overall_avg_metrics[2] - avg_action_metrics[2]) / (overall_avg_metrics[2] + self.epsilon_zero_div)
            a_target[action] = (self.weights['cmax'] * imp_c + self.weights['ltotal'] * imp_l + self.weights['ttotal'] * imp_t)

        return v_target, a_target

    
    def learn(self):

        # print('learning stage')
        if len(self.memory) < self.BATCH_SIZE:
            return 0.0
        
        batch = random.sample(self.memory, self.BATCH_SIZE)
        batch_current_states_dicts = [t['current_state'] for t in batch]
        batch_actions = [t['action'] for t in batch]
        batch_rewards = [t['reward'] for t in batch]
        batch_next_states_dicts = [t['nextState'] for t in batch]
        batch_dones = [t['done'] for t in batch]
        # <--- 关键优化 1: 直接从memory中获取GPU上的hidden_states --->
        batch_hidden_states_h = torch.cat([t['hidden_state'][0] for t in batch], dim=0)
        batch_hidden_states_c = torch.cat([t['hidden_state'][1] for t in batch], dim=0)

        q_preds = []
        for i in range(self.BATCH_SIZE):
            s_dict = batch_current_states_dicts[i]
            action = batch_actions[i]
            
            h = batch_hidden_states_h[i].unsqueeze(0)
            c = batch_hidden_states_c[i].unsqueeze(0)

            graph_s = creatDisjunctiveGraph(s_dict['jobs'], s_dict['machines'])
            nodes_s = get_features_of_node(graph_s, s_dict['machines'], device=self.device)
            adj_s = get_adjacent_matrix(graph_s, device=self.device)
            
            
            q_pred_all, _, _, _ = self.eval_net(nodes_s, adj_s, (h, c))
            q_pred_taken_action = q_pred_all[action]
            q_preds.append(q_pred_taken_action)

        
        
        q_targets = []
        for i in range(self.BATCH_SIZE):
            reward = batch_rewards[i]
            done = batch_dones[i]
            s_prime_dict = batch_next_states_dicts[i]

            if done:
                q_target = reward
            else:
                s_key = hash(str(s_prime_dict))
                if s_key in self.target_cache:
                    v_target_s_prime = self.target_cache[s_key]['V_target']
                else:
                    final_population, _ = self.nsga2.nsga2_trainer(s_prime_dict, b_r=0)
                    v_target_s_prime, _ = self._calculate_dqn_targets_from_nsga(final_population)
                    self.target_cache[s_key] = {'V_target': v_target_s_prime}
                
                q_target = reward + self.GAMMA * v_target_s_prime
            
            q_targets.append(torch.tensor(q_target, dtype=torch.float32, device=self.device))

        # --- 步骤 3: 计算损失并优化 ---
        loss = self.loss_func(torch.stack(q_preds), torch.stack(q_targets).detach())
        
        self.optimizer.zero_grad()
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(self.eval_net.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        return loss.item()

def off_train_DuelingNSGA2(
        config: dict,       # 接收整个配置字典
        jobsList: list,
        machinesList: list,
        log_path: str       # 接收日志文件路径
):
    import time  # 添加时间模块导入
    
    # --- 1. 从config解包参数 ---
    training_params = config["training"]
    agent_params = config["agent"]
    weights = config["weights"]
    max_iter = training_params["max_iter"]

    device = torch.device(training_params["device"] if torch.cuda.is_available() else "cpu")
    

    from PolicyNet import Policy
    policy = Policy(device=device) 
    
    nsga2_trainer = NSGAII(device=device)
    agent = DuelingNSGA2Agent(
        policy=policy,
        nsga2_trainer=nsga2_trainer,
        device=device,
        weights=weights
    )
    
    # 从config设置Agent的超参数
    agent.BATCH_SIZE = training_params["batch_size"]
    agent.EPSILON = agent_params["epsilon_start"]
    agent.E_greedy_decrement = agent_params["epsilon_decay"]
    
    # --- 3. 设置日志记录与历史记录 ---
    history = {'makespan': [], 'ltotal': [], 'ttotal': []}
    
    # 记录训练总开始时间
    total_start_time = time.time()
    
    # <--- 关键修正 1: 将 with open(...) 语句包裹整个训练循环 --->
    # 这样可以确保文件在整个训练过程中都处于打开状态，可以随时写入
    with open(log_path, 'w', newline='') as log_file:
        csv_writer = csv.writer(log_file)
        header = ["epoch", "makespan", "ltotal", "ttotal", "avg_loss", "epsilon", "epoch_time"]
        csv_writer.writerow(header)

        
        print(f"\n===== 开始在设备 {device} 上进行训练（共{max_iter}轮）=====")
        print(f"{'轮次':<6} {'Makespan':<15} {'Ltotal':<12} {'Ttotal':<12} {'Avg Loss':<15} {'探索率':<12} {'轮次时间(s)':<12}")
        print("-" * 100)

        for epoch in range(max_iter):
            # 记录当前轮次开始时间
            epoch_start_time = time.time()
            
           
            jobs_copy = deepcopy(jobsList)
            machines_copy = deepcopy(machinesList)
            pro_time = SortedDict({0: 1})
            completed_ops_count = 0
            total_loss = 0
            steps = 0
            hidden_state = agent.eval_net.init_hidden_state()

            # --- 内层循环：完成一次完整的调度 ---
            while completed_ops_count < len(jobsList):
                state_dict_s = {
                    "jobs": deepcopy(jobs_copy),
                    "machines": deepcopy(machines_copy),
                    "time": deepcopy(pro_time)
                }
                disjunctive_graph_s = creatDisjunctiveGraph(jobs_copy, machines_copy)
                
               
                if not disjunctive_graph_s.nodes or len(disjunctive_graph_s.nodes) <= 2:
                    break

                node_features_s = get_features_of_node(disjunctive_graph_s, machines_copy, device=device)
                adj_matrix_s = get_adjacent_matrix(disjunctive_graph_s, device=device)
                
                action, new_hidden_state = agent.choose_action(node_features_s, adj_matrix_s, hidden_state)
                algorithm_name = dispatchingRules[action]
                

                job_export, jobs_copy, pro_time = eval(algorithm_name)(jobs_copy, machines_copy, pro_time)
                
                if not job_export: 
                    pass

                completed_ops_count += len(job_export)
                
                state_dict_s_prime = {
                    "jobs": deepcopy(jobs_copy),
                    "machines": deepcopy(machines_copy),
                    "time": deepcopy(pro_time)
                }
                done = completed_ops_count >= len(jobsList)
                reward = len(job_export) if len(job_export) > 0 else -0.1
                
                
                agent.memory.append({
                    'current_state': state_dict_s,
                    'action': action,
                    'reward': reward,
                    'nextState': state_dict_s_prime,
                    'done': done,
                    'hidden_state': hidden_state  
                })

                hidden_state = new_hidden_state 

                if len(agent.memory) > agent.BATCH_SIZE:
                    loss = agent.learn()
                    if loss is not None:
                        total_loss += loss
                        steps += 1
            
            
            final_makespan = CaculateTimeCost(machines_copy) 
            final_schedule = [op for m in machines_copy for op in m.assignedOpera]
            
            final_cmax_report = calculate_cmax_single(final_schedule, device=device) 
            
            
            final_ltotal_report = calculate_ltotal_single(final_schedule,device = device) 
            
            jobs_data = {op.idItinerary: {"due_date": op.due_date} for op in jobsList}
            
            final_ttotal_report = calculate_ttotal_single(final_schedule, jobs_data) 

            history['makespan'].append(final_cmax_report)
            history['ltotal'].append(final_ltotal_report)
            history['ttotal'].append(final_ttotal_report)
            
            avg_loss = total_loss / steps if steps > 0 else 0.0
            
            # 计算当前轮次耗时
            epoch_end_time = time.time()
            epoch_duration = epoch_end_time - epoch_start_time
            
            # 打印到控制台（包含轮次时间）
            print(f"{epoch:<6} {final_cmax_report:<15.2f} {final_ltotal_report:<15.2f} {final_ttotal_report:<15.2f} {avg_loss:<15.4f} {agent.EPSILON:<15.4f} {epoch_duration:<15.2f}")

            # 写入CSV日志文件（包含轮次时间）
            log_row = [epoch, final_cmax_report, final_ltotal_report, final_ttotal_report, avg_loss, agent.EPSILON, epoch_duration]
            csv_writer.writerow(log_row)
    
    # 计算总训练时间
    total_end_time = time.time()
    total_duration = total_end_time - total_start_time
    
    # --- 训练结束后打印总结 ---
    print("-" * 85)
    print("===== 训练完成 =====")
    print(f"总训练时间: {total_duration:.2f}秒 ({total_duration/60:.2f}分钟)")
    print(f"平均每轮时间: {total_duration/max_iter:.2f}秒")
    
    if history['makespan']:
        best_makespan = min(history['makespan'])
        best_epoch = history['makespan'].index(best_makespan)
        print(f"最优Makespan(Cmax): {best_makespan:.2f} (在第 {best_epoch} 轮)")
    if history['ltotal']:
        print(f"最优Ltotal: {min(history['ltotal']):.2f}")
    if history['ttotal']:
        print(f"最优Ttotal: {min(history['ttotal']):.2f}")
    
    # 函数最后返回训练好的策略和历史记录
    return policy, history



if __name__ == "__main__":
    # 导入配置和数据加载器
    from config import PARAMS
    from data_loader import readData
    
    
    print("=== 系统和GPU检测 ===")
    print(f"PyTorch 版本: {torch.__version__}")
    print(f"CUDA 是否可用: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA 版本: {torch.version.cuda}")
        print(f"当前GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        
        # GPU性能优化设置
        torch.backends.cudnn.benchmark = True  
        torch.backends.cudnn.deterministic = False  
        torch.cuda.empty_cache()  # 清空GPU缓存
        
        # 设置GPU内存分配策略
        torch.cuda.set_per_process_memory_fraction(0.9)  # 使用90%的GPU内存
        
        print("✅ GPU优化设置已启用")
        print(f"✅ 批次大小: {PARAMS['training']['batch_size']}")
        print(f"✅ NSGA-II种群大小: {PARAMS['nsga2']['population_size']}")
    else:
        print("⚠️  GPU不可用，将使用CPU")
        # 如果没有GPU，调整参数以适应CPU
        PARAMS['training']['batch_size'] = 16
        PARAMS['nsga2']['population_size'] = 10
        print(f"🔧 已调整为CPU优化参数")
    
    print("=" * 50)

    print("--- 开始训练，当前配置 ---")
    print(f"设备: {PARAMS['training']['device']}")
    print(f"批次大小: {PARAMS['training']['batch_size']}")
    print(f"学习率: {PARAMS['training']['learning_rate']}")
    print(f"NSGA-II种群大小: {PARAMS['nsga2']['population_size']}")
    print("-------------------------")

    # 读取数据
    _, jobs_list, machines_list = readData(PARAMS["data"]["train_instance_path"])

    # 创建日志文件路径
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = f"result/logs/training_log_{timestamp}.csv"
    
    # 确保日志目录存在
    import os
    os.makedirs("result/logs", exist_ok=True)
    
    trained_policy, _, _, _ = off_train_DuelingNSGA2(
        config=PARAMS,
        jobsList=jobs_list,
        machinesList=machines_list,
        log_path=log_path
    )

    torch.save(trained_policy.state_dict(), "trained_spatiotemporal_policy.pth")
    print("训练完成，模型已保存。")
