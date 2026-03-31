import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import random
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from rl_utils import GridWorld
from rl_utils.visualize import plot_value_and_policy


# 10×10 网格的障碍物坐标（与其他实验保持一致）
OBSTACLES_10X10 = {
    (0, 3), (1, 3), (1, 5), (1, 6), (1, 7),
    (2, 1), (2, 3), (2, 7),
    (3, 1), (3, 7),
    (4, 1), (4, 2), (4, 3), (4, 4),
    (5, 4), (5, 6), (5, 7), (5, 8),
    (6, 2), (6, 4), (6, 6),
    (7, 2), (7, 6), (7, 8),
    (8, 2), (8, 8),
    (9, 8),
}


def state_to_feature(env, state):
    """将网格状态映射为特征向量 φ(s)。

    特征维度：rows + cols + 8 维
        - row 的 one-hot 编码（rows 维）
        - col 的 one-hot 编码（cols 维）
        - 到目标的归一化曼哈顿距离（1 维）
        - 到最近障碍物的归一化距离（1 维）
        - 四个方向是否有障碍物（4 维，0/1 标志）
        - 到目标的方向向量（2 维，归一化）
    """
    r, c = state
    gr, gc = env.goal

    # 1. row 和 col 的 one-hot 编码
    row_onehot = np.zeros(env.rows, dtype=np.float32)
    row_onehot[r] = 1.0
    col_onehot = np.zeros(env.cols, dtype=np.float32)
    col_onehot[c] = 1.0

    # 2. 到目标的归一化曼哈顿距离
    max_manhattan = (env.rows - 1) + (env.cols - 1)
    if max_manhattan > 0:
        dist_to_goal = (abs(r - gr) + abs(c - gc)) / max_manhattan
    else:
        dist_to_goal = 0.0

    # 3. 到最近障碍物的归一化距离
    if env.obstacles:
        min_obs_dist = min(abs(r - or_) + abs(c - oc) for or_, oc in env.obstacles)
        dist_to_obstacle = min_obs_dist / max_manhattan if max_manhattan > 0 else 0.0
    else:
        dist_to_obstacle = 1.0  # 没有障碍物时设为最大值

    # 4. 四个方向是否有障碍物（上、下、左、右）
    obstacle_flags = np.zeros(4, dtype=np.float32)
    for i, (dr, dc) in enumerate(env.actions):
        nr, nc = r + dr, c + dc
        if env.is_valid(nr, nc) and (nr, nc) in env.obstacles:
            obstacle_flags[i] = 1.0

    # 5. 到目标的方向向量（归一化）
    dir_to_goal = np.array([gr - r, gc - c], dtype=np.float32)
    norm = np.linalg.norm(dir_to_goal)
    if norm > 0:
        dir_to_goal = dir_to_goal / norm

    # 拼接所有特征
    features = np.concatenate([
        row_onehot,
        col_onehot,
        [dist_to_goal],
        [dist_to_obstacle],
        obstacle_flags,
        dir_to_goal
    ])

    return features


class PolicyNetwork(nn.Module):
    """策略网络 π(a|s,θ)，输出动作概率分布。

    输入：状态特征 φ(s)，维度为 feature_dim
    输出：动作概率分布，维度为 n_actions（经过 softmax）
    """

    def __init__(self, feature_dim, n_actions, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, x):
        """前向计算动作 logits。

        参数：
            x: 张量，形状为 (batch_size, feature_dim)

        返回：
            logits: 张量，形状为 (batch_size, n_actions)
        """
        return self.net(x)

    def get_action_probs(self, x):
        """计算动作概率分布 π(a|s,θ)。

        参数：
            x: 张量，形状为 (batch_size, feature_dim)

        返回：
            probs: 张量，形状为 (batch_size, n_actions)，经过 softmax
        """
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)


def sample_action(env, policy_net, state, device):
    """根据策略网络采样动作。

    参数：
        env: GridWorld 实例
        policy_net: PolicyNetwork 实例
        state: 当前状态 (row, col)
        device: torch.device

    返回：
        action: int，采样的动作索引
        log_prob: float，log π(a|s,θ)
    """
    feat = state_to_feature(env, state)
    feat_tensor = torch.from_numpy(feat).float().unsqueeze(0).to(device)  # (1, feature_dim)

    with torch.no_grad():
        probs = policy_net.get_action_probs(feat_tensor)  # (1, n_actions)

    probs_np = probs.cpu().numpy().flatten()
    action = np.random.choice(env.n_actions, p=probs_np)
    log_prob = np.log(probs_np[action] + 1e-10)  # 避免 log(0)

    return action, log_prob


def choose_greedy_action(env, policy_net, state, device):
    """根据策略网络贪心选择动作（用于评估）。

    参数：
        env: GridWorld 实例
        policy_net: PolicyNetwork 实例
        state: 当前状态 (row, col)
        device: torch.device

    返回：
        action: int，概率最大的动作索引
    """
    feat = state_to_feature(env, state)
    feat_tensor = torch.from_numpy(feat).float().unsqueeze(0).to(device)  # (1, feature_dim)

    with torch.no_grad():
        probs = policy_net.get_action_probs(feat_tensor)  # (1, n_actions)

    return int(torch.argmax(probs, dim=-1).item())


def extract_policy_from_network(env, policy_net, device):
    """从策略网络中提取确定性策略（贪心策略）。

    参数：
        env: GridWorld 实例
        policy_net: PolicyNetwork 实例
        device: torch.device

    返回：
        policy: dict，{state: action_idx}
    """
    policy = {}

    for state in env.all_states():
        if state == env.goal:
            policy[state] = -1
            continue

        action = choose_greedy_action(env, policy_net, state, device)
        policy[state] = action

    return policy


def compute_returns(rewards, gamma):
    """计算蒙特卡洛回报 G_t = Σ_{k=t+1}^T γ^(k-t-1) * r_k。

    参数：
        rewards: list[float]，episode 中的奖励序列 [r_1, r_2, ..., r_T]
        gamma: float，折扣因子

    返回：
        returns: list[float]，每个时间步的回报 [G_0, G_1, ..., G_{T-1}]
    """
    T = len(rewards)
    returns = []
    G = 0.0

    # 从后往前计算：G_t = r_{t+1} + γ * G_{t+1}
    for t in reversed(range(T)):
        G = rewards[t] + gamma * G
        returns.insert(0, G)

    return returns


def moving_average(values, window_size=200):
    """计算序列的滑动平均，用于平滑训练回报曲线。"""
    if not values:
        return []

    window_size = max(1, min(window_size, len(values)))
    avg_values = []
    running_sum = 0.0

    for i, value in enumerate(values):
        running_sum += value
        if i >= window_size:
            running_sum -= values[i - window_size]
            avg_values.append(running_sum / window_size)
        else:
            avg_values.append(running_sum / (i + 1))

    return avg_values


def reinforce(env,
              n_episodes=5000,
              gamma=None,
              learning_rate=1e-3,
              max_steps=3000):
    """REINFORCE 算法（蒙特卡洛策略梯度）。

    对应伪代码：
        1. 初始化策略网络参数 θ
        2. 对于每个 episode：
            a. 从起点 s_0 开始，按策略 π(·|s,θ) 采样生成完整 episode
            b. 对于 episode 中每个时间步 t：
                - 计算回报 G_t = Σ_{k=t+1}^T γ^(k-t-1) * r_k
                - 更新参数 θ ← θ + α * ∇_θ log π(a_t|s_t,θ) * G_t

    参数：
        env: GridWorld 实例
        n_episodes: 训练回合数
        gamma: 折扣因子，None 时使用 env.gamma
        learning_rate: 优化器学习率
        max_steps: 单个 episode 的最大步数

    返回：
        policy_net: 训练好的策略网络
        final_policy: 从策略网络提取的确定性策略
        episode_return_history: 每回合累计回报
        policy_change_history: 每 100 回合统计一次策略变化格子数
    """
    if gamma is None:
        gamma = env.gamma

    # 优先使用 MPS（Apple Silicon GPU），其次 CUDA，最后回退 CPU
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    feature_dim = len(state_to_feature(env, env.start))
    n_actions = env.n_actions

    # 策略网络
    policy_net = PolicyNetwork(feature_dim, n_actions).to(device)
    optimizer = optim.Adam(policy_net.parameters(), lr=learning_rate)

    states = env.all_states()
    non_goal_states = [s for s in states if s != env.goal]

    # 统计信息
    episode_return_history = []
    policy_change_history = []

    # 初始策略（仅用于统计"策略变化格子数"）
    policy = {s: random.randrange(env.n_actions) for s in non_goal_states}
    policy[env.goal] = -1

    pbar = tqdm(range(n_episodes), desc='REINFORCE 训练', unit='episode', dynamic_ncols=True)

    for ep in pbar:
        # 生成一个完整 episode
        episode_states = []
        episode_actions = []
        episode_rewards = []
        episode_log_probs = []

        state = env.start
        episode_return = 0.0

        for _ in range(max_steps):
            # 按策略采样动作
            action, log_prob = sample_action(env, policy_net, state, device)

            # 与环境交互
            next_state, reward = env.sample_step(state, action)

            episode_states.append(state)
            episode_actions.append(action)
            episode_rewards.append(reward)
            episode_log_probs.append(log_prob)

            episode_return += reward

            state = next_state

            if state == env.goal:
                break

        episode_return_history.append(episode_return)

        # 计算每个时间步的回报 G_t
        returns = compute_returns(episode_rewards, gamma)

        # 策略梯度更新
        policy_loss = 0.0

        for t in range(len(episode_states)):
            s_t = episode_states[t]
            a_t = episode_actions[t]
            G_t = returns[t]

            # 计算 log π(a_t|s_t,θ)
            feat = state_to_feature(env, s_t)
            feat_tensor = torch.from_numpy(feat).float().unsqueeze(0).to(device)  # (1, feature_dim)

            logits = policy_net(feat_tensor)  # (1, n_actions)
            log_probs = F.log_softmax(logits, dim=-1)  # (1, n_actions)
            log_prob_a = log_probs[0, a_t]  # 标量

            # 策略梯度：-log π(a_t|s_t,θ) * G_t（负号因为优化器做梯度下降）
            policy_loss += -log_prob_a * G_t

        # 反向传播并更新参数
        optimizer.zero_grad()
        policy_loss.backward()
        optimizer.step()

        # 每 100 个 episode 统计一次策略变化格子数
        if (ep + 1) % 100 == 0:
            new_policy = extract_policy_from_network(env, policy_net, device)
            changes = sum(1 for s in non_goal_states if new_policy[s] != policy[s])
            policy_change_history.append(changes)
            policy = new_policy

        # 更新进度条上的信息：最近 100 回合平均回报
        recent_window = episode_return_history[-100:]
        recent_avg_return = sum(recent_window) / len(recent_window)
        pbar.set_postfix({
            '最近100回合平均回报': f'{recent_avg_return:.2f}',
        })

    pbar.close()

    # 训练结束后，从策略网络中提取最终确定性策略
    final_policy = extract_policy_from_network(env, policy_net, device)
    print(f'REINFORCE 训练完成，共 {n_episodes} 个 episode')

    return policy_net, final_policy, episode_return_history, policy_change_history


def plot_reinforce_results(env, policy_net, final_policy,
                           episode_return_history, policy_change_history,
                           device, save_path=None):
    """绘制 REINFORCE 训练结果图。

    图像布局为 2×2：
        - 左上：最终确定性策略热力图
        - 右上：每回合累计回报与滑动平均
        - 左下：策略变化格子数（每 100 回合记录一次）
        - 右下：起点状态下各动作概率柱状图
    """
    # 计算值函数（用于可视化，非 REINFORCE 算法本身的一部分）
    # 这里简单地用策略网络评估每个状态的期望回报（近似 V(s)）
    V = {}
    for state in env.all_states():
        if state == env.goal:
            V[state] = 0.0
        else:
            # 简化：用到终点的负曼哈顿距离作为近似值函数
            gr, gc = env.goal
            r, c = state
            V[state] = -abs(r - gr) - abs(c - gc)

    smoothed_returns = moving_average(episode_return_history, window_size=200)

    fig, axes = plt.subplots(2, 2, figsize=(18, 16))

    # 左上：策略热力图
    plot_value_and_policy(
        env,
        V,
        final_policy,
        title='REINFORCE —— 最终确定性策略热力图',
        ax=axes[0, 0]
    )

    # 右上：回报曲线
    x = list(range(1, len(episode_return_history) + 1))
    axes[0, 1].plot(x, episode_return_history, color='lightgray', linewidth=1.0, label='每回合回报')
    axes[0, 1].plot(x, smoothed_returns, color='darkorange', linewidth=2.0, label='滑动平均回报')
    axes[0, 1].set_xlabel('Episode', fontsize=12)
    axes[0, 1].set_ylabel('累计回报', fontsize=12)
    axes[0, 1].set_title('REINFORCE —— 训练回报曲线', fontsize=13)
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    # 左下：策略变化格子数
    if policy_change_history:
        x_policy = [i * 100 for i in range(1, len(policy_change_history) + 1)]
        axes[1, 0].plot(x_policy, policy_change_history, color='steelblue', linewidth=1.8)
    axes[1, 0].set_xlabel('Episode', fontsize=12)
    axes[1, 0].set_ylabel('策略变化格子数', fontsize=12)
    axes[1, 0].set_title('REINFORCE —— 策略变化曲线', fontsize=13)
    axes[1, 0].grid(True, alpha=0.3)

    # 右下：起点状态各动作概率
    feat = state_to_feature(env, env.start)
    feat_tensor = torch.from_numpy(feat).float().unsqueeze(0).to(device)
    with torch.no_grad():
        probs = policy_net.get_action_probs(feat_tensor)
    probs_np = probs.cpu().numpy().flatten()

    axes[1, 1].bar(env.action_names, probs_np,
                   color=['#5B8FF9', '#61DDAA', '#65789B', '#F6BD16'])
    axes[1, 1].set_xlabel('动作', fontsize=12)
    axes[1, 1].set_ylabel('π(a|start, θ)', fontsize=12)
    axes[1, 1].set_title('REINFORCE —— 起点状态动作概率分布', fontsize=13)
    axes[1, 1].grid(True, axis='y', alpha=0.3)

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'图像已保存至 {save_path}')

    plt.show()


if __name__ == '__main__':
    # 设置中文字体，避免图中中文乱码
    plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'PingFang SC', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 构建 10×10 网格环境
    env = GridWorld(
        rows=10, cols=10,
        start=(0, 0), goal=(9, 9),
        obstacles=OBSTACLES_10X10,
        gamma=0.9,
        reward_step=-1,        # 每步有成本，鼓励最短路径
        reward_goal=100,
        reward_obstacle=-10,   # 障碍物惩罚增大到 -10
        slip_prob=0.2,
    )

    # 超参数配置
    N_EPISODES = 5000
    LEARNING_RATE = 3e-4  # 降低学习率，避免震荡

    # 优先使用 MPS（Apple Silicon GPU），其次 CUDA，最后回退 CPU
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    policy_net, final_policy_reinforce, episode_returns_reinforce, policy_changes_reinforce = reinforce(
        env,
        n_episodes=N_EPISODES,
        gamma=0.9,
        learning_rate=LEARNING_RATE,
        max_steps=3000,
    )

    output_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'outputs', 'Policy-Gradient-Methods')


    os.makedirs(output_dir, exist_ok=True)


    result_path = os.path.join(output_dir, 'reinforce_result.png')
    plot_reinforce_results(
        env,
        policy_net,
        final_policy_reinforce,
        episode_returns_reinforce,
        policy_changes_reinforce,
        device=device,
        save_path=result_path,
    )
