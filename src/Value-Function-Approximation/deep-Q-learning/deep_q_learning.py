import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import random
from collections import deque

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim

from rl_utils import GridWorld
from rl_utils.visualize import plot_value_and_policy


# 6×6 较小网格的障碍物坐标（与线性函数逼近实验保持一致）
OBSTACLES_10X10 = {
    (1, 2), (2, 2), (3, 2),
}


def state_to_feature(env, state):
    """将网格状态映射为特征向量 φ(s)。

    这里沿用线性函数逼近时的 6 维特征：
        φ(s) = [row_norm, col_norm, row_norm^2, col_norm^2, dist_norm, 1]

    其中：
        - row_norm, col_norm ∈ [0,1] 分别是行、列的归一化坐标；
        - row_norm^2, col_norm^2 提供简单的二次项；
        - dist_norm 是到终点的曼哈顿距离归一化，用于编码“接近终点”的信息；
        - 1 为偏置项。

    虽然这里已经使用深度网络，但保留较丰富的特征，可以让网络更容易拟合复杂价值形状。
    """
    r, c = state
    row_norm = r / (env.rows - 1) if env.rows > 1 else 0.0
    col_norm = c / (env.cols - 1) if env.cols > 1 else 0.0

    row_sq = row_norm * row_norm
    col_sq = col_norm * col_norm

    gr, gc = env.goal
    max_manhattan = (env.rows - 1) + (env.cols - 1)
    if max_manhattan > 0:
        dist_norm = (abs(r - gr) + abs(c - gc)) / max_manhattan
    else:
        dist_norm = 0.0

    return np.array([row_norm, col_norm, row_sq, col_sq, dist_norm, 1.0], dtype=np.float32)


class ReplayBuffer:
    """DQN 经验重放缓冲区。

    使用固定容量的环形缓存，存储 (φ(s), a, r, φ(s'), done)。
    支持均匀随机采样 mini-batch。
    """

    def __init__(self, capacity, feature_dim):
        """
        参数：
            capacity: 最大容量（经验条目数量）
            feature_dim: 状态特征维度
        """
        self.capacity = capacity
        self.feature_dim = feature_dim

        self.states = np.zeros((capacity, feature_dim), dtype=np.float32)
        self.actions = np.zeros((capacity,), dtype=np.int64)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.next_states = np.zeros((capacity, feature_dim), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=np.float32)

        self.index = 0   # 下一个写入位置
        self.size = 0    # 当前已存经验数量

    def add(self, state_feat, action, reward, next_state_feat, done):
        """向缓冲区中加入一条经验 (φ(s), a, r, φ(s'), done)。"""
        idx = self.index

        self.states[idx] = state_feat
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.next_states[idx] = next_state_feat
        self.dones[idx] = float(done)

        self.index = (self.index + 1) % self.capacity
        self.size = min(self.size, self.capacity - 1) + 1

    def can_sample(self, batch_size):
        """判断当前是否可以抽取一个给定 batch_size 的 mini-batch。"""
        return self.size >= batch_size

    def sample(self, batch_size):
        """均匀随机采样一个 mini-batch。

        返回：
            states:      (batch_size, feature_dim)
            actions:     (batch_size,)
            rewards:     (batch_size,)
            next_states: (batch_size, feature_dim)
            dones:       (batch_size,)
        """
        idxs = np.random.choice(self.size, size=batch_size, replace=False)
        batch_states = self.states[idxs]
        batch_actions = self.actions[idxs]
        batch_rewards = self.rewards[idxs]
        batch_next_states = self.next_states[idxs]
        batch_dones = self.dones[idxs]
        return batch_states, batch_actions, batch_rewards, batch_next_states, batch_dones


class DQNNetwork(nn.Module):
    """用于近似 Q(s,a) 的深度网络。

    输入：状态特征 φ(s)，维度为 feature_dim。
    输出：一个长度为 n_actions 的向量，对应每个动作的 Q(s,a)。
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
        """前向计算 Q(s,a)。

        参数：
            x: 张量，形状为 (batch_size, feature_dim)

        返回：
            q_values: 张量，形状为 (batch_size, n_actions)
        """
        return self.net(x)


def q_values_dqn(env, q_network, state, device):
    """使用深度网络计算给定状态下所有动作的 Q 值列表。

    返回：
        list[float]，长度为 env.n_actions
    """
    feat = state_to_feature(env, state)
    feat_tensor = torch.from_numpy(feat).unsqueeze(0).to(device)  # (1, feature_dim)
    with torch.no_grad():
        q_tensor = q_network(feat_tensor)  # (1, n_actions)
    return q_tensor.cpu().numpy().flatten().tolist()


def choose_greedy_action_dqn(env, q_network, state, device):
    """在给定状态 s 下，根据深度 Q 网络贪心选择动作。

    当多个动作的 Q 值并列最大时，随机打破平局。
    """
    q_vals = q_values_dqn(env, q_network, state, device)
    best_value = max(q_vals)
    best_actions = [a for a, q in enumerate(q_vals) if np.isclose(q, best_value)]
    return random.choice(best_actions)


def choose_epsilon_greedy_action_dqn(env, q_network, state, epsilon, device):
    """基于深度 Q 网络的 ε-greedy 策略选择动作。

    以 epsilon 的概率随机探索，以 1-epsilon 的概率选择当前贪心动作。
    """
    if random.random() < epsilon:
        return random.randrange(env.n_actions)
    return choose_greedy_action_dqn(env, q_network, state, device)


def approx_q_to_v_and_policy_dqn(env, q_network, device):
    """从深度 Q 网络中提取状态值函数 V(s) 和确定性策略 π(s)。

    V(s) = max_a Q(s,a)，π(s) = argmax_a Q(s,a)。
    终点状态的值函数手动设为 0，对应策略标记为 -1。
    """
    V = {}
    policy = {}

    for state in env.all_states():
        if state == env.goal:
            V[state] = 0.0
            policy[state] = -1
            continue

        q_vals = q_values_dqn(env, q_network, state, device)
        best_action = int(np.argmax(q_vals))
        V[state] = q_vals[best_action]
        policy[state] = best_action

    return V, policy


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


def compute_epsilon(ep, n_episodes, epsilon_start, epsilon_end):
    """线性衰减 ε 的辅助函数。

    在训练前半到 80% 的 episode 之间，线性从 epsilon_start 衰减到 epsilon_end，
    之后保持 epsilon_end 不变。
    """
    frac = ep / max(1, n_episodes - 1)
    decay_portion = 0.8  # 前 80% 训练过程用于衰减
    if frac >= decay_portion:
        return epsilon_end
    # 在 [0, decay_portion] 范围线性插值
    inner_frac = frac / decay_portion
    return epsilon_start + inner_frac * (epsilon_end - epsilon_start)


def deep_q_learning(env,
                    n_episodes=5000,
                    gamma=None,
                    buffer_capacity=50000,
                    batch_size=64,
                    min_replay_size=1000,
                    learning_rate=1e-3,
                    target_update_freq=1000,
                    epsilon_start=1.0,
                    epsilon_end=0.05,
                    max_steps=3000):
    """基于经验重放和目标网络的 Deep Q-learning（DQN）。

    对应你的伪代码“Deep Q-learning with function approximation”：
        - 使用行为策略生成经验样本 (s,a,r,s')，存入经验重放缓冲区 B；
        - 每次迭代从 B 中均匀采样一个 mini-batch；
        - 对每个样本计算目标值：
              y^T = r + γ max_a Q_target(s', a; w^T)；
        - 更新主网络参数 w，使得 (y^T - Q_main(s,a; w))^2 在 mini-batch 上最小；
        - 每隔 C 次更新，将目标网络参数 w^T ← w。

    参数：
        env: GridWorld 实例
        n_episodes: 训练回合数
        gamma: 折扣因子，None 时使用 env.gamma
        buffer_capacity: 经验重放缓冲区容量
        batch_size: 每次从缓冲区采样的 batch 大小
        min_replay_size: 开始训练前，缓冲区至少需要的样本数量
        learning_rate: 优化器学习率
        target_update_freq: 目标网络参数更新频率（按“训练步数”计数）
        epsilon_start: ε-greedy 初始探索率
        epsilon_end: ε-greedy 最终最小探索率
        max_steps: 单个 episode 的最大步数

    返回：
        q_network: 训练好的主 Q 网络
        final_policy: 由最终 Q 网络提取出的确定性策略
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

    # 主网络和目标网络
    q_network = DQNNetwork(feature_dim, n_actions).to(device)
    target_network = DQNNetwork(feature_dim, n_actions).to(device)
    target_network.load_state_dict(q_network.state_dict())
    target_network.eval()  # 目标网络只用于计算目标，不参与梯度

    optimizer = optim.Adam(q_network.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()

    # 经验重放缓冲区
    replay_buffer = ReplayBuffer(buffer_capacity, feature_dim)

    states = env.all_states()
    non_goal_states = [s for s in states if s != env.goal]

    # 统计信息
    episode_return_history = []
    policy_change_history = []

    # 初始策略（仅用于统计“策略变化格子数”）
    policy = {s: random.randrange(env.n_actions) for s in non_goal_states}
    policy[env.goal] = -1

    train_steps = 0  # 训练步数计数器（用于目标网络更新）

    pbar = tqdm(range(n_episodes), desc='Deep Q-learning 训练', unit='episode', dynamic_ncols=True)

    for ep in pbar:
        # 当前回合的 epsilon
        epsilon = compute_epsilon(ep, n_episodes, epsilon_start, epsilon_end)

        state = env.start
        state_feat = state_to_feature(env, state)
        episode_return = 0.0

        for _ in range(max_steps):
            # ε-greedy 动作选择（主网络）
            action = choose_epsilon_greedy_action_dqn(env, q_network, state, epsilon, device)

            # 与环境交互
            next_state, reward = env.sample_step(state, action)
            next_state_feat = state_to_feature(env, next_state)
            done = (next_state == env.goal)

            episode_return += reward

            # 存入经验重放缓冲区
            replay_buffer.add(state_feat, action, reward, next_state_feat, done)

            state = next_state
            state_feat = next_state_feat

            # 当缓冲区足够大时，从中采样并更新主网络
            if replay_buffer.can_sample(batch_size):
                batch_states, batch_actions, batch_rewards, batch_next_states, batch_dones = replay_buffer.sample(batch_size)

                # 转为张量
                states_tensor = torch.from_numpy(batch_states).to(device)           # (B, feature_dim)
                actions_tensor = torch.from_numpy(batch_actions).to(device)         # (B,)
                rewards_tensor = torch.from_numpy(batch_rewards).to(device)         # (B,)
                next_states_tensor = torch.from_numpy(batch_next_states).to(device) # (B,)
                dones_tensor = torch.from_numpy(batch_dones).to(device)             # (B,)

                # 当前 Q_main(s,a; w)
                q_values = q_network(states_tensor)  # (B, n_actions)
                # 按动作索引取出对应 Q(s,a)
                q_sa = q_values.gather(1, actions_tensor.unsqueeze(1)).squeeze(1)  # (B,)

                # 计算目标值 y^T = r + γ max_a Q_target(s',a; w^T)
                with torch.no_grad():
                    q_next_target = target_network(next_states_tensor)             # (B, n_actions)
                    max_q_next, _ = q_next_target.max(dim=1)                      # (B,)
                    targets = rewards_tensor + gamma * max_q_next * (1.0 - dones_tensor)

                loss = loss_fn(q_sa, targets)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                train_steps += 1

                # 每隔 target_update_freq 次训练步，将目标网络参数更新为主网络参数
                if train_steps % target_update_freq == 0:
                    target_network.load_state_dict(q_network.state_dict())

            if done:
                break

        episode_return_history.append(episode_return)

        # 每 100 个 episode 统计一次策略变化格子数
        if (ep + 1) % 100 == 0:
            new_policy = {}
            changes = 0
            for s in non_goal_states:
                greedy_a = choose_greedy_action_dqn(env, q_network, s, device)
                new_policy[s] = greedy_a
                if greedy_a != policy[s]:
                    changes += 1
            new_policy[env.goal] = -1
            policy_change_history.append(changes)
            policy = new_policy

        # 更新进度条上的信息：最近 100 回合平均回报、epsilon、缓冲区大小
        recent_window = episode_return_history[-100:]
        recent_avg_return = sum(recent_window) / len(recent_window)
        pbar.set_postfix({
            '最近100回合平均回报': f'{recent_avg_return:.2f}',
            'epsilon': f'{epsilon:.3f}',
            'replay_size': replay_buffer.size,
        })

    pbar.close()

    # 训练结束后，从主网络中提取最终确定性策略
    _, final_policy = approx_q_to_v_and_policy_dqn(env, q_network, device)
    print(f'Deep Q-learning 训练完成，共 {n_episodes} 个 episode')

    return q_network, final_policy, episode_return_history, policy_change_history


def plot_deep_q_learning_results(env, q_network, final_policy,
                                 episode_return_history, policy_change_history,
                                 device, save_path=None):
    """绘制 Deep Q-learning 训练结果图。

    图像布局为 2×2：
        - 左上：最终确定性策略与近似 Q 值对应的 V(s) 热力图；
        - 右上：每回合累计回报与滑动平均；
        - 左下：策略变化格子数（每 100 回合记录一次）；
        - 右下：起点状态下各动作近似 Q 值柱状图。
    """
    V, _ = approx_q_to_v_and_policy_dqn(env, q_network, device)
    smoothed_returns = moving_average(episode_return_history, window_size=200)

    fig, axes = plt.subplots(2, 2, figsize=(18, 16))

    # 左上：值函数 + 策略热力图
    plot_value_and_policy(
        env,
        V,
        final_policy,
        title='Deep Q-learning —— 最终确定性策略与近似Q值热力图',
        ax=axes[0, 0]
    )

    # 右上：回报曲线
    x = list(range(1, len(episode_return_history) + 1))
    axes[0, 1].plot(x, episode_return_history, color='lightgray', linewidth=1.0, label='每回合回报')
    axes[0, 1].plot(x, smoothed_returns, color='darkorange', linewidth=2.0, label='滑动平均回报')
    axes[0, 1].set_xlabel('Episode', fontsize=12)
    axes[0, 1].set_ylabel('累计回报', fontsize=12)
    axes[0, 1].set_title('Deep Q-learning —— 训练回报曲线', fontsize=13)
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    # 左下：策略变化格子数
    if policy_change_history:
        x_policy = [i * 100 for i in range(1, len(policy_change_history) + 1)]
        axes[1, 0].plot(x_policy, policy_change_history, color='steelblue', linewidth=1.8)
    axes[1, 0].set_xlabel('Episode', fontsize=12)
    axes[1, 0].set_ylabel('策略变化格子数', fontsize=12)
    axes[1, 0].set_title('Deep Q-learning —— 策略变化曲线', fontsize=13)
    axes[1, 0].grid(True, alpha=0.3)

    # 右下：起点状态各动作近似 Q 值
    start_q_values = q_values_dqn(env, q_network, env.start, device)
    axes[1, 1].bar(env.action_names, start_q_values,
                   color=['#5B8FF9', '#61DDAA', '#65789B', '#F6BD16'])
    axes[1, 1].set_xlabel('动作', fontsize=12)
    axes[1, 1].set_ylabel('Q(start, a)', fontsize=12)
    axes[1, 1].set_title('Deep Q-learning —— 起点状态动作价值', fontsize=13)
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

    # 构建与线性函数逼近脚本相同的 6×6 网格环境
    env = GridWorld(
        rows=6, cols=6,
        start=(0, 0), goal=(5, 5),
        obstacles=OBSTACLES_10X10,
        gamma=0.9,
        reward_step=0,
        reward_goal=100,
        slip_prob=0.2,
    )

    # 超参数配置
    N_EPISODES = 5000
    BUFFER_CAPACITY = 50000
    BATCH_SIZE = 64
    MIN_REPLAY_SIZE = 1000
    LEARNING_RATE = 1e-3
    TARGET_UPDATE_FREQ = 1000
    EPSILON_START = 1.0
    EPSILON_END = 0.05

    # 优先使用 MPS（Apple Silicon GPU），其次 CUDA，最后回退 CPU
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    q_net, final_policy_dqn, episode_returns_dqn, policy_changes_dqn = deep_q_learning(
        env,
        n_episodes=N_EPISODES,
        gamma=0.9,
        buffer_capacity=BUFFER_CAPACITY,
        batch_size=BATCH_SIZE,
        min_replay_size=MIN_REPLAY_SIZE,
        learning_rate=LEARNING_RATE,
        target_update_freq=TARGET_UPDATE_FREQ,
        epsilon_start=EPSILON_START,
        epsilon_end=EPSILON_END,
        max_steps=3000,
    )

    output_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'outputs', 'Value-Function-Approximation')


    os.makedirs(output_dir, exist_ok=True)


    result_path = os.path.join(output_dir, 'deep_q_learning_result.png')
    plot_deep_q_learning_results(
        env,
        q_net,
        final_policy_dqn,
        episode_returns_dqn,
        policy_changes_dqn,
        device=device,
        save_path=result_path,
    )
