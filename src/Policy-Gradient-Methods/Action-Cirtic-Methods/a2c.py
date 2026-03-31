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


# 6×6 网格的障碍物坐标
# 设计两道横向障碍墙 + 侧翼障碍点，形成双重迂回迷宫：
#   第一道墙 (1,1)-(1,3)：迫使智能体从左侧(列0)或右侧(列4-5)绕行
OBSTACLES_6X6 = {
    (1, 1), (1, 2), (1, 3),  # 第一道横向障碍墙
    (2, 4),                   # 右侧附加障碍点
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


class ActorNetwork(nn.Module):
    """Actor 网络 π(a|s,θ)，输出动作概率分布。"""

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
        """前向计算动作 logits。"""
        return self.net(x)

    def get_action_probs(self, x):
        """计算动作概率分布 π(a|s,θ)。"""
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)

    def get_log_prob(self, x, action):
        """计算 log π(a|s,θ)。"""
        logits = self.forward(x)
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs.gather(1, action.unsqueeze(1)).squeeze(1)


class CriticNetwork(nn.Module):
    """Critic 网络 V(s,w)，输出状态值函数。"""

    def __init__(self, feature_dim, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        """前向计算 V(s,w)。"""
        return self.net(x).squeeze(-1)


def sample_action(env, actor_net, state, device):
    """根据 Actor 网络采样动作。"""
    feat = state_to_feature(env, state)
    feat_tensor = torch.from_numpy(feat).float().unsqueeze(0).to(device)

    with torch.no_grad():
        probs = actor_net.get_action_probs(feat_tensor)

    probs_np = probs.cpu().numpy().flatten()
    action = np.random.choice(env.n_actions, p=probs_np)

    return action


def choose_greedy_action(env, actor_net, state, device):
    """根据 Actor 网络贪心选择动作。"""
    feat = state_to_feature(env, state)
    feat_tensor = torch.from_numpy(feat).float().unsqueeze(0).to(device)

    with torch.no_grad():
        probs = actor_net.get_action_probs(feat_tensor)

    return int(torch.argmax(probs, dim=-1).item())


def extract_policy_from_network(env, actor_net, device):
    """从 Actor 网络中提取确定性策略。"""
    policy = {}

    for state in env.all_states():
        if state == env.goal:
            policy[state] = -1
            continue

        action = choose_greedy_action(env, actor_net, state, device)
        policy[state] = action

    return policy


def moving_average(values, window_size=200):
    """计算序列的滑动平均。"""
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


# =============================================================================
# A2C (Advantage Actor-Critic) - TD Actor-Critic
# =============================================================================
def a2c(env,
        n_episodes=5000,
        gamma=None,
        actor_lr=1e-3,
        critic_lr=1e-3,
        entropy_coef=0.01,  # 熵正则化系数
        max_steps=3000):
    """A2C (Advantage Actor-Critic) 算法。

    对应伪代码：
        At time step t in each episode, do
            1. Generate a_t following π(a|s_t, θ_t), observe r_{t+1}, s_{t+1}
            2. TD error (advantage): δ_t = r_{t+1} + γV(s_{t+1}, w_t) - V(s_t, w_t)
            3. Critic update: w_{t+1} = w_t + α_w * δ_t * ∇_w V(s_t, w_t)
            4. Actor update: θ_{t+1} = θ_t + α_θ * δ_t * ∇_θ ln π(a_t|s_t, θ_t)
                            + β * ∇_θ H(π(·|s_t, θ_t))  # 熵正则化项

    参数：
        env: GridWorld 实例
        n_episodes: 训练回合数
        gamma: 折扣因子
        actor_lr: Actor 网络学习率
        critic_lr: Critic 网络学习率
        entropy_coef: 熵正则化系数，鼓励探索
        max_steps: 单个 episode 最大步数

    返回：
        actor_net: 训练好的 Actor 网络
        critic_net: 训练好的 Critic 网络
        final_policy: 确定性策略
        episode_return_history: 每回合累计回报
        policy_change_history: 每 100 回合策略变化格子数
    """
    if gamma is None:
        gamma = env.gamma

    # 设备选择
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    feature_dim = len(state_to_feature(env, env.start))
    n_actions = env.n_actions

    # 初始化网络
    actor_net = ActorNetwork(feature_dim, n_actions).to(device)
    critic_net = CriticNetwork(feature_dim).to(device)

    actor_optimizer = optim.Adam(actor_net.parameters(), lr=actor_lr)
    critic_optimizer = optim.Adam(critic_net.parameters(), lr=critic_lr)

    states = env.all_states()
    non_goal_states = [s for s in states if s != env.goal]

    # 统计信息
    episode_return_history = []
    policy_change_history = []

    # 初始策略
    policy = {s: random.randrange(env.n_actions) for s in non_goal_states}
    policy[env.goal] = -1

    pbar = tqdm(range(n_episodes), desc='A2C 训练', unit='episode', dynamic_ncols=True)

    for ep in pbar:
        state = env.start
        episode_return = 0.0

        for step in range(max_steps):
            # 采样动作
            action = sample_action(env, actor_net, state, device)

            # 与环境交互
            next_state, reward = env.sample_step(state, action)
            done = (next_state == env.goal)

            episode_return += reward

            # 计算特征
            feat = state_to_feature(env, state)
            feat_tensor = torch.from_numpy(feat).float().unsqueeze(0).to(device)

            next_feat = state_to_feature(env, next_state)
            next_feat_tensor = torch.from_numpy(next_feat).float().unsqueeze(0).to(device)

            # 计算 V(s) 和 V(s')
            v_s = critic_net(feat_tensor)
            with torch.no_grad():
                v_next = critic_net(next_feat_tensor)
                if done:
                    v_next = torch.tensor(0.0, dtype=torch.float32).to(device)

            # TD error: δ_t = r_{t+1} + γV(s_{t+1}) - V(s_t)
            td_error = reward + gamma * v_next - v_s

            # Critic 更新: 最小化 (δ_t)^2
            critic_loss = td_error ** 2

            critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_optimizer.step()

            # Actor 更新: 最大化 δ_t * log π(a|s,θ) + β * H(π)
            action_tensor = torch.tensor([action]).to(device)
            log_prob = actor_net.get_log_prob(feat_tensor, action_tensor)

            # 计算熵正则化项：H(π) = -Σ π(a|s) log π(a|s)
            probs = actor_net.get_action_probs(feat_tensor)
            entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1)

            # 总损失 = 策略梯度损失 - 熵奖励（负号因为要最大化）
            actor_loss = -td_error.detach() * log_prob - entropy_coef * entropy

            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()

            state = next_state

            if done:
                break

        episode_return_history.append(episode_return)

        # 每 100 回合统计策略变化
        if (ep + 1) % 100 == 0:
            new_policy = extract_policy_from_network(env, actor_net, device)
            changes = sum(1 for s in non_goal_states if new_policy[s] != policy[s])
            policy_change_history.append(changes)
            policy = new_policy

        # 更新进度条
        recent_window = episode_return_history[-100:]
        recent_avg_return = sum(recent_window) / len(recent_window)
        pbar.set_postfix({
            '最近100回合平均回报': f'{recent_avg_return:.2f}',
        })

    pbar.close()

    final_policy = extract_policy_from_network(env, actor_net, device)
    print(f'A2C 训练完成，共 {n_episodes} 个 episode')

    return actor_net, critic_net, final_policy, episode_return_history, policy_change_history


# =============================================================================
# 可视化函数
# =============================================================================
def plot_a2c_results(env, actor_net, critic_net, final_policy,
                     episode_return_history, policy_change_history,
                     device, save_path=None):
    """绘制 A2C 训练结果图。

    图像布局为 2×2：
        - 左上：最终确定性策略热力图（含 Critic 值函数）
        - 右上：每回合累计回报与滑动平均
        - 左下：策略变化格子数（每 100 回合记录一次）
        - 右下：起点状态各动作概率柱状图
    """
    # 从 Critic 网络提取值函数用于可视化
    V = {}
    for state in env.all_states():
        if state == env.goal:
            V[state] = 0.0
        else:
            feat = state_to_feature(env, state)
            feat_tensor = torch.from_numpy(feat).float().unsqueeze(0).to(device)
            with torch.no_grad():
                V[state] = critic_net(feat_tensor).item()

    smoothed_returns = moving_average(episode_return_history, window_size=200)

    fig, axes = plt.subplots(2, 2, figsize=(18, 16))

    # 左上：策略热力图
    plot_value_and_policy(
        env, V, final_policy,
        title='A2C —— 最终确定性策略热力图',
        ax=axes[0, 0]
    )

    # 右上：回报曲线
    x = list(range(1, len(episode_return_history) + 1))
    axes[0, 1].plot(x, episode_return_history, color='lightgray', linewidth=1.0, label='每回合回报')
    axes[0, 1].plot(x, smoothed_returns, color='darkorange', linewidth=2.0, label='滑动平均回报')
    axes[0, 1].set_xlabel('Episode', fontsize=12)
    axes[0, 1].set_ylabel('累计回报', fontsize=12)
    axes[0, 1].set_title('A2C —— 训练回报曲线', fontsize=13)
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    # 左下：策略变化格子数
    if policy_change_history:
        x_policy = [i * 100 for i in range(1, len(policy_change_history) + 1)]
        axes[1, 0].plot(x_policy, policy_change_history, color='steelblue', linewidth=1.8)
    axes[1, 0].set_xlabel('Episode', fontsize=12)
    axes[1, 0].set_ylabel('策略变化格子数', fontsize=12)
    axes[1, 0].set_title('A2C —— 策略变化曲线', fontsize=13)
    axes[1, 0].grid(True, alpha=0.3)

    # 右下：起点状态各动作概率
    feat = state_to_feature(env, env.start)
    feat_tensor = torch.from_numpy(feat).float().unsqueeze(0).to(device)
    with torch.no_grad():
        probs = actor_net.get_action_probs(feat_tensor)
    probs_np = probs.cpu().numpy().flatten()

    axes[1, 1].bar(env.action_names, probs_np,
                   color=['#5B8FF9', '#61DDAA', '#65789B', '#F6BD16'])
    axes[1, 1].set_xlabel('动作', fontsize=12)
    axes[1, 1].set_ylabel('π(a|start, θ)', fontsize=12)
    axes[1, 1].set_title('A2C —— 起点状态动作概率分布', fontsize=13)
    axes[1, 1].grid(True, axis='y', alpha=0.3)

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'图像已保存至 {save_path}')

    plt.show()


if __name__ == '__main__':
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'PingFang SC', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 构建 6×6 网格环境
    env = GridWorld(
        rows=6, cols=6,
        start=(0, 0), goal=(5, 5),
        obstacles=OBSTACLES_6X6,
        gamma=0.9,
        reward_step=-1,        # 每步有成本，鼓励最短路径
        reward_goal=100,
        reward_obstacle=-10,   # 障碍物惩罚增大到 -10
        slip_prob=0.2,
    )

    # 设备选择
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    # 超参数
    N_EPISODES = 5000
    ACTOR_LR = 3e-4   # 降低学习率，避免震荡
    CRITIC_LR = 1e-3

    print("=" * 60)
    print("开始训练 A2C (Advantage Actor-Critic)")
    print("=" * 60)

    actor_net, critic_net, final_policy, returns, changes = a2c(
        env,
        n_episodes=N_EPISODES,
        gamma=0.9,
        actor_lr=ACTOR_LR,
        critic_lr=CRITIC_LR,
        entropy_coef=0.01,  # 熵正则化系数
        max_steps=3000,
    )

    output_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'outputs', 'Policy-Gradient-Methods')


    os.makedirs(output_dir, exist_ok=True)


    result_path = os.path.join(output_dir, 'a2c_result.png')
    plot_a2c_results(
        env,
        actor_net,
        critic_net,
        final_policy,
        returns,
        changes,
        device=device,
        save_path=result_path,
    )
