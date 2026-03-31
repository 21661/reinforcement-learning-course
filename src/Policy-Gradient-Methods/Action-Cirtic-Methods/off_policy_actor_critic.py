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
#   第二道墙 (3,1)-(3,3)：与第一道墙形成双层阻隔，增加路径难度
#   附加点 (2,4) 和 (4,4)：封堵右侧的捷径，使路径选择更具挑战性
OBSTACLES_6X6 = {
    (1, 1), (1, 2), (1, 3),  # 第一道横向障碍墙
    (2, 4),                   # 右侧附加障碍点
    (3, 1), (3, 2), (3, 3),  # 第二道横向障碍墙
    (4, 4),                   # 右侧附加障碍点
}


def state_to_feature(env, state):
    """将网格状态映射为特征向量 φ(s)。

    特征维度：6 维
        φ(s) = [row_norm, col_norm, row_norm^2, col_norm^2, dist_norm, 1]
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
    feat_tensor = torch.from_numpy(feat).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = actor_net.get_action_probs(feat_tensor)

    probs_np = probs.cpu().numpy().flatten()
    action = np.random.choice(env.n_actions, p=probs_np)

    return action


def choose_greedy_action(env, actor_net, state, device):
    """根据 Actor 网络贪心选择动作。"""
    feat = state_to_feature(env, state)
    feat_tensor = torch.from_numpy(feat).unsqueeze(0).to(device)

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
# Off-policy Actor-Critic
# =============================================================================
def off_policy_actor_critic(env,
                            n_episodes=5000,
                            gamma=None,
                            actor_lr=1e-3,
                            critic_lr=1e-3,
                            epsilon=0.3,
                            max_steps=3000):
    """Off-policy Actor-Critic 算法（带重要性采样）。

    对应伪代码：
        Initialization:
            - Behavior policy b(a|s)
            - Target policy π(a|s, θ)
            - Value function V(s, w)

        At time step t in each episode, do
            1. Generate a_t following b(a|s_t), observe r_{t+1}, s_{t+1}
            2. TD error: δ_t = r_{t+1} + γV(s_{t+1}, w_t) - V(s_t, w_t)
            3. Critic update: w_{t+1} = w_t + α_w * δ_t * ∇_w V(s_t, w_t)
            4. Actor update: θ_{t+1} = θ_t + α_θ * (π(a_t|s_t,θ_t)/b(a_t|s_t)) * δ_t * ∇_θ ln π(a_t|s_t,θ_t)

    参数：
        env: GridWorld 实例
        n_episodes: 训练回合数
        gamma: 折扣因子
        actor_lr: Actor 网络学习率
        critic_lr: Critic 网络学习率
        epsilon: 行为策略的探索率（ε-greedy）
        max_steps: 单个 episode 最大步数

    返回：
        actor_net: 训练好的 Actor 网络（目标策略）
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

    def behavior_policy_probs(actor_net, state, device, epsilon):
        """行为策略 b(a|s) = (1-ε)*π(a|s) + ε/|A|（ε-soft 策略）"""
        feat = state_to_feature(env, state)
        feat_tensor = torch.from_numpy(feat).unsqueeze(0).to(device)

        with torch.no_grad():
            pi_probs = actor_net.get_action_probs(feat_tensor).cpu().numpy().flatten()

        # ε-soft: b(a|s) = (1-ε)*π(a|s) + ε/|A|
        b_probs = (1 - epsilon) * pi_probs + epsilon / n_actions
        b_probs = b_probs / b_probs.sum()  # 归一化

        return b_probs

    def sample_from_behavior_policy(actor_net, state, device, epsilon):
        """从行为策略 b(a|s) 采样动作"""
        b_probs = behavior_policy_probs(actor_net, state, device, epsilon)
        action = np.random.choice(n_actions, p=b_probs)
        return action, b_probs[action]

    pbar = tqdm(range(n_episodes), desc='Off-policy Actor-Critic 训练', unit='episode', dynamic_ncols=True)

    for ep in pbar:
        state = env.start
        episode_return = 0.0

        for step in range(max_steps):
            # 从行为策略采样
            action, b_prob = sample_from_behavior_policy(actor_net, state, device, epsilon)

            # 与环境交互
            next_state, reward = env.sample_step(state, action)
            done = (next_state == env.goal)

            episode_return += reward

            # 计算特征
            feat = state_to_feature(env, state)
            feat_tensor = torch.from_numpy(feat).unsqueeze(0).to(device)

            next_feat = state_to_feature(env, next_state)
            next_feat_tensor = torch.from_numpy(next_feat).unsqueeze(0).to(device)

            # 计算 V(s) 和 V(s')
            v_s = critic_net(feat_tensor)
            with torch.no_grad():
                v_next = critic_net(next_feat_tensor)
                if done:
                    v_next = torch.tensor(0.0).to(device)

            # TD error: δ_t = r_{t+1} + γV(s_{t+1}) - V(s_t)
            td_error = reward + gamma * v_next - v_s

            # Critic 更新
            critic_loss = td_error ** 2

            critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_optimizer.step()

            # 计算重要性采样比率 π(a|s) / b(a|s)
            with torch.no_grad():
                pi_probs = actor_net.get_action_probs(feat_tensor).cpu().numpy().flatten()
                pi_prob = pi_probs[action]
                importance_ratio = pi_prob / (b_prob + 1e-10)

            # Actor 更新: 带重要性采样的策略梯度
            action_tensor = torch.tensor([action]).to(device)
            log_prob = actor_net.get_log_prob(feat_tensor, action_tensor)

            # θ ← θ + α * (π(a|s)/b(a|s)) * δ * ∇_θ log π(a|s,θ)
            actor_loss = -importance_ratio * td_error.detach() * log_prob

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
    print(f'Off-policy Actor-Critic 训练完成，共 {n_episodes} 个 episode')

    return actor_net, critic_net, final_policy, episode_return_history, policy_change_history


# =============================================================================
# 可视化函数
# =============================================================================
def plot_off_policy_results(env, actor_net, critic_net, final_policy,
                            episode_return_history, policy_change_history,
                            device, save_path=None):
    """绘制 Off-policy Actor-Critic 训练结果图。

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
            feat_tensor = torch.from_numpy(feat).unsqueeze(0).to(device)
            with torch.no_grad():
                V[state] = critic_net(feat_tensor).item()

    smoothed_returns = moving_average(episode_return_history, window_size=200)

    fig, axes = plt.subplots(2, 2, figsize=(18, 16))

    # 左上：策略热力图
    plot_value_and_policy(
        env, V, final_policy,
        title='Off-policy Actor-Critic —— 最终确定性策略热力图',
        ax=axes[0, 0]
    )

    # 右上：回报曲线
    x = list(range(1, len(episode_return_history) + 1))
    axes[0, 1].plot(x, episode_return_history, color='lightgray', linewidth=1.0, label='每回合回报')
    axes[0, 1].plot(x, smoothed_returns, color='darkorange', linewidth=2.0, label='滑动平均回报')
    axes[0, 1].set_xlabel('Episode', fontsize=12)
    axes[0, 1].set_ylabel('累计回报', fontsize=12)
    axes[0, 1].set_title('Off-policy Actor-Critic —— 训练回报曲线', fontsize=13)
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    # 左下：策略变化格子数
    if policy_change_history:
        x_policy = [i * 100 for i in range(1, len(policy_change_history) + 1)]
        axes[1, 0].plot(x_policy, policy_change_history, color='steelblue', linewidth=1.8)
    axes[1, 0].set_xlabel('Episode', fontsize=12)
    axes[1, 0].set_ylabel('策略变化格子数', fontsize=12)
    axes[1, 0].set_title('Off-policy Actor-Critic —— 策略变化曲线', fontsize=13)
    axes[1, 0].grid(True, alpha=0.3)

    # 右下：起点状态各动作概率
    feat = state_to_feature(env, env.start)
    feat_tensor = torch.from_numpy(feat).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = actor_net.get_action_probs(feat_tensor)
    probs_np = probs.cpu().numpy().flatten()

    axes[1, 1].bar(env.action_names, probs_np,
                   color=['#5B8FF9', '#61DDAA', '#65789B', '#F6BD16'])
    axes[1, 1].set_xlabel('动作', fontsize=12)
    axes[1, 1].set_ylabel('π(a|start, θ)', fontsize=12)
    axes[1, 1].set_title('Off-policy Actor-Critic —— 起点状态动作概率分布', fontsize=13)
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
        reward_step=0,
        reward_goal=100,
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
    ACTOR_LR = 1e-3
    CRITIC_LR = 1e-3

    print("=" * 60)
    print("开始训练 Off-policy Actor-Critic")
    print("=" * 60)

    actor_net, critic_net, final_policy, returns, changes = off_policy_actor_critic(
        env,
        n_episodes=N_EPISODES,
        gamma=0.9,
        actor_lr=ACTOR_LR,
        critic_lr=CRITIC_LR,
        epsilon=0.3,
        max_steps=3000,
    )

    output_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'outputs', 'Policy-Gradient-Methods')


    os.makedirs(output_dir, exist_ok=True)


    result_path = os.path.join(output_dir, 'off_policy_actor_critic_result.png')
    plot_off_policy_results(
        env,
        actor_net,
        critic_net,
        final_policy,
        returns,
        changes,
        device=device,
        save_path=result_path,
    )
