import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import random

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from rl_utils import GridWorld
from rl_utils.visualize import plot_value_and_policy


# 6×6 较小网格的障碍物坐标（用于函数逼近实验，加快训练）
OBSTACLES_10X10 = {
    (1, 2), (2, 2), (3, 2),
}


def state_to_feature(env, state):
    """将网格状态映射为线性特征向量 φ(s)。

    这里使用一个更丰富的 6 维特征：
        φ(s) = [row_norm, col_norm, row_norm^2, col_norm^2, dist_norm, 1]
    其中：
        - row_norm, col_norm ∈ [0,1] 分别是行、列的归一化坐标；
        - row_norm^2, col_norm^2 提供非线性项，增强表达能力；
        - dist_norm 是到终点的曼哈顿距离归一化，用于鼓励朝终点前进；
        - 1 为偏置项。
    相比简单平面，这类特征更容易拟合“绕障碍”的复杂价值形状。

    参数：
        env: GridWorld 实例
        state: 当前状态 (row, col)

    返回：
        np.ndarray，形状为 (6,)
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

    return np.array([row_norm, col_norm, row_sq, col_sq, dist_norm, 1.0], dtype=float)


def q_values_linear(env, W, state):
    """返回给定状态下所有动作的近似 Q 值列表 [q(s,0),...,q(s,n-1)]。

    参数：
        env: GridWorld 实例
        W: 权重矩阵，形状为 (n_actions, d)
        state: 当前状态 (row, col)

    返回：
        list[float]，长度为 env.n_actions
    """
    phi = state_to_feature(env, state)
    return [float(np.dot(W[a], phi)) for a in range(env.n_actions)]


def q_value_linear(env, W, state, action):
    """计算线性近似下的单个动作价值 q(s,a; W)。

    参数：
        env: GridWorld 实例
        W: 权重矩阵，形状为 (n_actions, d)
        state: 当前状态 (row, col)
        action: 动作索引

    返回：
        float，q(s,a; W)
    """
    phi = state_to_feature(env, state)
    return float(np.dot(W[action], phi))


def choose_greedy_action_linear(env, W, state):
    """在线性近似下，在给定状态上按贪心原则选择动作。

    当多个动作的近似 Q 值并列最大时，随机打破平局，避免策略长期偏向固定方向。

    参数：
        env: GridWorld 实例
        W: 权重矩阵，形状为 (n_actions, d)
        state: 当前状态 (row, col)

    返回：
        action_idx: 被选中的贪心动作索引
    """
    q_vals = q_values_linear(env, W, state)
    best_value = max(q_vals)
    best_actions = [a for a, q in enumerate(q_vals) if np.isclose(q, best_value)]
    return random.choice(best_actions)


def choose_epsilon_greedy_action_linear(env, W, state, epsilon):
    """在线性近似下，按 ε-greedy 策略选择动作。

    以 epsilon 的概率随机探索，以 1-epsilon 的概率选择当前贪心动作。

    参数：
        env: GridWorld 实例
        W: 权重矩阵，形状为 (n_actions, d)
        state: 当前状态 (row, col)
        epsilon: 探索率

    返回：
        action_idx: 被选中的动作索引
    """
    if random.random() < epsilon:
        return random.randrange(env.n_actions)
    return choose_greedy_action_linear(env, W, state)


def approx_q_to_v_and_policy(env, W):
    """从线性近似的 Q(s,a;W) 提取状态值函数 V(s) 和确定性策略 π(s)。

    V(s) = max_a q(s,a;W)，π(s) = argmax_a q(s,a;W)。
    终点状态的值函数手动设为 0，对应策略标记为 -1。

    参数：
        env: GridWorld 实例
        W: 权重矩阵，形状为 (n_actions, d)

    返回：
        V: dict，{state: value}
        policy: dict，{state: action_idx}，终点动作记为 -1
    """
    V = {}
    policy = {}

    for state in env.all_states():
        if state == env.goal:
            V[state] = 0.0
            policy[state] = -1
            continue

        q_vals = q_values_linear(env, W, state)
        best_action = int(np.argmax(q_vals))
        V[state] = q_vals[best_action]
        policy[state] = best_action

    return V, policy


def moving_average(values, window_size=200):
    """计算序列的滑动平均，用于平滑训练回报曲线。

    参数：
        values: 原始数值序列
        window_size: 滑动窗口大小

    返回：
        avg_values: 与原序列等长的滑动平均结果
    """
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


def sarsa_linear(env, n_episodes=50000, alpha=0.05, epsilon=0.1,
                 gamma=None, max_steps=3000):
    """线性函数逼近版 Sarsa（对应“Value Function Approximation/sarsa”伪代码）。

    核心：
    - 使用线性函数近似 q(s,a;W) ≈ W[a]·φ(s)；
    - 采样序列 (s_t,a_t,r_{t+1},s_{t+1},a_{t+1})；
    - 用 Sarsa TD 目标 r + γ q(s_{t+1},a_{t+1};W) 做参数更新；
    - 策略按当前近似 Q 做 ε-greedy 改进。

    参数：
        env: GridWorld 实例
        n_episodes: 训练回合数
        alpha: 学习率
        epsilon: 探索率
        gamma: 折扣因子，None 时使用 env.gamma
        max_steps: 单个 episode 的最大步数

    返回：
        W: 学到的线性近似参数矩阵，形状 (n_actions, d)
        final_policy: 由最终 W 提取出的确定性策略
        episode_return_history: 每回合累计回报
        policy_change_history: 每 100 个 episode 统计一次策略变化格子数
    """
    if gamma is None:
        gamma = env.gamma

    feature_dim = len(state_to_feature(env, env.start))
    W = np.zeros((env.n_actions, feature_dim), dtype=float)

    states = env.all_states()
    non_goal_states = [s for s in states if s != env.goal]

    episode_return_history = []
    policy_change_history = []

    # 初始策略：完全随机，用于统计“策略变化格子数”
    policy = {s: random.randrange(env.n_actions) for s in non_goal_states}
    policy[env.goal] = -1

    pbar = tqdm(range(n_episodes), desc='Sarsa(线性逼近)训练', unit='episode', dynamic_ncols=True)

    for ep in pbar:
        state = env.start
        action = choose_epsilon_greedy_action_linear(env, W, state, epsilon)
        episode_return = 0.0

        for _ in range(max_steps):
            next_state, reward = env.sample_step(state, action)
            episode_return += reward

            phi_s = state_to_feature(env, state)
            q_sa = float(np.dot(W[action], phi_s))

            if next_state == env.goal:
                td_target = reward
                td_error = td_target - q_sa
                W[action] += alpha * td_error * phi_s
                break

            # Sarsa：下一状态下按当前策略选择 a_{t+1}
            next_action = choose_epsilon_greedy_action_linear(env, W, next_state, epsilon)
            q_next = q_value_linear(env, W, next_state, next_action)
            td_target = reward + gamma * q_next
            td_error = td_target - q_sa

            W[action] += alpha * td_error * phi_s

            state = next_state
            action = next_action

        episode_return_history.append(episode_return)

        # 每 100 个 episode 统计一次策略变化格子数
        if (ep + 1) % 100 == 0:
            new_policy = {}
            changes = 0
            for s in non_goal_states:
                greedy_a = choose_greedy_action_linear(env, W, s)
                new_policy[s] = greedy_a
                if greedy_a != policy[s]:
                    changes += 1
            new_policy[env.goal] = -1
            policy_change_history.append(changes)
            policy = new_policy

        recent_window = episode_return_history[-100:]
        recent_avg_return = sum(recent_window) / len(recent_window)
        pbar.set_postfix({
            '最近100回合平均回报': f'{recent_avg_return:.2f}',
            'epsilon': f'{epsilon:.3f}'
        })

    pbar.close()

    _, final_policy = approx_q_to_v_and_policy(env, W)
    print(f'Sarsa(线性逼近) 训练完成，共 {n_episodes} 个 episode')
    return W, final_policy, episode_return_history, policy_change_history


def plot_sarsa_linear_results(env, W, final_policy, episode_return_history,
                              policy_change_history, save_path=None):
    """绘制线性函数逼近版 Sarsa 的训练结果图。

    图像布局为 2×2：
    - 左上：最终确定性策略与近似 Q 值对应的 V(s) 热力图；
    - 右上：每回合累计回报与滑动平均；
    - 左下：策略变化格子数（每 100 回合记录一次）；
    - 右下：起点状态下各动作近似 Q 值柱状图。

    参数：
        env: GridWorld 实例
        W: 学到的线性近似参数矩阵
        final_policy: 由最终 W 提取的确定性策略
        episode_return_history: 每回合累计回报
        policy_change_history: 每 100 回合策略变化格子数
        save_path: 图像保存路径，默认为 None 表示不保存
    """
    V, _ = approx_q_to_v_and_policy(env, W)
    smoothed_returns = moving_average(episode_return_history, window_size=200)

    fig, axes = plt.subplots(2, 2, figsize=(18, 16))

    # 左上：值函数 + 策略热力图
    plot_value_and_policy(
        env,
        V,
        final_policy,
        title='Sarsa(线性逼近) —— 最终确定性策略与近似Q值热力图',
        ax=axes[0, 0]
    )

    # 右上：回报曲线
    x = list(range(1, len(episode_return_history) + 1))
    axes[0, 1].plot(x, episode_return_history, color='lightgray', linewidth=1.0, label='每回合回报')
    axes[0, 1].plot(x, smoothed_returns, color='darkorange', linewidth=2.0, label='滑动平均回报')
    axes[0, 1].set_xlabel('Episode', fontsize=12)
    axes[0, 1].set_ylabel('累计回报', fontsize=12)
    axes[0, 1].set_title('Sarsa(线性逼近) —— 训练回报曲线', fontsize=13)
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    # 左下：策略变化格子数
    if policy_change_history:
        x_policy = [i * 100 for i in range(1, len(policy_change_history) + 1)]
        axes[1, 0].plot(x_policy, policy_change_history, color='steelblue', linewidth=1.8)
    axes[1, 0].set_xlabel('Episode', fontsize=12)
    axes[1, 0].set_ylabel('策略变化格子数', fontsize=12)
    axes[1, 0].set_title('Sarsa(线性逼近) —— 策略变化曲线', fontsize=13)
    axes[1, 0].grid(True, alpha=0.3)

    # 右下：起点状态各动作近似 Q 值
    start_q_values = q_values_linear(env, W, env.start)
    axes[1, 1].bar(env.action_names, start_q_values,
                   color=['#5B8FF9', '#61DDAA', '#65789B', '#F6BD16'])
    axes[1, 1].set_xlabel('动作', fontsize=12)
    axes[1, 1].set_ylabel('q(start, a; W)', fontsize=12)
    axes[1, 1].set_title('Sarsa(线性逼近) —— 起点状态动作价值', fontsize=13)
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

    # 构建与前面脚本相同的 10×10 随机性网格环境
    env = GridWorld(
        rows=6, cols=6,
        start=(0, 0), goal=(5, 5),
        obstacles=OBSTACLES_10X10,
        gamma=0.9,
        reward_step=0,
        reward_goal=100,
        slip_prob=0.2,
    )

    N_EPISODES = 5000
    ALPHA = 0.05
    EPSILON = 0.1

    W_sarsa, final_policy_sarsa, episode_returns_sarsa, policy_changes_sarsa = sarsa_linear(
        env,
        n_episodes=N_EPISODES,
        alpha=ALPHA,
        epsilon=EPSILON,
        max_steps=3000,
    )

    output_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'outputs', 'Value-Function-Approximation')


    os.makedirs(output_dir, exist_ok=True)


    result_path = os.path.join(output_dir, 'sarsa_linear_result.png')
    plot_sarsa_linear_results(
        env,
        W_sarsa,
        final_policy_sarsa,
        episode_returns_sarsa,
        policy_changes_sarsa,
        save_path=result_path,
    )
