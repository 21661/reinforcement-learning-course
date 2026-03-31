import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import random
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from rl_utils import GridWorld
from rl_utils.visualize import plot_value_and_policy


# 10×10 网格障碍物坐标（与 MC、Sarsa 脚本保持一致）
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

# 乐观初始 Q 值（大于最大奖励 100，鼓励早期探索）
OPTIMISTIC_Q_INIT = 200.0


def choose_greedy_action(env, Q, state):
    """在给定状态上按贪心原则选择动作。

    当多个动作的 Q 值并列最大时，随机打破平局，避免策略长期偏向固定方向。

    参数：
        env: GridWorld 实例
        Q: dict，键为 (state, action)，值为对应 Q 值
        state: 当前状态 (row, col)

    返回：
        action_idx: 被选中的贪心动作索引
    """
    q_values = [Q[(state, a)] for a in range(env.n_actions)]
    best_value = max(q_values)
    best_actions = [a for a, q in enumerate(q_values) if np.isclose(q, best_value)]
    return random.choice(best_actions)


def choose_epsilon_greedy_action(env, Q, state, epsilon):
    """在给定状态上按 ε-greedy 策略选择动作。

    以 epsilon 的概率随机探索，以 1-epsilon 的概率选择当前贪心动作。

    参数：
        env: GridWorld 实例
        Q: dict，键为 (state, action)，值为对应 Q 值
        state: 当前状态 (row, col)
        epsilon: 探索率

    返回：
        action_idx: 被选中的动作索引
    """
    if random.random() < epsilon:
        return random.randrange(env.n_actions)
    return choose_greedy_action(env, Q, state)


def q_to_v_and_policy(env, Q):
    """从 Q(s,a) 提取状态值函数 V(s) 和最终确定性策略 π(s)。

    V(s) = max_a Q(s,a)，π(s) = argmax_a Q(s,a)。
    终点状态的值函数手动设为 0，对应策略标记为 -1。

    参数：
        env: GridWorld 实例
        Q: dict，键为 (state, action)，值为对应 Q 值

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

        best_action = choose_greedy_action(env, Q, state)
        V[state] = Q[(state, best_action)]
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


def q_learning_off_policy(env, n_episodes=50000, alpha=0.1, epsilon=0.1,
                          gamma=None, max_steps=3000):
    """基于伪代码实现的 Q-learning（off-policy 版本）。

    核心思想：
    - 经验由行为策略 b 采样，这里 b 取为“相对于 Q 的 ε-greedy 策略”；
    - Q 值更新使用 Q-learning 的标准目标：r + γ max_a Q(s', a)，对应对 Q 贪心的目标策略；
    - 目标策略 target_policy 显式存为“在每个状态上对 Q 贪心的动作”，与 b 不必相同。

    参数：
        env: GridWorld 实例
        n_episodes: 训练回合数
        alpha: 学习率
        epsilon: 行为策略 b 的探索率
        gamma: 折扣因子，None 时使用 env.gamma
        max_steps: 单个 episode 的最大步数

    返回：
        Q: 学到的动作值函数
        behavior_policy: dict，行为策略 b 在各状态下的“贪心核心动作”（实际采样仍然是 ε-greedy）
        target_policy: dict，目标策略 π 在各状态下的贪心动作
        final_policy: dict，由最终 Q 提取出的确定性策略（纯贪心）
        episode_return_history: 每回合累计回报
        policy_change_history: 每 100 个 episode 统计一次目标策略变化格子数
    """
    if gamma is None:
        gamma = env.gamma

    states = env.all_states()
    non_goal_states = [s for s in states if s != env.goal]

    # 使用乐观初始值，对所有 (s,a) 赋同一个较大的起始 Q
    Q = defaultdict(lambda: OPTIMISTIC_Q_INIT)

    # 行为策略 b 与目标策略 π：这里都只记录“贪心动作”，
    # 实际采样时 b 仍然通过 ε-greedy 进行探索。
    behavior_policy = {s: random.randrange(env.n_actions) for s in non_goal_states}
    behavior_policy[env.goal] = -1
    target_policy = dict(behavior_policy)

    episode_return_history = []
    policy_change_history = []
    prev_target_policy = dict(target_policy)

    pbar = tqdm(range(n_episodes), desc='Q-learning Off-policy 训练', unit='episode', dynamic_ncols=True)

    for ep in pbar:
        state = env.start
        episode_return = 0.0

        for _ in range(max_steps):
            # 行为策略 b：相对于当前 Q 的 ε-greedy 策略
            action = choose_epsilon_greedy_action(env, Q, state, epsilon)

            next_state, reward = env.sample_step(state, action)
            episode_return += reward

            # Q-learning 目标使用下一状态下 Q 的最大值，对应“贪心目标策略”
            if next_state == env.goal:
                td_target = reward
            else:
                max_next_q = max(Q[(next_state, a)] for a in range(env.n_actions))
                td_target = reward + gamma * max_next_q

            td_error = td_target - Q[(state, action)]
            Q[(state, action)] += alpha * td_error

            # 更新目标策略 π：在当前状态 state 上对 Q 贪心
            if state != env.goal:
                greedy_action = choose_greedy_action(env, Q, state)
                target_policy[state] = greedy_action
                behavior_policy[state] = greedy_action  # 记录 b 的“贪心核心”，实际采样仍 ε-greedy

            if next_state == env.goal:
                break

            state = next_state

        episode_return_history.append(episode_return)

        # 每 100 个 episode 统计一次目标策略变化的格子数
        if (ep + 1) % 100 == 0:
            changes = sum(1 for s in non_goal_states if target_policy[s] != prev_target_policy[s])
            policy_change_history.append(changes)
            prev_target_policy = dict(target_policy)

        recent_window = episode_return_history[-100:]
        recent_avg_return = sum(recent_window) / len(recent_window)
        pbar.set_postfix({
            '最近100回合平均回报': f'{recent_avg_return:.2f}',
            'epsilon': f'{epsilon:.3f}'
        })

    pbar.close()

    # 从最终 Q 中提取纯贪心的确定性策略，用于可视化
    _, final_policy = q_to_v_and_policy(env, Q)
    print(f'Q-learning Off-policy 训练完成，共 {n_episodes} 个 episode')
    return Q, behavior_policy, target_policy, final_policy, episode_return_history, policy_change_history


def q_learning_on_policy(env, n_episodes=50000, alpha=0.1, epsilon=0.1,
                         gamma=None, max_steps=3000):
    """基于伪代码实现的 Q-learning（on-policy 版本）。

    核心思想：
    - 行为策略与目标策略合一，均由当前策略 π_t 决定；
    - 实现上用“相对于 Q 的 ε-greedy 策略”表示 π_t，既负责采样，也负责改进；
    - Q 值更新仍然使用 Q-learning 的 max 目标：r + γ max_a Q(s',a)，
      只是采样轨迹时始终跟随当前 π_t，因此从“实现方式”上是 on-policy。

    参数：
        env: GridWorld 实例
        n_episodes: 训练回合数
        alpha: 学习率
        epsilon: 策略 π_t 的探索率（同时充当行为策略和目标策略的 ε-soft 程度）
        gamma: 折扣因子，None 时使用 env.gamma
        max_steps: 单个 episode 的最大步数

    返回：
        Q: 学到的动作值函数
        policy: dict，训练过程中持续改进的“贪心核心策略”（ε-soft 的中心动作）
        final_policy: dict，由最终 Q 提取出的确定性策略（纯贪心）
        episode_return_history: 每回合累计回报
        policy_change_history: 每 100 个 episode 统计一次策略变化格子数
    """
    if gamma is None:
        gamma = env.gamma

    states = env.all_states()
    non_goal_states = [s for s in states if s != env.goal]

    Q = defaultdict(lambda: OPTIMISTIC_Q_INIT)
    policy = {s: random.randrange(env.n_actions) for s in non_goal_states}
    policy[env.goal] = -1

    episode_return_history = []
    policy_change_history = []
    prev_policy = dict(policy)

    pbar = tqdm(range(n_episodes), desc='Q-learning On-policy 训练', unit='episode', dynamic_ncols=True)

    for ep in pbar:
        state = env.start
        episode_return = 0.0

        for _ in range(max_steps):
            # 行为策略 = 目标策略 = 当前 ε-greedy 策略 π_t
            action = choose_epsilon_greedy_action(env, Q, state, epsilon)

            next_state, reward = env.sample_step(state, action)
            episode_return += reward

            # 仍使用 Q-learning 的 max 目标，但轨迹完全跟随 π_t，体现 on-policy 实现方式
            if next_state == env.goal:
                td_target = reward
            else:
                max_next_q = max(Q[(next_state, a)] for a in range(env.n_actions))
                td_target = reward + gamma * max_next_q

            td_error = td_target - Q[(state, action)]
            Q[(state, action)] += alpha * td_error

            # 在当前状态对 Q 贪心，更新策略 π_{t+1} 的“贪心核心动作”
            if state != env.goal:
                greedy_action = choose_greedy_action(env, Q, state)
                policy[state] = greedy_action

            if next_state == env.goal:
                break

            state = next_state

        episode_return_history.append(episode_return)

        if (ep + 1) % 100 == 0:
            changes = sum(1 for s in non_goal_states if policy[s] != prev_policy[s])
            policy_change_history.append(changes)
            prev_policy = dict(policy)

        recent_window = episode_return_history[-100:]
        recent_avg_return = sum(recent_window) / len(recent_window)
        pbar.set_postfix({
            '最近100回合平均回报': f'{recent_avg_return:.2f}',
            'epsilon': f'{epsilon:.3f}'
        })

    pbar.close()

    _, final_policy = q_to_v_and_policy(env, Q)
    print(f'Q-learning On-policy 训练完成，共 {n_episodes} 个 episode')
    return Q, policy, final_policy, episode_return_history, policy_change_history


def plot_q_learning_results(env, Q, final_policy, episode_return_history,
                            policy_change_history, title_prefix, save_path=None):
    """绘制 Q-learning 训练结果图。

    图像布局为 2×2：
    - 左上：最终确定性策略与 Q 值热力图；
    - 右上：每回合累计回报与滑动平均；
    - 左下：策略变化格子数（每 100 回合一次）；
    - 右下：起点状态下各动作 Q 值柱状图。

    参数：
        env: GridWorld 实例
        Q: 学到的动作值函数
        final_policy: 由最终 Q 提取出的确定性策略
        episode_return_history: 每回合累计回报
        policy_change_history: 每 100 回合记录一次策略变化格子数
        title_prefix: 字符串前缀，用于区分 Off-policy / On-policy 图标题
        save_path: 图像保存路径，默认为 None 表示不保存
    """
    V = {state: 0.0 if state == env.goal else Q[(state, final_policy[state])] for state in env.all_states()}
    smoothed_returns = moving_average(episode_return_history, window_size=200)

    fig, axes = plt.subplots(2, 2, figsize=(18, 16))

    # 左上：值函数 + 策略热力图
    plot_value_and_policy(
        env,
        V,
        final_policy,
        title=f'{title_prefix} —— 最终确定性策略与Q值热力图',
        ax=axes[0, 0]
    )

    # 右上：回报曲线
    x = list(range(1, len(episode_return_history) + 1))
    axes[0, 1].plot(x, episode_return_history, color='lightgray', linewidth=1.0, label='每回合回报')
    axes[0, 1].plot(x, smoothed_returns, color='darkorange', linewidth=2.0, label='滑动平均回报')
    axes[0, 1].set_xlabel('Episode', fontsize=12)
    axes[0, 1].set_ylabel('累计回报', fontsize=12)
    axes[0, 1].set_title(f'{title_prefix} —— 训练回报曲线', fontsize=13)
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    # 左下：策略变化格子数（每 100 回合记录一次）
    if policy_change_history:
        x_policy = [i * 100 for i in range(1, len(policy_change_history) + 1)]
        axes[1, 0].plot(x_policy, policy_change_history, color='steelblue', linewidth=1.8)
    axes[1, 0].set_xlabel('Episode', fontsize=12)
    axes[1, 0].set_ylabel('策略变化格子数', fontsize=12)
    axes[1, 0].set_title(f'{title_prefix} —— 策略变化曲线', fontsize=13)
    axes[1, 0].grid(True, alpha=0.3)

    # 右下：起点状态各动作 Q 值柱状图
    start_q_values = [Q[(env.start, a)] for a in range(env.n_actions)]
    axes[1, 1].bar(env.action_names, start_q_values,
                   color=['#5B8FF9', '#61DDAA', '#65789B', '#F6BD16'])
    axes[1, 1].set_xlabel('动作', fontsize=12)
    axes[1, 1].set_ylabel('Q(start, a)', fontsize=12)
    axes[1, 1].set_title(f'{title_prefix} —— 起点状态动作价值', fontsize=13)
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

    # 构建与前面 MC / Sarsa 相同的 10×10 随机性网格环境
    env = GridWorld(
        rows=10, cols=10,
        start=(0, 0), goal=(9, 9),
        obstacles=OBSTACLES_10X10,
        gamma=0.95,
        reward_step=0,
        reward_goal=100,
        slip_prob=0.2,
    )

    N_EPISODES = 50000
    ALPHA = 0.1
    EPSILON = 0.1

    # ── 算法 A：Q-learning Off-policy 版本 ──
    Q_off, behavior_policy_off, target_policy_off, final_policy_off, \
        episode_returns_off, policy_changes_off = q_learning_off_policy(
            env,
            n_episodes=N_EPISODES,
            alpha=ALPHA,
            epsilon=EPSILON,
            max_steps=3000,
        )

    output_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'outputs', 'Temporal-Difference-Learning')


    os.makedirs(output_dir, exist_ok=True)


    result_path_off = os.path.join(output_dir, 'q_learning_off_policy_result.png')
    plot_q_learning_results(
        env,
        Q_off,
        final_policy_off,
        episode_returns_off,
        policy_changes_off,
        title_prefix='Q-learning Off-policy',
        save_path=result_path_off,
    )

    # ── 算法 B：Q-learning On-policy 版本 ──
    Q_on, policy_on, final_policy_on, episode_returns_on, policy_changes_on = q_learning_on_policy(
        env,
        n_episodes=N_EPISODES,
        alpha=ALPHA,
        epsilon=EPSILON,
        max_steps=3000,
    )

    output_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'outputs', 'Temporal-Difference-Learning')


    os.makedirs(output_dir, exist_ok=True)


    result_path_on = os.path.join(output_dir, 'q_learning_on_policy_result.png')
    plot_q_learning_results(
        env,
        Q_on,
        final_policy_on,
        episode_returns_on,
        policy_changes_on,
        title_prefix='Q-learning On-policy',
        save_path=result_path_on,
    )
