import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import random
from collections import defaultdict

import matplotlib.pyplot as plt
from tqdm import tqdm

from rl_utils import (
    GridWorld,
    OBSTACLES_10X10,
    choose_greedy_action,
    choose_epsilon_greedy_action,
    q_to_v_and_policy,
    moving_average
)
from rl_utils.visualize import plot_value_and_policy

# 乐观初始 Q 值（高于实际最大奖励 100，鼓励早期探索）
OPTIMISTIC_Q_INIT = 200.0


def sarsa(env, n_episodes=5000, alpha=0.1, epsilon=0.1, gamma=None, max_steps=3000):
    """
    使用基础 Sarsa 算法在网格世界中进行 on-policy 控制学习。

    每个 episode 中：
    1. 从起点开始
    2. 按当前 ε-greedy 策略选择动作
    3. 与环境交互得到 (r, s')
    4. 若未终止，则在 s' 上继续按当前策略选择 a'
    5. 使用 TD 目标更新 Q(s,a)

    参数：
        env: GridWorld 实例
        n_episodes: 训练回合数
        alpha: 学习率
        epsilon: 探索率
        gamma: 折扣因子，None 时使用 env.gamma
        max_steps: 单个 episode 的最大步数，避免陷入过长轨迹

    返回：
        Q: 学到的动作值函数
        behavior_policy: 训练过程中持续改进的行为策略
        final_policy: 训练结束后由最终 Q 提取的确定性策略
        episode_return_history: 每回合累计回报
        policy_change_history: 每 100 个 episode 统计一次策略变化格子数
    """
    if gamma is None:
        gamma = env.gamma

    states = env.all_states()
    non_goal_states = [s for s in states if s != env.goal]

    # 使用乐观初始值，对所有 (s,a) 赋同一个较大的起始 Q
    Q = defaultdict(lambda: OPTIMISTIC_Q_INIT)
    behavior_policy = {s: random.randrange(env.n_actions) for s in non_goal_states}
    behavior_policy[env.goal] = -1

    episode_return_history = []
    policy_change_history = []
    prev_policy = dict(behavior_policy)

    pbar = tqdm(range(n_episodes), desc='Sarsa训练', unit='episode', dynamic_ncols=True)

    for ep in pbar:
        state = env.start
        action = choose_epsilon_greedy_action(env, Q, state, epsilon)
        episode_return = 0.0

        for _ in range(max_steps):
            next_state, reward = env.sample_step(state, action)
            episode_return += reward

            if next_state == env.goal:
                # 终点状态无后续动作，TD 目标退化为即时回报
                td_target = reward
                td_error = td_target - Q[(state, action)]
                Q[(state, action)] += alpha * td_error

                # 在更新后按贪心策略改进当前状态的行为策略
                behavior_policy[state] = choose_greedy_action(env, Q, state)
                break

            # Sarsa：使用采样到的下一步 (s', a') 构造 TD 目标
            next_action = choose_epsilon_greedy_action(env, Q, next_state, epsilon)
            td_target = reward + gamma * Q[(next_state, next_action)]
            td_error = td_target - Q[(state, action)]
            Q[(state, action)] += alpha * td_error

            behavior_policy[state] = choose_greedy_action(env, Q, state)
            behavior_policy[next_state] = choose_greedy_action(env, Q, next_state)

            state = next_state
            action = next_action

        episode_return_history.append(episode_return)

        if (ep + 1) % 100 == 0:
            changes = sum(1 for s in non_goal_states if behavior_policy[s] != prev_policy[s])
            policy_change_history.append(changes)
            prev_policy = dict(behavior_policy)

        recent_window = episode_return_history[-100:]
        recent_avg_return = sum(recent_window) / len(recent_window)
        pbar.set_postfix({
            '最近100回合平均回报': f'{recent_avg_return:.2f}',
            'epsilon': f'{epsilon:.3f}'
        })

    pbar.close()

    _, final_policy = q_to_v_and_policy(env, Q)
    print(f'Sarsa 训练完成，共 {n_episodes} 个 episode')
    return Q, behavior_policy, final_policy, episode_return_history, policy_change_history



def expected_sarsa(env, n_episodes=5000, alpha=0.1, epsilon=0.1, gamma=None, max_steps=3000):
    """
    使用 Expected Sarsa 算法在网格世界中进行 on-policy 控制学习。

    与基础 Sarsa 不同之处在于：
    备份目标使用下一状态在当前 ε-greedy 策略下的 Q 值期望，
    而不是单一步采样的 Q(s', a')。

    参数：
        env: GridWorld 实例
        n_episodes: 训练回合数
        alpha: 学习率
        epsilon: 探索率
        gamma: 折扣因子，None 时使用 env.gamma
        max_steps: 单个 episode 的最大步数

    返回：
        Q: 学到的动作值函数
        behavior_policy: 训练过程中持续改进的行为策略
        final_policy: 训练结束后由最终 Q 提取的确定性策略
        episode_return_history: 每回合累计回报
        policy_change_history: 每 100 个 episode 统计一次策略变化格子数
    """
    if gamma is None:
        gamma = env.gamma

    states = env.all_states()
    non_goal_states = [s for s in states if s != env.goal]

    # 使用乐观初始值，对所有 (s,a) 赋同一个较大的起始 Q
    Q = defaultdict(lambda: OPTIMISTIC_Q_INIT)
    behavior_policy = {s: random.randrange(env.n_actions) for s in non_goal_states}
    behavior_policy[env.goal] = -1

    episode_return_history = []
    policy_change_history = []
    prev_policy = dict(behavior_policy)

    pbar = tqdm(range(n_episodes), desc='Expected Sarsa训练', unit='episode', dynamic_ncols=True)

    for ep in pbar:
        state = env.start
        action = choose_epsilon_greedy_action(env, Q, state, epsilon)
        episode_return = 0.0

        for _ in range(max_steps):
            next_state, reward = env.sample_step(state, action)
            episode_return += reward

            if next_state == env.goal:
                td_target = reward
                td_error = td_target - Q[(state, action)]
                Q[(state, action)] += alpha * td_error

                behavior_policy[state] = choose_greedy_action(env, Q, state)
                break

            # 计算下一状态在 ε-greedy 策略下的 Q 值期望
            greedy_next_action = choose_greedy_action(env, Q, next_state)
            expected_q_next = 0.0
            for a in range(env.n_actions):
                if a == greedy_next_action:
                    # 贪心动作在 ε-greedy 下的概率
                    prob = 1.0 - epsilon + epsilon / env.n_actions
                else:
                    prob = epsilon / env.n_actions
                expected_q_next += prob * Q[(next_state, a)]

            td_target = reward + gamma * expected_q_next
            td_error = td_target - Q[(state, action)]
            Q[(state, action)] += alpha * td_error

            behavior_policy[state] = choose_greedy_action(env, Q, state)
            behavior_policy[next_state] = choose_greedy_action(env, Q, next_state)

            state = next_state
            action = choose_epsilon_greedy_action(env, Q, state, epsilon)

        episode_return_history.append(episode_return)

        if (ep + 1) % 100 == 0:
            changes = sum(1 for s in non_goal_states if behavior_policy[s] != prev_policy[s])
            policy_change_history.append(changes)
            prev_policy = dict(behavior_policy)

        recent_window = episode_return_history[-100:]
        recent_avg_return = sum(recent_window) / len(recent_window)
        pbar.set_postfix({
            '最近100回合平均回报': f'{recent_avg_return:.2f}',
            'epsilon': f'{epsilon:.3f}'
        })

    pbar.close()

    _, final_policy = q_to_v_and_policy(env, Q)
    print(f'Expected Sarsa 训练完成，共 {n_episodes} 个 episode')
    return Q, behavior_policy, final_policy, episode_return_history, policy_change_history



def n_step_sarsa(env, n=3, n_episodes=5000, alpha=0.1, epsilon=0.1, gamma=None, max_steps=3000):
    """
    使用 n-step Sarsa 算法在网格世界中进行 on-policy 控制学习。

    与一步 Sarsa 相比，n-step Sarsa 使用长度为 n 的回报序列
    作为备份目标，在偏差和方差之间做折中：
    - n=1 时退化为基础 Sarsa
    - n 越大，越接近蒙特卡洛方法

    参数：
        env: GridWorld 实例
        n: 回报备份步数
        n_episodes: 训练回合数
        alpha: 学习率
        epsilon: 探索率
        gamma: 折扣因子，None 时使用 env.gamma
        max_steps: 单个 episode 的最大步数

    返回：
        Q: 学到的动作值函数
        behavior_policy: 训练过程中持续改进的行为策略
        final_policy: 训练结束后由最终 Q 提取的确定性策略
        episode_return_history: 每回合累计回报
        policy_change_history: 每 100 个 episode 统计一次策略变化格子数
    """
    if gamma is None:
        gamma = env.gamma

    states = env.all_states()
    non_goal_states = [s for s in states if s != env.goal]

    # 使用乐观初始值，对所有 (s,a) 赋同一个较大的起始 Q
    Q = defaultdict(lambda: OPTIMISTIC_Q_INIT)
    behavior_policy = {s: random.randrange(env.n_actions) for s in non_goal_states}
    behavior_policy[env.goal] = -1

    episode_return_history = []
    policy_change_history = []
    prev_policy = dict(behavior_policy)

    pbar = tqdm(range(n_episodes), desc=f'n-step Sarsa训练(n={n})', unit='episode', dynamic_ncols=True)

    for ep in pbar:
        # 按 Sutton & Barto 书中伪代码实现 n-step Sarsa
        S = [env.start]              # 状态序列 S_0, S_1, ...
        A = [choose_epsilon_greedy_action(env, Q, S[0], epsilon)]  # 动作序列 A_0, A_1, ...
        R = [0.0]                    # 奖励序列 R_0(占位), R_1, ...

        T = float('inf')
        t = 0
        episode_return = 0.0

        while True:
            if t < T and t < max_steps:
                # 采样下一步 (R_{t+1}, S_{t+1})，并按策略选择 A_{t+1}
                next_state, reward = env.sample_step(S[t], A[t])
                S.append(next_state)
                R.append(reward)
                episode_return += reward

                if next_state == env.goal:
                    T = t + 1
                else:
                    next_action = choose_epsilon_greedy_action(env, Q, next_state, epsilon)
                    A.append(next_action)

            tau = t - n + 1
            if tau >= 0:
                # 计算从 tau 开始的 n 步回报（或直到终止）
                G = 0.0
                upper = int(min(tau + n, T))
                for i in range(tau + 1, upper + 1):
                    G += (gamma ** (i - tau - 1)) * R[i]

                if tau + n < T:
                    G += (gamma ** n) * Q[(S[tau + n], A[tau + n])]

                state_tau = S[tau]
                action_tau = A[tau]
                old_q = Q[(state_tau, action_tau)]
                Q[(state_tau, action_tau)] += alpha * (G - old_q)

                if state_tau != env.goal:
                    behavior_policy[state_tau] = choose_greedy_action(env, Q, state_tau)

            if tau == T - 1:
                break

            t += 1

        episode_return_history.append(episode_return)

        if (ep + 1) % 100 == 0:
            changes = sum(1 for s in non_goal_states if behavior_policy[s] != prev_policy[s])
            policy_change_history.append(changes)
            prev_policy = dict(behavior_policy)

        recent_window = episode_return_history[-100:]
        recent_avg_return = sum(recent_window) / len(recent_window)
        pbar.set_postfix({
            '最近100回合平均回报': f'{recent_avg_return:.2f}',
            'epsilon': f'{epsilon:.3f}'
        })

    pbar.close()

    _, final_policy = q_to_v_and_policy(env, Q)
    print(f'n-step Sarsa 训练完成，共 {n_episodes} 个 episode，n={n}')
    return Q, behavior_policy, final_policy, episode_return_history, policy_change_history



def plot_sarsa_results(env, Q, final_policy, episode_return_history, policy_change_history, save_path=None):
    """
    绘制 Sarsa 的训练结果图。

    图像布局为 2×2：
    - 左上：最终确定性策略与 Q 值热力图
    - 右上：每回合累计回报与滑动平均
    - 左下：策略变化格子数
    - 右下：起点状态下各动作 Q 值柱状图

    参数：
        env: GridWorld 实例
        Q: 学到的动作值函数
        final_policy: 训练结束后提取出的确定性策略
        episode_return_history: 每回合累计回报
        policy_change_history: 每 100 个 episode 记录的策略变化格子数
        save_path: 图像保存路径，默认为 None 表示不保存
    """
    V = {state: 0.0 if state == env.goal else Q[(state, final_policy[state])] for state in env.all_states()}
    smoothed_returns = moving_average(episode_return_history, window_size=200)

    fig, axes = plt.subplots(2, 2, figsize=(18, 16))

    plot_value_and_policy(
        env,
        V,
        final_policy,
        title='Sarsa —— 最终确定性策略与Q值热力图',
        ax=axes[0, 0]
    )

    x = list(range(1, len(episode_return_history) + 1))
    axes[0, 1].plot(x, episode_return_history, color='lightgray', linewidth=1.0, label='每回合回报')
    axes[0, 1].plot(x, smoothed_returns, color='darkorange', linewidth=2.0, label='滑动平均回报')
    axes[0, 1].set_xlabel('Episode', fontsize=12)
    axes[0, 1].set_ylabel('累计回报', fontsize=12)
    axes[0, 1].set_title('Sarsa —— 训练回报曲线', fontsize=13)
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    x_policy = [i * 100 for i in range(1, len(policy_change_history) + 1)]
    axes[1, 0].plot(x_policy, policy_change_history, color='steelblue', linewidth=1.8)
    axes[1, 0].set_xlabel('Episode', fontsize=12)
    axes[1, 0].set_ylabel('策略变化格子数', fontsize=12)
    axes[1, 0].set_title('Sarsa —— 策略变化曲线', fontsize=13)
    axes[1, 0].grid(True, alpha=0.3)

    start_q_values = [Q[(env.start, a)] for a in range(env.n_actions)]
    axes[1, 1].bar(env.action_names, start_q_values, color=['#5B8FF9', '#61DDAA', '#65789B', '#F6BD16'])
    axes[1, 1].set_xlabel('动作', fontsize=12)
    axes[1, 1].set_ylabel('Q(start, a)', fontsize=12)
    axes[1, 1].set_title('Sarsa —— 起点状态动作价值', fontsize=13)
    axes[1, 1].grid(True, axis='y', alpha=0.3)

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'图像已保存至 {save_path}')

    plt.show()


if __name__ == '__main__':
    plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'PingFang SC', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    env = GridWorld(
        rows=10, cols=10,
        start=(0, 0), goal=(9, 9),
        obstacles=OBSTACLES_10X10,
        gamma=0.95,
        reward_step=0,
        reward_goal=100,
        slip_prob=0.2,
    )

    N_EPISODES = 5000
    ALPHA = 0.1
    EPSILON = 0.1

    # 输出路径：统一保存到 outputs 目录
    output_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'outputs', 'Temporal-Difference-Learning')
    os.makedirs(output_dir, exist_ok=True)

    # 基础 Sarsa
    Q_sarsa, behavior_policy_sarsa, final_policy_sarsa, episode_returns_sarsa, policy_changes_sarsa = expected_sarsa(
        env,
        n_episodes=N_EPISODES,
        alpha=ALPHA,
        epsilon=EPSILON,
        max_steps=3000,
    )

    result_path_sarsa = os.path.join(output_dir, 'sarsa_basic_result.png')
    plot_sarsa_results(
        env,
        Q_sarsa,
        final_policy_sarsa,
        episode_returns_sarsa,
        policy_changes_sarsa,
        save_path=result_path_sarsa,
    )

    # Expected Sarsa
    Q_exp, behavior_policy_exp, final_policy_exp, episode_returns_exp, policy_changes_exp = expected_sarsa(
        env,
        n_episodes=N_EPISODES,
        alpha=ALPHA,
        epsilon=EPSILON,
        max_steps=3000,
    )

    result_path_exp = os.path.join(output_dir, 'expected_sarsa_result.png')
    plot_sarsa_results(
        env,
        Q_exp,
        final_policy_exp,
        episode_returns_exp,
        policy_changes_exp,
        save_path=result_path_exp,
    )

    # n-step Sarsa（例如 n=5）
    Q_n, behavior_policy_n, final_policy_n, episode_returns_n, policy_changes_n = n_step_sarsa(
        env,
        n=5,
        n_episodes=N_EPISODES,
        alpha=ALPHA,
        epsilon=EPSILON,
        max_steps=3000,
    )

    result_path_n = os.path.join(output_dir, 'n_step_sarsa_result.png')
    plot_sarsa_results(
        env,
        Q_n,
        final_policy_n,
        episode_returns_n,
        policy_changes_n,
        save_path=result_path_n,
    )
