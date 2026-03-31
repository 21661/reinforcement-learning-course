import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import random
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from rl_utils import GridWorld
from rl_utils.visualize import plot_value_and_policy


# 10×10 网格障碍物坐标
OBSTACLES_10X10 = {
    (0,3),(1,3),(1,5),(1,6),(1,7),
    (2,1),(2,3),(2,7),
    (3,1),(3,7),
    (4,1),(4,2),(4,3),(4,4),
    (5,4),(5,6),(5,7),(5,8),
    (6,2),(6,4),(6,6),
    (7,2),(7,6),(7,8),
    (8,2),(8,8),
    (9,8),
}


def generate_episode(env, policy, start_state, start_action, max_steps=3000):
    """
    从指定 (start_state, start_action) 出发生成一条 episode。

    第一步强制执行 start_action（exploring starts 要求），
    后续步骤按 policy 选择动作。

    参数：
        env: GridWorld 实例（需支持 sample_step）
        policy: dict，{state: action_idx}，确定性贪心策略
        start_state: 起始状态 (row, col)
        start_action: 强制执行的首个动作索引
        max_steps: 最大步数，防止无限循环和过早截断

    返回：
        episode: list of (state, action, reward)
    """
    episode = []
    state = start_state
    action = start_action

    for _ in range(max_steps):
        next_state, reward = env.sample_step(state, action)
        episode.append((state, action, reward))
        if next_state == env.goal:
            break
        state = next_state
        action = policy[state]

    return episode


def choose_greedy_action(env, Q, state):
    """
    在状态 state 上按贪心原则选动作，并对并列最优动作做随机打破平局。

    参数：
        env: GridWorld 实例
        Q: dict，{(state, action): float}
        state: 当前状态

    返回：
        action_idx: 贪心动作索引
    """
    q_values = [Q[(state, a)] for a in range(env.n_actions)]
    best_value = max(q_values)
    best_actions = [a for a, q in enumerate(q_values) if np.isclose(q, best_value)]
    return random.choice(best_actions)


def first_visit_updates(episode, gamma):
    """
    基于一条 episode 生成 first-visit MC 所需的更新序列。

    参数：
        episode: list of (state, action, reward)
        gamma: 折扣因子

    返回：
        updates: list of ((state, action), G)，仅包含每个状态动作对的首次访问回报
    """
    returns = [0.0] * len(episode)
    G = 0.0
    for t in range(len(episode) - 1, -1, -1):
        _, _, reward = episode[t]
        G = gamma * G + reward
        returns[t] = G

    first_visit_index = {}
    for t, (state, action, _) in enumerate(episode):
        first_visit_index.setdefault((state, action), t)

    updates = []
    for state_action, t in first_visit_index.items():
        updates.append((state_action, returns[t]))
    return updates


def compute_epsilon(ep, n_episodes, epsilon_start, epsilon_end):
    """
    计算第 ep 个 episode 对应的 ε。

    这里采用线性衰减：
    - 第 0 个 episode 使用 epsilon_start
    - 最后一个 episode 使用 epsilon_end

    参数：
        ep: 当前 episode 下标（从 0 开始）
        n_episodes: 总 episode 数
        epsilon_start: 初始探索率
        epsilon_end: 结束探索率

    返回：
        epsilon: 当前 episode 使用的探索率
    """
    if n_episodes <= 1:
        return epsilon_end
    progress = ep / (n_episodes - 1)
    return epsilon_start + (epsilon_end - epsilon_start) * progress


def mc_exploring_starts(env, n_episodes=50000, gamma=None, max_steps=3000):
    """
    MC Exploring Starts 算法（严格按伪代码，first-visit）。

    初始化：Q(s,a)=0，π(s)=随机动作，Returns(s,a)=[]

    每个 episode：
      1. 随机选取 (s0, a0)
      2. 生成 episode
      3. 反向计算回报 G，first-visit 更新 Q 和 π

    参数：
        env: GridWorld 实例
        n_episodes: 总 episode 数
        gamma: 折扣因子，None 时使用 env.gamma
        max_steps: 单条 episode 的最大步数，防止长路径场景被过早截断

    返回：
        Q: dict，{(state, action): float}
        policy: dict，{state: action_idx}
        policy_change_history: list，每 500 个 episode 记录一次策略变化格子数
    """
    if gamma is None:
        gamma = env.gamma

    states = env.all_states()
    non_goal_states = [s for s in states if s != env.goal]

    # 初始化
    Q = defaultdict(float)                    # Q(s,a) 初始为 0
    returns_sum = defaultdict(float)          # Returns(s,a) 的累计和
    returns_count = defaultdict(int)          # Returns(s,a) 的计数
    policy = {s: random.randrange(env.n_actions) for s in non_goal_states}
    policy[env.goal] = -1

    policy_change_history = []
    prev_policy = dict(policy)

    for ep in range(n_episodes):
        # Exploring starts：随机选取起始 (s0, a0)
        s0 = random.choice(non_goal_states)
        a0 = random.randrange(env.n_actions)

        episode = generate_episode(env, policy, s0, a0, max_steps=max_steps)

        # 严格按 first-visit 更新 Q，并在更新后做贪心策略改进。
        for (s_t, a_t), G in first_visit_updates(episode, gamma):
            returns_sum[(s_t, a_t)] += G
            returns_count[(s_t, a_t)] += 1
            Q[(s_t, a_t)] = returns_sum[(s_t, a_t)] / returns_count[(s_t, a_t)]
            if s_t != env.goal:
                policy[s_t] = choose_greedy_action(env, Q, s_t)

        # 每 500 个 episode 记录策略变化数
        if (ep + 1) % 500 == 0:
            changes = sum(1 for s in non_goal_states if policy[s] != prev_policy[s])
            policy_change_history.append(changes)
            prev_policy = dict(policy)

    print(f"MC Exploring Starts 完成，共 {n_episodes} 个 episode")
    return Q, policy, policy_change_history



def generate_episode_epsilon_greedy(env, Q, epsilon, max_steps=3000):
    """
    使用 ε-greedy 策略从 env.start 出发生成一条 episode。

    参数：
        env: GridWorld 实例
        Q: dict，{(state, action): float}，当前 Q 值
        epsilon: 探索概率
        max_steps: 最大步数

    返回：
        episode: list of (state, action, reward)
    """
    episode = []
    state = env.start

    for _ in range(max_steps):
        # ε-greedy 动作选择
        if random.random() < epsilon:
            action = random.randrange(env.n_actions)
        else:
            action = choose_greedy_action(env, Q, state)

        next_state, reward = env.sample_step(state, action)
        episode.append((state, action, reward))
        if next_state == env.goal:
            break
        state = next_state

    return episode


def mc_epsilon_greedy(env, n_episodes=50000, epsilon_start=0.3,
                      epsilon_end=0.05, gamma=None, max_steps=3000):
    """
    MC ε-greedy（on-policy，first-visit）。

    训练阶段使用随 episode 变化的 ε-greedy 行为策略采样，
    但训练结束后可由最终 Q 提取出确定性策略用于展示。

    参数：
        env: GridWorld 实例
        n_episodes: 总 episode 数
        epsilon_start: 初始探索率
        epsilon_end: 最终探索率
        gamma: 折扣因子，None 时使用 env.gamma
        max_steps: 单条 episode 的最大步数，防止长路径场景被过早截断

    返回：
        Q: dict，{(state, action): float}
        behavior_policy: dict，训练过程中被持续改进的行为策略
        final_policy: dict，由最终 Q 提取出的确定性策略
        policy_change_history: list，每 500 个 episode 记录一次策略变化格子数
        epsilon_history: list，每个 episode 对应的 ε
    """
    if gamma is None:
        gamma = env.gamma

    states = env.all_states()
    non_goal_states = [s for s in states if s != env.goal]

    Q = defaultdict(float)
    returns_sum = defaultdict(float)
    returns_count = defaultdict(int)
    behavior_policy = {s: random.randrange(env.n_actions) for s in non_goal_states}
    behavior_policy[env.goal] = -1

    policy_change_history = []
    epsilon_history = []
    prev_policy = dict(behavior_policy)

    for ep in range(n_episodes):
        # ε 随训练进程线性衰减，并保证最后一轮恰好达到 epsilon_end。
        epsilon = compute_epsilon(ep, n_episodes, epsilon_start, epsilon_end)
        epsilon_history.append(epsilon)

        episode = generate_episode_epsilon_greedy(env, Q, epsilon, max_steps=max_steps)

        # 严格按 first-visit 更新 Q，并在更新后做贪心策略改进。
        for (s_t, a_t), G in first_visit_updates(episode, gamma):
            returns_sum[(s_t, a_t)] += G
            returns_count[(s_t, a_t)] += 1
            Q[(s_t, a_t)] = returns_sum[(s_t, a_t)] / returns_count[(s_t, a_t)]
            if s_t != env.goal:
                behavior_policy[s_t] = choose_greedy_action(env, Q, s_t)

        # 每 500 个 episode 记录策略变化数
        if (ep + 1) % 500 == 0:
            changes = sum(1 for s in non_goal_states if behavior_policy[s] != prev_policy[s])
            policy_change_history.append(changes)
            prev_policy = dict(behavior_policy)

    _, final_policy = q_to_v_and_policy(env, Q)
    print(
        f"MC ε-greedy 完成，共 {n_episodes} 个 episode，"
        f"ε 从 {epsilon_history[0]:.4f} 变化到 {epsilon_history[-1]:.4f}"
    )
    return Q, behavior_policy, final_policy, policy_change_history, epsilon_history



def q_to_v_and_policy(env, Q):
    """
    从 Q(s,a) 提取状态值函数 V(s) 和确定性策略 π(s)。

    V(s) = max_a Q(s,a)
    π(s) = argmax_a Q(s,a)

    参数：
        env: GridWorld 实例
        Q: dict，{(state, action): float}

    返回：
        V: dict，{state: float}
        policy: dict，{state: action_idx}，终点为 -1
    """
    V = {}
    policy = {}
    for s in env.all_states():
        if s == env.goal:
            V[s] = 0.0
            policy[s] = -1
        else:
            best_a = choose_greedy_action(env, Q, s)
            V[s] = Q[(s, best_a)]
            policy[s] = best_a
    return V, policy


if __name__ == '__main__':
    plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'PingFang SC', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 构建 10×10 随机性环境。
    # reward_step 设为小负数，鼓励 agent 学到更短、更稳的到达路径。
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

    # ── 算法 A：MC Exploring Starts ──
    Q_es, policy_es, history_es = mc_exploring_starts(env, n_episodes=N_EPISODES)
    V_es, det_policy_es = q_to_v_and_policy(env, Q_es)

    # ── 算法 B：MC ε-greedy ──
    Q_eg, behavior_policy_eg, final_policy_eg, history_eg, epsilon_history_eg = mc_epsilon_greedy(
        env, n_episodes=N_EPISODES, epsilon_start=0.3, epsilon_end=0.05
    )
    V_eg = {s: 0.0 if s == env.goal else Q_eg[(s, final_policy_eg[s])] for s in env.all_states()}

    # ── 可视化：2行2列 ──
    fig, axes = plt.subplots(2, 2, figsize=(18, 16))

    plot_value_and_policy(env, V_es, det_policy_es,
                          title='MC Exploring Starts — Q值热力图与策略',
                          ax=axes[0, 0])
    plot_value_and_policy(env, V_eg, final_policy_eg,
                          title='MC ε-greedy — 最终确定性策略与Q值热力图',
                          ax=axes[0, 1])

    # 输出 ε 的起止值，帮助观察训练阶段探索率如何随 episode 变化。
    print(
        f"ε-greedy 训练阶段探索率：起始 ε={epsilon_history_eg[0]:.4f}，"
        f"结束 ε={epsilon_history_eg[-1]:.4f}"
    )

    # 收敛曲线：策略变化格子数
    x = [i * 500 for i in range(1, len(history_es) + 1)]
    axes[1, 0].plot(x, history_es, color='steelblue', linewidth=1.5)
    axes[1, 0].set_xlabel('Episode', fontsize=12)
    axes[1, 0].set_ylabel('策略变化格子数', fontsize=12)
    axes[1, 0].set_title('MC Exploring Starts — 收敛曲线', fontsize=13)
    axes[1, 0].grid(True, alpha=0.3)

    x2 = [i * 500 for i in range(1, len(history_eg) + 1)]
    axes[1, 1].plot(x2, history_eg, color='darkorange', linewidth=1.5)
    axes[1, 1].set_xlabel('Episode', fontsize=12)
    axes[1, 1].set_ylabel('策略变化格子数', fontsize=12)
    axes[1, 1].set_title('MC ε-greedy — 收敛曲线', fontsize=13)
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    output_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'outputs', 'Monte-Carlo-Learning')

    os.makedirs(output_dir, exist_ok=True)

    save_path = os.path.join(output_dir, 'mc_result.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"图像已保存至 {save_path}")
    plt.show()
