"""
训练适配器模块

将所有强化学习算法封装为统一的生成器接口，
每次训练迭代/回合 yield 进度更新，供 WebSocket 实时推送到前端。
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import random
from collections import defaultdict
from rl_utils import GridWorld


def create_env(config):
    """从前端传来的配置字典创建 GridWorld 环境。

    参数：
        config: dict，包含 rows, cols, start, goal, obstacles, gamma,
                reward_step, reward_goal, reward_obstacle, slip_prob

    返回：
        env: GridWorld 实例
    """
    return GridWorld(
        rows=config['rows'],
        cols=config['cols'],
        start=tuple(config.get('start', (0, 0))),
        goal=tuple(config.get('goal', (config['rows'] - 1, config['cols'] - 1))),
        obstacles=set(tuple(o) for o in config.get('obstacles', [])),
        gamma=config.get('gamma', 0.9),
        reward_step=config.get('reward_step', -1),
        reward_goal=config.get('reward_goal', 100),
        reward_obstacle=config.get('reward_obstacle', -10),
        slip_prob=config.get('slip_prob', 0.0),
        obstacle_impassable=config.get('obstacle_impassable', False),
    )


def _env_config_to_dict(env):
    """将环境对象序列化为 JSON 兼容的字典，传送给前端用于可视化。

    参数：
        env: GridWorld 实例

    返回：
        dict，包含网格配置信息
    """
    return {
        'rows': env.rows,
        'cols': env.cols,
        'start': list(env.start),
        'goal': list(env.goal),
        'obstacles': [list(o) for o in sorted(env.obstacles)],
        'gamma': env.gamma,
        'slip_prob': env.slip_prob,
        'reward_step': env.reward_step,
        'reward_goal': env.reward_goal,
        'reward_obstacle': env.reward_obstacle,
        'obstacle_impassable': env.obstacle_impassable,
    }


def _policy_to_list(env, policy):
    """将策略字典转为前端可用的二维列表格式。

    参数：
        env: GridWorld 实例
        policy: dict，{state: action_idx} 或 {state: {action: prob}}

    返回：
        list of list，形状 (rows, cols)，每个元素为 action_idx（-1 表示终点无动作）
    """
    grid = []
    for r in range(env.rows):
        row = []
        for c in range(env.cols):
            s = (r, c)
            raw = policy.get(s, -1)
            if isinstance(raw, dict):
                row.append(max(raw.items(), key=lambda x: x[1])[0])
            else:
                row.append(raw)
        grid.append(row)
    return grid


def _values_to_list(env, V):
    """将值函数字典转为前端可用的二维列表格式。

    参数：
        env: GridWorld 实例
        V: dict，{state: float}

    返回：
        list of list，形状 (rows, cols)
    """
    grid = []
    for r in range(env.rows):
        row = []
        for c in range(env.cols):
            row.append(round(V.get((r, c), 0.0), 2))
        grid.append(row)
    return grid


def _make_policy_msg(env, policy, V):
    """生成策略更新的 WebSocket 消息体。

    参数：
        env: GridWorld 实例
        policy: dict
        V: dict

    返回：
        dict，消息体
    """
    return {
        'type': 'policy_update',
        'policy': _policy_to_list(env, policy),
        'values': _values_to_list(env, V),
    }


def run_algorithm(algorithm, config, hyperparams):
    """统一的算法执行入口，返回生成器，每次 yield 一条进度消息。

    消息类型：
        {'type': 'config', 'env': {...}}           — 首次推送环境配置
        {'type': 'progress', 'iteration': ..., 'loss': ..., 'loss_history': [...]}  — 迭代进度
        {'type': 'episode_progress', 'episode': ..., 'return': ..., 'avg_return': ...}  — 回合进度
        {'type': 'policy_update', 'policy': [...], 'values': [...]}  — 策略快照
        {'type': 'complete', 'policy': [...], 'values': [...], 'returns': [...], ...}  — 训练完成

    参数：
        algorithm: 算法名称字符串
        config: 环境配置 dict
        hyperparams: 超参数 dict
    """
    env = create_env(config)

    # 先推送环境配置给前端
    yield {'type': 'config', 'env': _env_config_to_dict(env)}

    if algorithm == 'value_iteration':
        yield from _value_iteration(env, hyperparams)
    elif algorithm == 'policy_iteration':
        yield from _policy_iteration(env, hyperparams)
    elif algorithm == 'truncated_policy_iteration':
        yield from _truncated_policy_iteration(env, hyperparams)
    elif algorithm == 'sarsa':
        yield from _sarsa(env, hyperparams)
    elif algorithm == 'q_learning':
        yield from _q_learning(env, hyperparams)
    elif algorithm == 'mc_exploring_starts':
        yield from _mc_exploring_starts(env, hyperparams)
    else:
        yield {'type': 'error', 'message': f'未知算法: {algorithm}'}


# =============================================
# 辅助函数（贪心选择、Q 表提取策略/值函数）
# =============================================

def _choose_greedy(env, Q, state):
    """贪心动作选择，对并列最优动作随机打破平局。"""
    q_values = [Q[(state, a)] for a in range(env.n_actions)]
    best_val = max(q_values)
    best = [a for a, q in enumerate(q_values) if abs(q - best_val) < 1e-10]
    return random.choice(best)


def _q_to_policy_and_v(env, Q):
    """从 Q 表中提取确定性策略和状态值函数。"""
    policy = {}
    V = {}
    for s in env.all_states():
        if s == env.goal:
            policy[s] = -1
            V[s] = 0.0
        else:
            a = _choose_greedy(env, Q, s)
            policy[s] = a
            V[s] = Q[(s, a)]
    return policy, V


# =============================================
# 基于模型的算法（值迭代 / 策略迭代 / 截断策略迭代）
# =============================================

def _value_iteration(env, hp):
    """值迭代训练（生成器版本）。

    超参数：
        theta: 收敛阈值，默认 1e-6
        max_iterations: 最大迭代次数，默认 10000
        report_every: 每多少次迭代推送策略更新，默认 10
    """
    theta = hp.get('theta', 1e-6)
    max_iter = hp.get('max_iterations', 10000)
    report_every = hp.get('report_every', 10)

    states = env.all_states()
    V = {s: 0.0 for s in states}
    loss_history = []

    for it in range(1, max_iter + 1):
        V_new = {}
        policy = {}
        for s in states:
            if s == env.goal:
                V_new[s] = 0.0
                policy[s] = -1
                continue
            best_q = float('-inf')
            best_a = 0
            for a in range(env.n_actions):
                q = sum(prob * (reward + env.gamma * V[next_s])
                        for prob, next_s, reward in env.get_transitions(s, a))
                if q > best_q:
                    best_q = q
                    best_a = a
            V_new[s] = best_q
            policy[s] = best_a

        delta = max(abs(V_new[s] - V[s]) for s in states)
        loss_history.append(delta)
        V = V_new

        # 定期推送策略快照
        if it % report_every == 0 or delta < theta:
            msg = {
                'type': 'progress',
                'iteration': it,
                'loss': delta,
                'loss_history': loss_history[-1000:],  # 最近 1000 个
            }
            msg.update(_make_policy_msg(env, policy, V))
            yield msg

        if delta < theta:
            break

    yield {
        'type': 'complete',
        'policy': _policy_to_list(env, policy),
        'values': _values_to_list(env, V),
        'iterations': len(loss_history),
        'loss_history': loss_history,
    }


def _policy_iteration(env, hp):
    """策略迭代训练（生成器版本）。

    超参数：
        eval_theta: 策略评估收敛阈值，默认 1e-6
        eval_max_iter: 策略评估最大迭代次数，默认 5000
        max_iterations: 策略改进最大轮次，默认 200
        report_every: 每多少次策略改进推送更新，默认 1
    """
    eval_theta = hp.get('eval_theta', 1e-6)
    eval_max_iter = hp.get('eval_max_iterations', 5000)
    max_iter = hp.get('max_iterations', 200)
    report_every = hp.get('report_every', 1)

    states = env.all_states()
    non_goal = [s for s in states if s != env.goal]

    # 随机初始化策略
    policy = {}
    for s in states:
        if s == env.goal:
            policy[s] = -1
        else:
            policy[s] = random.randrange(env.n_actions)

    V = {s: 0.0 for s in states}

    for pi_it in range(1, max_iter + 1):
        # 策略评估
        for _ in range(eval_max_iter):
            delta = 0.0
            V_new = {}
            for s in states:
                if s == env.goal:
                    V_new[s] = 0.0
                    continue
                a = policy[s]
                v = sum(prob * (reward + env.gamma * V[next_s])
                        for prob, next_s, reward in env.get_transitions(s, a))
                V_new[s] = v
                delta = max(delta, abs(v - V[s]))
            V = V_new
            if delta < eval_theta:
                break

        # 策略改进
        stable = True
        for s in non_goal:
            old_a = policy[s]
            best_q = float('-inf')
            best_a = 0
            for a in range(env.n_actions):
                q = sum(prob * (reward + env.gamma * V[next_s])
                        for prob, next_s, reward in env.get_transitions(s, a))
                if q > best_q:
                    best_q = q
                    best_a = a
            policy[s] = best_a
            if best_a != old_a:
                stable = False

        if pi_it % report_every == 0 or stable:
            yield {
                'type': 'progress',
                'iteration': pi_it,
                'loss': delta,
                'loss_history': [delta],
                'policy': _policy_to_list(env, policy),
                'values': _values_to_list(env, V),
            }

        if stable:
            break

    yield {
        'type': 'complete',
        'policy': _policy_to_list(env, policy),
        'values': _values_to_list(env, V),
        'iterations': pi_it,
        'loss_history': [],
    }


def _truncated_policy_iteration(env, hp):
    """截断策略迭代训练（生成器版本）。

    超参数：
        eval_steps: 策略评估迭代步数 k，默认 5
        max_iterations: 最大策略改进轮次，默认 200
        report_every: 推送间隔，默认 1
    """
    eval_steps = hp.get('eval_steps', 5)
    max_iter = hp.get('max_iterations', 200)
    report_every = hp.get('report_every', 1)

    states = env.all_states()
    non_goal = [s for s in states if s != env.goal]

    policy = {}
    for s in states:
        if s == env.goal:
            policy[s] = -1
        else:
            policy[s] = random.randrange(env.n_actions)

    V = {s: 0.0 for s in states}

    for pi_it in range(1, max_iter + 1):
        # 截断策略评估：只迭代 k 次
        for _ in range(eval_steps):
            for s in states:
                if s == env.goal:
                    V[s] = 0.0
                    continue
                a = policy[s]
                V[s] = sum(prob * (reward + env.gamma * V[next_s])
                           for prob, next_s, reward in env.get_transitions(s, a))

        # 策略改进
        stable = True
        for s in non_goal:
            old_a = policy[s]
            best_q = float('-inf')
            best_a = 0
            for a in range(env.n_actions):
                q = sum(prob * (reward + env.gamma * V[next_s])
                        for prob, next_s, reward in env.get_transitions(s, a))
                if q > best_q:
                    best_q = q
                    best_a = a
            policy[s] = best_a
            if best_a != old_a:
                stable = False

        if pi_it % report_every == 0 or stable:
            yield {
                'type': 'progress',
                'iteration': pi_it,
                'loss': 0.0,
                'loss_history': [],
                'policy': _policy_to_list(env, policy),
                'values': _values_to_list(env, V),
            }

        if stable:
            break

    yield {
        'type': 'complete',
        'policy': _policy_to_list(env, policy),
        'values': _values_to_list(env, V),
        'iterations': pi_it,
        'loss_history': [],
    }


# =============================================
# 蒙特卡洛方法（MC Exploring Starts）
# =============================================

OPTIMISTIC_Q_INIT = 200.0  # 乐观初始 Q 值


def _mc_exploring_starts(env, hp):
    """MC Exploring Starts 训练（生成器版本）。

    超参数：
        n_episodes: 回合数，默认 50000
        max_steps: 单回合最大步数，默认 3000
        report_every: 推送间隔，默认 500
    """
    n_episodes = hp.get('n_episodes', 50000)
    max_steps = hp.get('max_steps', 3000)
    report_every = hp.get('report_every', 500)
    gamma = env.gamma

    states = env.all_states()
    non_goal = [s for s in states if s != env.goal]

    Q = defaultdict(float)
    returns_sum = defaultdict(float)
    returns_count = defaultdict(int)
    policy = {s: random.randrange(env.n_actions) for s in non_goal}
    policy[env.goal] = -1

    episode_returns = []
    recent_returns = []

    for ep in range(1, n_episodes + 1):
        s0 = random.choice(non_goal)
        a0 = random.randrange(env.n_actions)

        # 生成 episode（first-visit）
        episode = []
        state, action = s0, a0
        for _ in range(max_steps):
            next_state, reward = env.sample_step(state, action)
            episode.append((state, action, reward))
            if next_state == env.goal:
                break
            state = next_state
            action = policy[state]

        # 反向计算回报
        G = 0.0
        first_visit = {}
        for t in range(len(episode) - 1, -1, -1):
            s_t, a_t, r_t = episode[t]
            G = gamma * G + r_t
            first_visit[(s_t, a_t)] = G

        # 更新 Q 和策略
        for (s_t, a_t), G_val in first_visit.items():
            returns_sum[(s_t, a_t)] += G_val
            returns_count[(s_t, a_t)] += 1
            Q[(s_t, a_t)] = returns_sum[(s_t, a_t)] / returns_count[(s_t, a_t)]
            if s_t != env.goal:
                policy[s_t] = _choose_greedy(env, Q, s_t)

        total_return = sum(r for _, _, r in episode)
        episode_returns.append(total_return)
        recent_returns.append(total_return)
        if len(recent_returns) > report_every:
            recent_returns.pop(0)

        if ep % report_every == 0:
            avg_ret = sum(recent_returns) / len(recent_returns)
            p, V = _q_to_policy_and_v(env, Q)
            msg = {
                'type': 'episode_progress',
                'episode': ep,
                'return': avg_ret,
                'avg_return': avg_ret,
                'returns': episode_returns[-1000:],
            }
            msg.update({'policy': _policy_to_list(env, p), 'values': _values_to_list(env, V)})
            yield msg

    final_p, final_V = _q_to_policy_and_v(env, Q)
    yield {
        'type': 'complete',
        'policy': _policy_to_list(env, final_p),
        'values': _values_to_list(env, final_V),
        'returns': episode_returns,
        'episodes': n_episodes,
    }


# =============================================
# 时序差分学习（Sarsa / Q-Learning）
# =============================================

def _sarsa(env, hp):
    """Sarsa 训练（生成器版本）。

    超参数：
        n_episodes: 回合数，默认 5000
        alpha: 学习率，默认 0.1
        epsilon: 探索率，默认 0.1
        max_steps: 单回合最大步数，默认 3000
        report_every: 推送间隔，默认 100
    """
    n_episodes = hp.get('n_episodes', 5000)
    alpha = hp.get('alpha', 0.1)
    epsilon = hp.get('epsilon', 0.1)
    max_steps = hp.get('max_steps', 3000)
    report_every = hp.get('report_every', 100)
    gamma = env.gamma

    Q = defaultdict(lambda: OPTIMISTIC_Q_INIT)
    episode_returns = []

    for ep in range(1, n_episodes + 1):
        state = env.start
        # ε-greedy 选择初始动作
        if random.random() < epsilon:
            action = random.randrange(env.n_actions)
        else:
            action = _choose_greedy(env, Q, state)

        ep_return = 0.0
        for _ in range(max_steps):
            next_state, reward = env.sample_step(state, action)
            ep_return += reward

            if next_state == env.goal:
                td_target = reward
                Q[(state, action)] += alpha * (td_target - Q[(state, action)])
                break

            # Sarsa: 在下一步用 ε-greedy 选择 a'
            if random.random() < epsilon:
                next_action = random.randrange(env.n_actions)
            else:
                next_action = _choose_greedy(env, Q, next_state)

            td_target = reward + gamma * Q[(next_state, next_action)]
            Q[(state, action)] += alpha * (td_target - Q[(state, action)])

            state = next_state
            action = next_action

        episode_returns.append(ep_return)

        if ep % report_every == 0:
            window = episode_returns[-min(100, len(episode_returns)):]
            avg = sum(window) / len(window)
            p, V = _q_to_policy_and_v(env, Q)
            msg = {
                'type': 'episode_progress',
                'episode': ep,
                'return': ep_return,
                'avg_return': avg,
                'returns': episode_returns[-1000:],
            }
            msg.update({'policy': _policy_to_list(env, p), 'values': _values_to_list(env, V)})
            yield msg

    final_p, final_V = _q_to_policy_and_v(env, Q)
    yield {
        'type': 'complete',
        'policy': _policy_to_list(env, final_p),
        'values': _values_to_list(env, final_V),
        'returns': episode_returns,
        'episodes': n_episodes,
    }


def _q_learning(env, hp):
    """Q-Learning 训练（生成器版本）。

    超参数：
        n_episodes: 回合数，默认 5000
        alpha: 学习率，默认 0.1
        epsilon: 探索率，默认 0.1
        max_steps: 单回合最大步数，默认 3000
        report_every: 推送间隔，默认 100
    """
    n_episodes = hp.get('n_episodes', 5000)
    alpha = hp.get('alpha', 0.1)
    epsilon = hp.get('epsilon', 0.1)
    max_steps = hp.get('max_steps', 3000)
    report_every = hp.get('report_every', 100)
    gamma = env.gamma

    Q = defaultdict(lambda: OPTIMISTIC_Q_INIT)
    episode_returns = []

    for ep in range(1, n_episodes + 1):
        state = env.start
        ep_return = 0.0

        for _ in range(max_steps):
            # ε-greedy 行为策略
            if random.random() < epsilon:
                action = random.randrange(env.n_actions)
            else:
                action = _choose_greedy(env, Q, state)

            next_state, reward = env.sample_step(state, action)
            ep_return += reward

            # Q-Learning: max_a' Q(s', a') 贪心目标
            if next_state == env.goal:
                td_target = reward
            else:
                td_target = reward + gamma * max(Q[(next_state, a)] for a in range(env.n_actions))

            Q[(state, action)] += alpha * (td_target - Q[(state, action)])
            state = next_state

            if state == env.goal:
                break

        episode_returns.append(ep_return)

        if ep % report_every == 0:
            window = episode_returns[-min(100, len(episode_returns)):]
            avg = sum(window) / len(window)
            p, V = _q_to_policy_and_v(env, Q)
            msg = {
                'type': 'episode_progress',
                'episode': ep,
                'return': ep_return,
                'avg_return': avg,
                'returns': episode_returns[-1000:],
            }
            msg.update({'policy': _policy_to_list(env, p), 'values': _values_to_list(env, V)})
            yield msg

    final_p, final_V = _q_to_policy_and_v(env, Q)
    yield {
        'type': 'complete',
        'policy': _policy_to_list(env, final_p),
        'values': _values_to_list(env, final_V),
        'returns': episode_returns,
        'episodes': n_episodes,
    }
