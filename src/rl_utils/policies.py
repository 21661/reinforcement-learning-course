"""
策略选择模块

提供各种策略选择函数，包括贪心策略、ε-greedy 策略等。
"""

import random
import numpy as np


def choose_greedy_action(env, Q, state):
    """在给定状态上按贪心原则选择动作。

    当多个动作的 Q 值并列最大时，随机打破平局，
    避免策略长期偏向固定方向。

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

    以 epsilon 的概率随机探索，
    以 1-epsilon 的概率选择当前贪心动作。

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
    """从最终 Q(s,a) 中提取状态值函数 V(s) 和确定性策略 π(s)。

    对每个非终点状态，取最大 Q 值对应动作作为最终策略动作，
    并将该最大 Q 值作为状态值函数的近似值。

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


def extract_policy_from_network(env, actor_net, device):
    """从神经网络 Actor 中提取策略。

    参数：
        env: GridWorld 实例
        actor_net: Actor 网络（需要有 get_action 方法）
        device: torch 设备

    返回：
        policy: dict，{state: action_idx}，终点动作记为 -1
    """
    import torch
    from .features import state_to_feature

    policy = {}

    for state in env.all_states():
        if state == env.goal:
            policy[state] = -1
            continue

        feat = state_to_feature(env, state)
        feat_tensor = torch.from_numpy(feat).float().unsqueeze(0).to(device)
        policy[state] = actor_net.get_action(feat_tensor)

    return policy
