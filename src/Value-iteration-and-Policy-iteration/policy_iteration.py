import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import matplotlib.pyplot as plt
from tqdm import tqdm
from rl_utils import GridWorld, visualize


def policy_iteration(env, theta=1e-6):
    """
    策略迭代算法（随机性策略表示）。

    策略用概率分布 π(a|s) 表示，初始为均匀随机策略。
    每轮外循环包含：
      1. 策略评估：在当前策略下迭代更新 V，直到收敛
      2. 策略改进：对每个状态取贪心动作，更新为确定性策略

    参数：
        env: GridWorld 实例
        theta: 策略评估的收敛阈值

    返回：
        V: dict，{state: value}，最优状态值函数
        policy: dict，{state: {action: prob}}，最优随机性策略
        loss_history: list，每次内层评估迭代的 max delta
    """
    states = env.all_states()

    # 初始化均匀随机策略：每个动作概率相等
    policy = {
        s: {a: 1.0 / env.n_actions for a in range(env.n_actions)}
        for s in states
    }
    # 终点策略设为全零（无需动作）
    policy[env.goal] = {a: 0.0 for a in range(env.n_actions)}

    V = {s: 0.0 for s in states}
    loss_history = []

    # 外层：策略改进轮次进度条
    outer_pbar = tqdm(desc="策略迭代（外层）", unit="轮", dynamic_ncols=True)
    # 内层：策略评估迭代进度条
    inner_pbar = tqdm(desc="  策略评估（内层）", unit="次", dynamic_ncols=True, leave=False)

    while True:
        # ── 策略评估：迭代直到收敛 ──────────────────────────────────────
        inner_pbar.reset()
        while True:
            V_new = {}
            for s in states:
                if s == env.goal:
                    V_new[s] = 0.0
                    continue
                # v(s) = Σ_a π(a|s) · [r(s,a) + γ·V(s')]，由环境计算
                V_new[s] = env.v_from_policy(s, policy[s], V)

            delta = max(abs(V_new[s] - V[s]) for s in states)
            loss_history.append(delta)
            V = V_new

            # 更新内层进度条
            inner_pbar.update(1)
            inner_pbar.set_postfix({"delta": f"{delta:.2e}"})

            if delta < theta:
                break

        # ── 策略改进：贪心更新为确定性策略 ────────────────────────────
        policy_stable = True
        new_policy = {}
        for s in states:
            if s == env.goal:
                new_policy[s] = {a: 0.0 for a in range(env.n_actions)}
                continue

            # 计算每个动作的 q(s,a) = Σ p(s'|s,a)·[r + γ·V(s')]（支持随机性环境）
            best_q = float('-inf')
            best_a = 0
            for a in range(env.n_actions):
                q = sum(prob * (reward + env.gamma * V[next_s])
                        for prob, next_s, reward in env.get_transitions(s, a))
                if q > best_q:
                    best_q = q
                    best_a = a

            # 检查策略是否发生变化（旧策略的贪心动作）
            old_best = max(policy[s], key=policy[s].get)
            if old_best != best_a:
                policy_stable = False

            # 新策略：最优动作概率为 1，其余为 0
            new_policy[s] = {a: (1.0 if a == best_a else 0.0) for a in range(env.n_actions)}

        policy = new_policy

        # 更新外层进度条
        outer_pbar.update(1)
        outer_pbar.set_postfix({"状态": "已收敛" if policy_stable else "改进中"})

        # 策略不再变化，收敛
        if policy_stable:
            break

    inner_pbar.close()
    outer_pbar.close()
    print(f"策略迭代收敛，共外循环 {sum(1 for _ in loss_history)} 次内层迭代")
    return V, policy, loss_history


if __name__ == '__main__':
    # 设置中文字体（macOS）
    plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'PingFang SC', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 5x5 标准场景：起点(0,0)，终点(4,4)，三个障碍物
    env = GridWorld(
        rows=5, cols=5,
        start=(0, 0), goal=(4, 4),
        obstacles={(1, 2), (2, 2), (3, 1)},
        gamma=0.9,
        slip_prob=0.2,
    )

    theta = 1e-6
    V, policy, loss_history = policy_iteration(env, theta=theta)
    visualize(
        env, V, policy, loss_history,
        theta=theta,
        save_path='Value iteration and Policy iteration/policy_iteration_result.png',
    )
