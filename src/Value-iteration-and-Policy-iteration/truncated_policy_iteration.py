import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import matplotlib.pyplot as plt
from tqdm import tqdm
from rl_utils import GridWorld, visualize


def truncated_policy_iteration(env, j_truncate=10, theta=1e-6):
    """
    截断策略迭代算法（随机性策略表示）。

    与完整策略迭代的区别：策略评估不迭代至收敛，
    而是固定执行 j_truncate 步后直接进行策略改进。

    策略用概率分布 π(a|s) 表示，初始为均匀随机策略。
    每轮外循环包含：
      1. 截断策略评估：最多执行 j_truncate 次值更新
      2. 策略改进：对每个状态取贪心动作，更新为确定性策略

    参数：
        env: GridWorld 实例
        j_truncate: 每轮策略评估的最大迭代步数
        theta: 外层策略收敛判断阈值（策略不再变化时停止）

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

    # 外层：策略改进轮次进度条（不定长）
    outer_pbar = tqdm(desc="截断策略迭代（外层）", unit="轮", dynamic_ncols=True)

    while True:
        # ── 截断策略评估：最多执行 j_truncate 步 ──────────────────────
        for step in tqdm(range(j_truncate), desc="  策略评估", unit="步",
                         dynamic_ncols=True, leave=False):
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

    outer_pbar.close()
    outer_iters = len(loss_history) // j_truncate
    print(f"截断策略迭代收敛，共 {outer_iters} 轮外循环，j_truncate={j_truncate}")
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

    j_truncate = 10
    theta = 1e-6
    V, policy, loss_history = truncated_policy_iteration(env, j_truncate=j_truncate, theta=theta)
    visualize(
        env, V, policy, loss_history,
        theta=theta,
        save_path='Value iteration and Policy iteration/truncated_policy_iteration_result.png',
    )
