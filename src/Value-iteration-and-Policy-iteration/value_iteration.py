import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import matplotlib.pyplot as plt
from tqdm import tqdm
from rl_utils import GridWorld, visualize


def value_iteration(env, theta=1e-6):
    """
    值迭代算法。
    基于贝尔曼最优性方程迭代更新状态值函数，收敛时同时提取最优策略。

    参数：
        env: GridWorld 实例
        theta: 收敛阈值，当最大值变化量小于 theta 时停止

    返回：
        V: dict，{state: value}，最优状态值函数
        policy: dict，{state: action_idx}，最优策略（收敛时的 argmax q）
        loss_history: list，每次迭代的 max delta（用于绘制收敛曲线）
    """
    states = env.all_states()
    V = {s: 0.0 for s in states}
    loss_history = []

    # 创建不定长进度条，实时显示迭代次数与当前最大变化量
    pbar = tqdm(desc="值迭代", unit="次", dynamic_ncols=True)

    while True:
        V_new = {}
        policy = {}
        for s in states:
            # 终点状态值固定为 0
            if s == env.goal:
                V_new[s] = 0.0
                policy[s] = -1
                continue

            # 对每个动作计算 q 值，同时记录 argmax
            best_q = float('-inf')
            best_a = 0
            for a in range(env.n_actions):
                # 贝尔曼方程：q(s,a) = Σ p(s'|s,a)·[r + γ·V(s')]（支持随机性环境）
                q = sum(prob * (reward + env.gamma * V[next_s])
                        for prob, next_s, reward in env.get_transitions(s, a))
                if q > best_q:
                    best_q = q
                    best_a = a

            V_new[s] = best_q
            policy[s] = best_a

        # 计算本次迭代的最大变化量（Loss）
        delta = max(abs(V_new[s] - V[s]) for s in states)
        loss_history.append(delta)
        V = V_new

        # 更新进度条：显示当前迭代次数和 delta
        pbar.update(1)
        pbar.set_postfix({"delta": f"{delta:.2e}", "目标": f"{theta:.2e}"})

        # 收敛判断
        if delta < theta:
            break

    pbar.close()
    print(f"值迭代收敛，共迭代 {len(loss_history)} 次")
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
    V, policy, loss_history = value_iteration(env, theta=theta)
    visualize(
        env, V, policy, loss_history,
        theta=theta,
        save_path='Value iteration and Policy iteration/value_iteration_result.png',
    )


