import os

import numpy as np
import matplotlib.pyplot as plt


def plot_value_and_policy(env, V, policy, title='值函数热力图与最优策略', ax=None):
    """
    在热力图上叠加最优策略箭头。
    障碍物可以穿越（有惩罚），因此也显示其状态值和策略。

    参数：
        env: GridWorld 实例
        V: dict，{state: value}
        policy: dict，{state: action_idx}，-1 表示终点无动作
        title: 图标题
        ax: matplotlib Axes，为 None 时自动创建
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))

    # 构建值函数矩阵（包含障碍物位置的状态值）
    V_grid = np.full((env.rows, env.cols), 0.0)
    for r in range(env.rows):
        for c in range(env.cols):
            V_grid[r, c] = V.get((r, c), 0.0)

    # 热力图
    im = ax.imshow(V_grid, cmap='YlOrRd', aspect='equal',
                   vmin=np.nanmin(V_grid), vmax=np.nanmax(V_grid))
    plt.colorbar(im, ax=ax, label='状态值 V(s)')

    # 障碍物（半透明红色覆盖，表示有惩罚但可通过）
    obstacle_grid = np.zeros((env.rows, env.cols))
    for (r, c) in env.obstacles:
        obstacle_grid[r, c] = 1
    ax.imshow(obstacle_grid, cmap='Reds', alpha=0.3, aspect='equal', vmin=0, vmax=1)

    # 策略箭头（列偏移、行偏移，imshow y 轴向下）
    # 障碍物位置也显示策略箭头
    arrow_dx = {0: 0,    1: 0,    2: -0.3, 3: 0.3}
    arrow_dy = {0: -0.3, 1: 0.3,  2: 0,    3: 0}
    for r in range(env.rows):
        for c in range(env.cols):
            s = (r, c)
            if s == env.goal:
                continue
            raw = policy.get(s, -1)
            # 支持随机性策略 {action: prob} 和确定性策略 int 两种格式
            if isinstance(raw, dict):
                a = max(raw.items(), key=lambda item: item[1])[0]  # 取概率最大的动作
            else:
                a = raw
            if a == -1:
                continue
            # 障碍物位置的箭头用橙色标识
            arrow_color = 'orange' if s in env.obstacles else 'blue'
            ax.annotate('', xy=(c + arrow_dx[a], r + arrow_dy[a]),
                        xytext=(c, r),
                        arrowprops=dict(arrowstyle='->', color=arrow_color, lw=1.5))

    # 标注起点、终点、障碍物
    ax.text(env.start[1], env.start[0], 'S', ha='center', va='center',
            fontsize=14, fontweight='bold', color='green')
    ax.text(env.goal[1], env.goal[0], 'G', ha='center', va='center',
            fontsize=14, fontweight='bold', color='red')
    # 障碍物标记为 'B'（Block），用深红色标识
    for (r, c) in env.obstacles:
        ax.text(c, r, 'B', ha='center', va='center',
                fontsize=12, fontweight='bold', color='darkred')

    # 网格线
    ax.set_xticks(np.arange(-0.5, env.cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, env.rows, 1), minor=True)
    ax.grid(which='minor', color='gray', linewidth=0.5)
    ax.set_xticks(range(env.cols))
    ax.set_yticks(range(env.rows))
    ax.set_xticklabels([f'列{i}' for i in range(env.cols)])
    ax.set_yticklabels([f'行{i}' for i in range(env.rows)])
    ax.set_title(title, fontsize=13)


def plot_convergence(loss_history, theta=None, title='收敛曲线', ax=None):
    """
    绘制迭代次数-Loss 收敛曲线（对数坐标）。

    参数：
        loss_history: list，每次迭代的 loss 值
        theta: 收敛阈值，不为 None 时绘制水平参考线
        title: 图标题
        ax: matplotlib Axes，为 None 时自动创建
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))

    ax.semilogy(range(1, len(loss_history) + 1), loss_history,
                color='steelblue', linewidth=2)
    if theta is not None:
        ax.axhline(y=theta, color='red', linestyle='--', linewidth=1,
                   label=f'收敛阈值 θ={theta}')
        ax.legend()
    ax.set_xlabel('迭代次数', fontsize=12)
    ax.set_ylabel('Loss（max |ΔV|）', fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.grid(True, alpha=0.3)


def visualize(env, V, policy, loss_history, theta=None, save_path=None):
    """
    一次性生成值函数热力图和收敛曲线，并可选保存。

    参数：
        env: GridWorld 实例
        V: dict，{state: value}
        policy: dict，{state: action_idx}
        loss_history: list，每次迭代的 loss 值
        theta: 收敛阈值参考线，默认 None
        save_path: 保存路径，默认 None（不保存）
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    plot_value_and_policy(env, V, policy, ax=axes[0])
    plot_convergence(loss_history, theta=theta, ax=axes[1])
    plt.tight_layout()
    if save_path:
        # 相对路径统一按 src 目录解析，避免从不同工作目录运行脚本时保存失败。
        if not os.path.isabs(save_path):
            src_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            save_path = os.path.join(src_root, save_path)

        # 保存前自动创建目录，避免目标目录不存在时报错。
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"图像已保存至 {save_path}")
    plt.show()
