"""
特征工程模块

提供将网格状态映射为特征向量的函数，用于函数逼近和深度学习算法。
"""

import numpy as np


def state_to_feature(env, state):
    """将网格状态映射为特征向量 φ(s)。

    特征维度：rows + cols + 8 维
        - row 的 one-hot 编码（rows 维）
        - col 的 one-hot 编码（cols 维）
        - 到目标的归一化曼哈顿距离（1 维）
        - 到最近障碍物的归一化距离（1 维）
        - 四个方向是否有障碍物（4 维，0/1 标志）
        - 到目标的方向向量（2 维，归一化）

    参数：
        env: GridWorld 实例
        state: 状态坐标 (row, col)

    返回：
        features: numpy 数组，形状 (feature_dim,)
    """
    r, c = state
    gr, gc = env.goal

    # 1. row 和 col 的 one-hot 编码
    row_onehot = np.zeros(env.rows, dtype=np.float32)
    row_onehot[r] = 1.0
    col_onehot = np.zeros(env.cols, dtype=np.float32)
    col_onehot[c] = 1.0

    # 2. 到目标的归一化曼哈顿距离
    max_manhattan = (env.rows - 1) + (env.cols - 1)
    if max_manhattan > 0:
        dist_to_goal = (abs(r - gr) + abs(c - gc)) / max_manhattan
    else:
        dist_to_goal = 0.0

    # 3. 到最近障碍物的归一化距离
    if env.obstacles:
        min_obs_dist = min(abs(r - or_) + abs(c - oc) for or_, oc in env.obstacles)
        dist_to_obstacle = min_obs_dist / max_manhattan if max_manhattan > 0 else 0.0
    else:
        dist_to_obstacle = 1.0  # 没有障碍物时设为最大值

    # 4. 四个方向是否有障碍物（上、下、左、右）
    obstacle_flags = np.zeros(4, dtype=np.float32)
    for i, (dr, dc) in enumerate(env.actions):
        nr, nc = r + dr, c + dc
        if env.is_valid(nr, nc) and (nr, nc) in env.obstacles:
            obstacle_flags[i] = 1.0

    # 5. 到目标的方向向量（归一化）
    dir_to_goal = np.array([gr - r, gc - c], dtype=np.float32)
    norm = np.linalg.norm(dir_to_goal)
    if norm > 0:
        dir_to_goal = dir_to_goal / norm

    # 拼接所有特征
    features = np.concatenate([
        row_onehot,
        col_onehot,
        [dist_to_goal],
        [dist_to_obstacle],
        obstacle_flags,
        dir_to_goal
    ])

    return features
