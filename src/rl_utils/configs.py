"""
环境配置模块

提供预定义的网格环境配置，包括不同大小的障碍物布局。
"""

# 6×6 网格的障碍物坐标
# 设计两道横向障碍墙 + 侧翼障碍点，形成双重迂回迷宫：
#   第一道墙 (1,1)-(1,3)：迫使智能体从左侧(列0)或右侧(列4-5)绕行
#   附加点 (2,4)：封堵右侧的捷径，使路径选择更具挑战性
OBSTACLES_6X6 = {
    (1, 1), (1, 2), (1, 3),  # 第一道横向障碍墙
    (2, 4),                   # 右侧附加障碍点
}

# 10×10 网格障碍物坐标
# 设计复杂的迷宫结构，包含多条通道和死胡同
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

# 5×5 网格障碍物坐标（简单场景）
OBSTACLES_5X5 = {
    (1, 1), (1, 2),
    (2, 2), (3, 2),
}


def get_default_env_config(grid_size='6x6'):
    """获取默认的环境配置。

    参数：
        grid_size: 网格大小，可选 '5x5', '6x6', '10x10'

    返回：
        config: dict，包含环境参数
    """
    configs = {
        '5x5': {
            'rows': 5,
            'cols': 5,
            'start': (0, 0),
            'goal': (4, 4),
            'obstacles': OBSTACLES_5X5,
            'gamma': 0.9,
            'reward_step': -1,
            'reward_goal': 100,
            'reward_obstacle': -10,
            'slip_prob': 0.2,
        },
        '6x6': {
            'rows': 6,
            'cols': 6,
            'start': (0, 0),
            'goal': (5, 5),
            'obstacles': OBSTACLES_6X6,
            'gamma': 0.9,
            'reward_step': -1,
            'reward_goal': 100,
            'reward_obstacle': -10,
            'slip_prob': 0.2,
        },
        '10x10': {
            'rows': 10,
            'cols': 10,
            'start': (0, 0),
            'goal': (9, 9),
            'obstacles': OBSTACLES_10X10,
            'gamma': 0.95,
            'reward_step': 0,
            'reward_goal': 100,
            'reward_obstacle': -10,
            'slip_prob': 0.2,
        },
    }

    if grid_size not in configs:
        raise ValueError(f"不支持的网格大小: {grid_size}，可选: {list(configs.keys())}")

    return configs[grid_size]
