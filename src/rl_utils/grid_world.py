import random

class GridWorld:
    """
    通用网格世界环境，支持自定义大小、起点、终点、障碍物和折扣因子。

    坐标系：(row, col)，(0,0) 在左上角。

    参数：
        rows: 网格行数，默认 5
        cols: 网格列数，默认 5
        start: 起点坐标，默认 (0, 0)
        goal: 终点坐标，默认 (rows-1, cols-1)
        obstacles: 障碍物坐标集合，默认空集合
        gamma: 折扣因子，默认 0.9
        reward_goal: 到达终点的奖励，默认 +1.0
        reward_obstacle: 试图进入障碍物时的奖励，默认 -1.0
        reward_step: 普通移动的奖励，默认 0.0
        slip_prob: 滑动概率，取值 [0.0, 1.0]，0.0 表示确定性环境，默认 0.0
        obstacle_impassable: 障碍物是否不可穿越，True 时碰到障碍物原地不动，默认 False
    """

    def __init__(
        self,
        rows=5,
        cols=5,
        start=None,
        goal=None,
        obstacles=None,
        gamma=0.9,
        reward_goal=1.0,
        reward_obstacle=-1.0,
        reward_step=0.0,
        slip_prob=0.0,
        obstacle_impassable=False,
    ):
        self.rows = rows
        self.cols = cols
        self.start = start if start is not None else (0, 0)
        self.goal = goal if goal is not None else (rows - 1, cols - 1)
        self.obstacles = set(obstacles) if obstacles is not None else set()
        self.gamma = gamma
        self.reward_goal = reward_goal
        self.reward_obstacle = reward_obstacle
        self.reward_step = reward_step
        assert 0.0 <= slip_prob <= 1.0, f"slip_prob 必须在 [0, 1] 范围内，当前值：{slip_prob}"
        self.slip_prob = slip_prob
        self.obstacle_impassable = obstacle_impassable

        # 动作：上、下、左、右
        self.actions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        self.action_names = ['↑', '↓', '←', '→']
        self.n_actions = 4

    def is_valid(self, row, col):
        """判断坐标是否在网格范围内"""
        return 0 <= row < self.rows and 0 <= col < self.cols

    def step(self, state, action_idx):
        """
        执行动作，返回 (next_state, reward)。
        确定性转移：100% 按预期方向移动。
        碰墙则原地不动，碰障碍物可以穿越但获得惩罚。
        """
        row, col = state
        dr, dc = self.actions[action_idx]
        next_row, next_col = row + dr, col + dc

        # 碰墙：原地不动
        if not self.is_valid(next_row, next_col):
            return state, self.reward_step

        # 到达终点
        if (next_row, next_col) == self.goal:
            return (next_row, next_col), self.reward_goal

        # 碰障碍物：不可穿越时原地不动，可穿越时进入但获得惩罚奖励
        if (next_row, next_col) in self.obstacles:
            if self.obstacle_impassable:
                return state, self.reward_obstacle
            return (next_row, next_col), self.reward_obstacle

        # 普通移动
        return (next_row, next_col), self.reward_step

    def get_transition(self, state, action_idx):
        """
        返回确定性转移结果 (next_state, reward)。
        与 step 等价，但语义上强调这是模型 p(s',r|s,a) 的查询接口，
        供基于模型的算法（值迭代、策略迭代）计算 q 值时使用。
        注意：此方法始终返回确定性转移，不受 `slip_prob` 影响。
        """
        return self.step(state, action_idx)

    def get_transitions(self, state, action_idx):
        """
        返回随机性转移的完整概率分布，供基于模型的算法计算期望 q 值。

        当 slip_prob=0 时退化为确定性转移（单元素列表，概率为 1.0）。

        参数：
            state: 当前状态 (row, col)
            action_idx: 执行的动作索引 (0=↑,1=↓,2=←,3=→)

        返回：
            list of (prob, next_state, reward)，所有可能转移结果及其概率
        """
        # 左偏/右偏动作映射（与 sample_step 保持一致）
        slip_left  = [2, 3, 1, 0]
        slip_right = [3, 2, 0, 1]

        p_intended = 1.0 - self.slip_prob
        p_slip     = self.slip_prob / 2

        outcomes = [
            (p_intended, action_idx),
            (p_slip,     slip_left[action_idx]),
            (p_slip,     slip_right[action_idx]),
        ]

        # 合并概率相同的动作（slip_prob=0 时三项中两项概率为 0）
        result = []
        for prob, a in outcomes:
            if prob == 0.0:
                continue
            next_s, reward = self.step(state, a)
            result.append((prob, next_s, reward))
        return result

    def sample_step(self, state, action_idx):
        """
        随机性转移：按 slip_prob 概率滑向垂直方向。

        转移概率：
            1 - slip_prob：按预期方向移动
            slip_prob / 2：向左偏 90°
            slip_prob / 2：向右偏 90°

        参数：
            state: 当前状态 (row, col)
            action_idx: 执行的动作索引 (0=↑,1=↓,2=←,3=→)

        返回：
            (next_state, reward)，按概率采样的实际转移结果
        """
        # 每个动作对应的左偏/右偏动作索引
        # 上(0)→左偏=左(2),右偏=右(3)
        # 下(1)→左偏=右(3),右偏=左(2)
        # 左(2)→左偏=下(1),右偏=上(0)
        # 右(3)→左偏=上(0),右偏=下(1)
        slip_left  = [2, 3, 1, 0]
        slip_right = [3, 2, 0, 1]

        r = random.random()
        if r < self.slip_prob / 2:
            actual_action = slip_left[action_idx]
        elif r < self.slip_prob:
            actual_action = slip_right[action_idx]
        else:
            actual_action = action_idx

        return self.step(state, actual_action)

    def v_from_policy(self, state, policy_s, V):
        """
        在随机性策略下计算状态 state 的期望值，考虑环境随机性。

        v(s) = Σ_a π(a|s) · Σ_{s',r} p(s',r|s,a) · [r + γ · V(s')]

        参数：
            state: 当前状态 (row, col)
            policy_s: 该状态的动作概率分布，dict {action_idx: prob}
            V: 当前值函数，dict {state: value}

        返回：
            float，期望状态值
        """
        v = 0.0
        for a, pi_prob in policy_s.items():
            if pi_prob == 0.0:
                continue
            # 对每个可能的转移结果求期望（支持随机性环境）
            for trans_prob, next_s, reward in self.get_transitions(state, a):
                v += pi_prob * trans_prob * (reward + self.gamma * V[next_s])
        return v

    def all_states(self):
        """返回所有合法可达状态（包含障碍格，因为障碍物可以穿越）"""
        return [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
        ]
