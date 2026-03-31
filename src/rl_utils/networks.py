"""
神经网络模块

提供强化学习算法中常用的神经网络结构，包括 Actor、Critic、Q-Network 等。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ActorNetwork(nn.Module):
    """随机策略 Actor 网络 π(a|s,θ)，输出动作概率分布。

    用于策略梯度方法（REINFORCE、QAC、A2C、Off-Policy AC 等）。
    """

    def __init__(self, feature_dim, n_actions, hidden_dim=64):
        """初始化 Actor 网络。

        参数：
            feature_dim: 输入特征维度
            n_actions: 动作空间大小
            hidden_dim: 隐藏层维度
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, x):
        """前向计算动作 logits。

        参数：
            x: 状态特征，形状 (batch, feature_dim)

        返回：
            logits: 动作 logits，形状 (batch, n_actions)
        """
        return self.net(x)

    def get_action_probs(self, x):
        """计算动作概率分布 π(a|s,θ)。

        参数：
            x: 状态特征，形状 (batch, feature_dim)

        返回：
            probs: 动作概率分布，形状 (batch, n_actions)
        """
        return F.softmax(self.forward(x), dim=-1)

    def get_log_prob(self, x, action):
        """计算指定动作的 log π(a|s,θ)。

        参数：
            x: 状态特征，形状 (batch, feature_dim)
            action: 动作索引，形状 (batch,)

        返回：
            log_prob: log 概率，形状 (batch,)
        """
        log_probs = F.log_softmax(self.forward(x), dim=-1)
        return log_probs.gather(1, action.unsqueeze(1)).squeeze(1)

    def get_action(self, x):
        """采样一个动作（用于执行）。

        参数：
            x: 状态特征，形状 (batch, feature_dim)

        返回：
            action: 采样的动作索引
        """
        with torch.no_grad():
            probs = self.get_action_probs(x)
            dist = torch.distributions.Categorical(probs)
            action = dist.sample()
        return int(action.item())


class DeterministicActor(nn.Module):
    """确定性 Actor 网络 μ(s,θ)。

    与随机 Actor 不同，DPG 的 Actor 输出的是一个
    可微分的"软动作"向量（softmax 概率），而非采样概率分布。

    执行时：取 argmax 得到确定性动作。
    更新时：直接将软动作向量输入 Q 网络，通过链式法则反向传播梯度。
    """

    def __init__(self, feature_dim, n_actions, hidden_dim=64):
        """初始化确定性 Actor 网络。

        参数：
            feature_dim: 输入特征维度
            n_actions: 动作空间大小
            hidden_dim: 隐藏层维度
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, x):
        """输出软动作向量 μ(s,θ)，形状 (batch, n_actions)，经过 softmax 可微分。

        参数：
            x: 状态特征，形状 (batch, feature_dim)

        返回：
            soft_action: 软动作向量，形状 (batch, n_actions)
        """
        return F.softmax(self.net(x), dim=-1)

    def get_action(self, x):
        """执行时取 argmax，返回确定性动作索引。

        参数：
            x: 状态特征，形状 (batch, feature_dim)

        返回：
            action: 确定性动作索引
        """
        with torch.no_grad():
            soft_action = self.forward(x)
        return int(torch.argmax(soft_action, dim=-1).item())


class ValueNetwork(nn.Module):
    """状态值函数网络 V(s,w)，输出状态值。

    用于 A2C、REINFORCE with baseline 等算法。
    """

    def __init__(self, feature_dim, hidden_dim=64):
        """初始化 Value 网络。

        参数：
            feature_dim: 输入特征维度
            hidden_dim: 隐藏层维度
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        """前向计算状态值 V(s,w)。

        参数：
            x: 状态特征，形状 (batch, feature_dim)

        返回：
            value: 状态值，形状 (batch,)
        """
        return self.net(x).squeeze(-1)


class QNetwork(nn.Module):
    """动作值函数网络 Q(s,a,w)，输出指定 (状态,动作) 对的动作值。

    输入：状态特征 φ(s) 与动作表示（one-hot 或软动作向量）拼接
    输出：标量 Q(s,a)

    用于 QAC、DPG、DQN 等算法。
    """

    def __init__(self, feature_dim, n_actions, hidden_dim=64):
        """初始化 Q 网络。

        参数：
            feature_dim: 状态特征维度
            n_actions: 动作空间大小
            hidden_dim: 隐藏层维度
        """
        super().__init__()
        self.n_actions = n_actions
        # 输入维度 = 状态特征维度 + 动作表示维度
        self.net = nn.Sequential(
            nn.Linear(feature_dim + n_actions, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state_feat, action_vec):
        """前向计算 Q(s,a,w)。

        参数：
            state_feat: 状态特征，形状 (batch, feature_dim)
            action_vec: 动作表示（one-hot 或软动作向量），形状 (batch, n_actions)

        返回：
            q: 动作值，形状 (batch,)
        """
        x = torch.cat([state_feat, action_vec], dim=-1)
        return self.net(x).squeeze(-1)


class DQN(nn.Module):
    """Deep Q-Network，直接从状态输出所有动作的 Q 值。

    用于 DQN 算法。
    """

    def __init__(self, feature_dim, n_actions, hidden_dim=128):
        """初始化 DQN 网络。

        参数：
            feature_dim: 输入特征维度
            n_actions: 动作空间大小
            hidden_dim: 隐藏层维度
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, x):
        """前向计算所有动作的 Q 值。

        参数：
            x: 状态特征，形状 (batch, feature_dim)

        返回：
            q_values: 所有动作的 Q 值，形状 (batch, n_actions)
        """
        return self.net(x)
