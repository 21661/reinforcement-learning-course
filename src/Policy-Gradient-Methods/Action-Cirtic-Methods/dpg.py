import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import random
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
import torch.optim as optim
import torch.nn.functional as F

from rl_utils import (
    GridWorld,
    OBSTACLES_6X6,
    state_to_feature,
    extract_policy_from_network,
    moving_average,
    DeterministicActor,
    QNetwork
)
from rl_utils.visualize import plot_value_and_policy



# =============================================================================
# DPG (Deterministic Policy Gradient)
# =============================================================================
def dpg(env,
        n_episodes=5000,
        gamma=None,
        actor_lr=1e-3,
        critic_lr=1e-3,
        epsilon=0.3,
        max_steps=3000):
    """DPG (Deterministic Policy Gradient) 算法。

    对应伪代码（参见 pseudocode/DPG.txt）：
        Initialization:
            - 行为策略 b(a|s)（ε-greedy，用于探索）
            - 确定性目标策略 μ(s, θ)
            - 动作值函数 q(s, a, w)

        At time step t in each episode, do:
            1. 按行为策略 b(a|s_t) 生成 a_t，观测 r_{t+1}, s_{t+1}
            2. TD 误差：
               δ_t = r_{t+1} + γ * q(s_{t+1}, μ(s_{t+1},θ_t), w_t) - q(s_t, a_t, w_t)
                                         ↑ 用目标策略的确定性动作自举（非采样）
            3. Critic 更新：
               w_{t+1} = w_t + α_w * δ_t * ∇_w q(s_t, a_t, w_t)
            4. Actor 更新（链式法则）：
               θ_{t+1} = θ_t + α_θ * ∇_θ μ(s_t,θ_t) · ∂q(s_t,a,w_{t+1})/∂a |_{a=μ(s_t)}
               实现：actor_loss = -q_net(feat, actor_net(feat))，直接反向传播穿透 Q 网络

    与 QAC 的核心区别：
        - 策略类型：QAC 是随机策略 π(a|s)，DPG 是确定性策略 μ(s)
        - Actor 更新：QAC 用 log π · Q，DPG 用链式法则 ∂Q/∂a · ∂μ/∂θ，无 log π
        - 探索方式：QAC on-policy 采样探索，DPG off-policy 靠行为策略 b(a|s) 探索
        - Critic 自举：QAC 用采样的 a_{t+1}，DPG 用 μ(s_{t+1}) 确定性动作自举

    参数：
        env: GridWorld 实例
        n_episodes: 训练回合数
        gamma: 折扣因子
        actor_lr: Actor 网络学习率
        critic_lr: Critic 网络学习率
        epsilon: 行为策略探索率（ε-greedy）
        max_steps: 单个 episode 最大步数

    返回：
        actor_net: 训练好的确定性 Actor 网络
        q_net: 训练好的 Q 网络
        final_policy: 确定性策略
        episode_return_history: 每回合累计回报
        policy_change_history: 每 100 回合策略变化格子数
    """
    if gamma is None:
        gamma = env.gamma

    # 设备选择
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    feature_dim = len(state_to_feature(env, env.start))
    n_actions = env.n_actions

    # 初始化网络
    actor_net = DeterministicActor(feature_dim, n_actions).to(device)
    q_net = QNetwork(feature_dim, n_actions).to(device)

    actor_optimizer = optim.Adam(actor_net.parameters(), lr=actor_lr)
    critic_optimizer = optim.Adam(q_net.parameters(), lr=critic_lr)

    states = env.all_states()
    non_goal_states = [s for s in states if s != env.goal]

    # 统计信息
    episode_return_history = []
    policy_change_history = []

    # 初始策略（用于统计策略变化格子数）
    policy = {s: random.randrange(env.n_actions) for s in non_goal_states}
    policy[env.goal] = -1

    pbar = tqdm(range(n_episodes), desc='DPG 训练', unit='episode', dynamic_ncols=True)

    for ep in pbar:
        state = env.start
        episode_return = 0.0

        for step in range(max_steps):
            feat = state_to_feature(env, state)
            feat_tensor = torch.from_numpy(feat).float().unsqueeze(0).to(device)

            # 伪代码第1步：行为策略 b(a|s) = ε-greedy(μ(s,θ)) 生成 a_t
            # 以 ε 概率随机探索，否则执行确定性动作 argmax μ(s,θ)
            if random.random() < epsilon:
                action = random.randrange(n_actions)
            else:
                action = actor_net.get_action(feat_tensor)

            # 与环境交互，观测 r_{t+1}, s_{t+1}
            next_state, reward = env.sample_step(state, action)
            done = (next_state == env.goal)

            episode_return += reward

            # 将执行的动作转为 one-hot，用于 Critic 更新
            # Critic 更新用的是行为策略实际执行的动作 a_t（one-hot）
            action_onehot = F.one_hot(
                torch.tensor([action], dtype=torch.long).to(device),
                num_classes=n_actions
            ).float()

            # 伪代码第2步：计算 TD 误差
            # δ_t = r_{t+1} + γ * q(s_{t+1}, μ(s_{t+1},θ_t), w_t) - q(s_t, a_t, w_t)
            with torch.no_grad():
                if done:
                    td_target = torch.tensor(reward, dtype=torch.float32).to(device)
                else:
                    next_feat = state_to_feature(env, next_state)
                    next_feat_tensor = torch.from_numpy(next_feat).float().unsqueeze(0).to(device)
                    # 用目标策略的确定性软动作自举（区别于 QAC 用采样的 a_{t+1}）
                    mu_next = actor_net(next_feat_tensor)
                    q_next = q_net(next_feat_tensor, mu_next)
                    td_target = reward + gamma * q_next

            q_sa = q_net(feat_tensor, action_onehot)
            td_error = td_target - q_sa

            # 伪代码第3步：Critic 更新
            # w_{t+1} = w_t + α_w * δ_t * ∇_w q(s_t, a_t, w_t)
            critic_loss = td_error ** 2

            critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_optimizer.step()

            # 伪代码第4步：Actor 更新（链式法则）
            # θ_{t+1} = θ_t + α_θ * ∇_θ μ(s_t,θ) · ∂q(s_t,a,w_{t+1})/∂a |_{a=μ(s_t)}
            # 实现：将软动作 μ(s_t,θ) 直接喂入更新后的 q_net，
            #       对 q 值取负后反向传播，梯度自动流经 q_net → actor_net
            mu_curr = actor_net(feat_tensor)           # 软动作，保留梯度
            actor_loss = -q_net(feat_tensor, mu_curr)  # 最大化 Q，取负做梯度下降

            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()

            state = next_state

            if done:
                break

        episode_return_history.append(episode_return)

        # 每 100 回合统计策略变化
        if (ep + 1) % 100 == 0:
            new_policy = extract_policy_from_network(env, actor_net, device)
            changes = sum(1 for s in non_goal_states if new_policy[s] != policy[s])
            policy_change_history.append(changes)
            policy = new_policy

        # 更新进度条
        recent_window = episode_return_history[-100:]
        recent_avg_return = sum(recent_window) / len(recent_window)
        pbar.set_postfix({
            '最近100回合平均回报': f'{recent_avg_return:.2f}',
        })

    pbar.close()

    final_policy = extract_policy_from_network(env, actor_net, device)
    print(f'DPG 训练完成，共 {n_episodes} 个 episode')

    return actor_net, q_net, final_policy, episode_return_history, policy_change_history


# =============================================================================
# 可视化函数
# =============================================================================
def plot_dpg_results(env, actor_net, q_net, final_policy,
                     episode_return_history, policy_change_history,
                     device, save_path=None):
    """绘制 DPG 训练结果图。

    图像布局为 2×2：
        - 左上：最终确定性策略热力图（以 max_a Q(s,a) 近似 V(s)）
        - 右上：每回合累计回报与滑动平均
        - 左下：策略变化格子数（每 100 回合记录一次）
        - 右下：起点状态软动作向量柱状图（μ(s_0,θ) 各分量）
    """
    # 用 max_a Q(s,a) 近似状态值函数，用于热力图可视化
    V = {}
    for state in env.all_states():
        if state == env.goal:
            V[state] = 0.0
        else:
            feat = state_to_feature(env, state)
            feat_tensor = torch.from_numpy(feat).float().unsqueeze(0).to(device)
            with torch.no_grad():
                q_vals = []
                for a in range(env.n_actions):
                    a_vec = F.one_hot(
                        torch.tensor([a], dtype=torch.long).to(device),
                        num_classes=env.n_actions
                    ).float()
                    q_vals.append(q_net(feat_tensor, a_vec).item())
            V[state] = max(q_vals)

    smoothed_returns = moving_average(episode_return_history, window_size=200)

    fig, axes = plt.subplots(2, 2, figsize=(18, 16))

    # 左上：策略热力图
    plot_value_and_policy(
        env, V, final_policy,
        title='DPG —— 最终确定性策略热力图',
        ax=axes[0, 0]
    )

    # 右上：回报曲线
    x = list(range(1, len(episode_return_history) + 1))
    axes[0, 1].plot(x, episode_return_history, color='lightgray', linewidth=1.0, label='每回合回报')
    axes[0, 1].plot(x, smoothed_returns, color='darkorange', linewidth=2.0, label='滑动平均回报')
    axes[0, 1].set_xlabel('Episode', fontsize=12)
    axes[0, 1].set_ylabel('累计回报', fontsize=12)
    axes[0, 1].set_title('DPG —— 训练回报曲线', fontsize=13)
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    # 左下：策略变化格子数
    if policy_change_history:
        x_policy = [i * 100 for i in range(1, len(policy_change_history) + 1)]
        axes[1, 0].plot(x_policy, policy_change_history, color='steelblue', linewidth=1.8)
    axes[1, 0].set_xlabel('Episode', fontsize=12)
    axes[1, 0].set_ylabel('策略变化格子数', fontsize=12)
    axes[1, 0].set_title('DPG —— 策略变化曲线', fontsize=13)
    axes[1, 0].grid(True, alpha=0.3)

    # 右下：起点状态软动作向量（μ(s_0,θ) 各分量，体现确定性偏好程度）
    feat = state_to_feature(env, env.start)
    feat_tensor = torch.from_numpy(feat).float().unsqueeze(0).to(device)
    with torch.no_grad():
        mu = actor_net(feat_tensor)
    mu_np = mu.cpu().numpy().flatten()

    axes[1, 1].bar(env.action_names, mu_np,
                   color=['#5B8FF9', '#61DDAA', '#65789B', '#F6BD16'])
    axes[1, 1].set_xlabel('动作', fontsize=12)
    axes[1, 1].set_ylabel('μ(s_start, θ) 软动作分量', fontsize=12)
    axes[1, 1].set_title('DPG —— 起点状态软动作分布', fontsize=13)
    axes[1, 1].grid(True, axis='y', alpha=0.3)

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'图像已保存至 {save_path}')

    plt.show()


if __name__ == '__main__':
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'PingFang SC', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 构建 6×6 网格环境
    env = GridWorld(
        rows=6, cols=6,
        start=(0, 0), goal=(5, 5),
        obstacles=OBSTACLES_6X6,
        gamma=0.9,
        reward_step=-1,        # 每步有成本，鼓励最短路径
        reward_goal=100,
        reward_obstacle=-10,   # 障碍物惩罚增大到 -10
        slip_prob=0.2,
    )

    # 设备选择
    if torch.backends.mps.is_available():
        device = torch.device('mps')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    # 超参数
    N_EPISODES = 5000
    ACTOR_LR = 3e-4   # 降低学习率，避免震荡
    CRITIC_LR = 1e-3

    print("=" * 60)
    print("开始训练 DPG (Deterministic Policy Gradient)")
    print("=" * 60)

    actor_net, q_net, final_policy, returns, changes = dpg(
        env,
        n_episodes=N_EPISODES,
        gamma=0.9,
        actor_lr=ACTOR_LR,
        critic_lr=CRITIC_LR,
        epsilon=0.3,
        max_steps=3000,
    )

    # 输出路径：统一保存到 outputs 目录
    output_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'outputs', 'Policy-Gradient-Methods')
    os.makedirs(output_dir, exist_ok=True)
    result_path = os.path.join(output_dir, 'dpg_result.png')

    plot_dpg_results(
        env,
        actor_net,
        q_net,
        final_policy,
        returns,
        changes,
        device=device,
        save_path=result_path,
    )
