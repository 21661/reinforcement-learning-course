#!/usr/bin/env python3
"""
批量重构脚本

自动更新所有算法文件，使用新的工具模块并修改输出路径。
"""

import os
import re
from pathlib import Path

# 项目根目录
ROOT_DIR = Path(__file__).parent.parent

# 需要更新的文件列表
FILES_TO_UPDATE = [
    # Policy Gradient Methods
    'src/Policy-Gradient-Methods/Action-Cirtic-Methods/qac.py',
    'src/Policy-Gradient-Methods/Action-Cirtic-Methods/a2c.py',
    'src/Policy-Gradient-Methods/Action-Cirtic-Methods/off_policy_actor_critic.py',
    'src/Policy-Gradient-Methods/RAINFORCE/reinforce.py',
    # Value Function Approximation
    'src/Value-Function-Approximation/sarsa/sarsa_linear.py',
    'src/Value-Function-Approximation/Q-learning/q_learning_linear.py',
    'src/Value-Function-Approximation/deep-Q-learning/deep_q_learning.py',
    # Temporal Difference Learning
    'src/Temporal-Difference Learing/sarsa/sarsa_basic.py',
    'src/Temporal-Difference Learing/Q-learning/q_learning.py',
]


def update_imports(content, file_path):
    """更新导入语句"""

    # 判断文件类型
    is_policy_gradient = 'Policy-Gradient' in file_path or 'Value-Function-Approximation' in file_path
    is_td_learning = 'Temporal-Difference' in file_path

    # 基础导入（所有文件都需要）
    new_imports = []

    if is_policy_gradient:
        # 策略梯度和函数逼近方法
        new_imports = [
            'from rl_utils import (',
            '    GridWorld,',
            '    state_to_feature,',
            '    extract_policy_from_network,',
            '    moving_average,',
        ]

        # 根据文件添加特定的网络
        if 'dpg.py' in file_path:
            new_imports.extend([
                '    DeterministicActor,',
                '    QNetwork,',
                '    OBSTACLES_6X6',
            ])
        elif 'qac.py' in file_path or 'off_policy' in file_path:
            new_imports.extend([
                '    ActorNetwork,',
                '    QNetwork,',
                '    OBSTACLES_6X6',
            ])
        elif 'a2c.py' in file_path:
            new_imports.extend([
                '    ActorNetwork,',
                '    ValueNetwork,',
                '    OBSTACLES_6X6',
            ])
        elif 'reinforce.py' in file_path:
            new_imports.extend([
                '    ActorNetwork,',
                '    OBSTACLES_6X6',
            ])
        elif 'deep_q_learning.py' in file_path:
            new_imports.extend([
                '    DQN,',
                '    OBSTACLES_10X10',
            ])
        else:
            new_imports.append('    OBSTACLES_10X10')

        new_imports.append(')')

    elif is_td_learning:
        # TD 学习方法
        new_imports = [
            'from rl_utils import (',
            '    GridWorld,',
            '    choose_greedy_action,',
            '    choose_epsilon_greedy_action,',
            '    q_to_v_and_policy,',
            '    moving_average,',
            '    OBSTACLES_10X10',
            ')',
        ]

    return '\n'.join(new_imports)


def remove_duplicate_functions(content):
    """删除重复的函数定义"""

    # 要删除的函数模式
    patterns_to_remove = [
        r'def state_to_feature\(.*?\n(?:.*?\n)*?    return features\n\n',
        r'def moving_average\(.*?\n(?:.*?\n)*?    return avg_values\n\n',
        r'def choose_greedy_action\(.*?\n(?:.*?\n)*?    return .*?\n\n',
        r'def choose_epsilon_greedy_action\(.*?\n(?:.*?\n)*?    return .*?\n\n',
        r'def q_to_v_and_policy\(.*?\n(?:.*?\n)*?    return V, policy\n\n',
        r'def extract_policy_from_network\(.*?\n(?:.*?\n)*?    return policy\n\n',
        r'class ActorNetwork\(nn\.Module\):.*?\n(?:.*?\n)*?        return .*?\n\n\n',
        r'class DeterministicActor\(nn\.Module\):.*?\n(?:.*?\n)*?        return .*?\n\n\n',
        r'class ValueNetwork\(nn\.Module\):.*?\n(?:.*?\n)*?        return .*?\n\n\n',
        r'class QNetwork\(nn\.Module\):.*?\n(?:.*?\n)*?        return .*?\n\n\n',
        r'class DQN\(nn\.Module\):.*?\n(?:.*?\n)*?        return .*?\n\n\n',
        r'OBSTACLES_6X6 = \{[^}]+\}\n\n',
        r'OBSTACLES_10X10 = \{[^}]+\}\n\n',
    ]

    for pattern in patterns_to_remove:
        content = re.sub(pattern, '', content, flags=re.DOTALL)

    return content


def update_output_path(content, file_path):
    """更新输出路径到统一的 outputs 目录"""

    # 确定输出子目录
    if 'Policy-Gradient' in file_path:
        output_subdir = 'Policy-Gradient-Methods'
    elif 'Value-Function-Approximation' in file_path:
        output_subdir = 'Value-Function-Approximation'
    elif 'Temporal-Difference' in file_path:
        output_subdir = 'Temporal-Difference-Learning'
    elif 'Monte-Carlo' in file_path:
        output_subdir = 'Monte-Carlo-Learning'
    elif 'Value-iteration' in file_path:
        output_subdir = 'Value-iteration-and-Policy-iteration'
    else:
        output_subdir = 'Other'

    # 替换输出路径模式
    patterns = [
        (r"result_path = os\.path\.join\(os\.path\.dirname\(__file__\), '([^']+)'\)",
         f"output_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'outputs', '{output_subdir}')\n    os.makedirs(output_dir, exist_ok=True)\n    result_path = os.path.join(output_dir, '\\1')"),
        (r"save_path = os\.path\.join\(os\.path\.dirname\(__file__\), '([^']+)'\)",
         f"output_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'outputs', '{output_subdir}')\n    os.makedirs(output_dir, exist_ok=True)\n    save_path = os.path.join(output_dir, '\\1')"),
    ]

    for pattern, replacement in patterns:
        content = re.sub(pattern, replacement, content)

    return content


def process_file(file_path):
    """处理单个文件"""
    full_path = ROOT_DIR / file_path

    if not full_path.exists():
        print(f"⚠️  文件不存在: {file_path}")
        return False

    print(f"📝 处理文件: {file_path}")

    try:
        with open(full_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # 备份原文件
        backup_path = full_path.with_suffix('.py.bak')
        with open(backup_path, 'w', encoding='utf-8') as f:
            f.write(content)

        # 应用转换
        # content = update_imports(content, str(file_path))
        # content = remove_duplicate_functions(content)
        content = update_output_path(content, str(file_path))

        # 写回文件
        with open(full_path, 'w', encoding='utf-8') as f:
            f.write(content)

        print(f"✅ 完成: {file_path}")
        return True

    except Exception as e:
        print(f"❌ 错误: {file_path} - {e}")
        return False


def main():
    """主函数"""
    print("=" * 60)
    print("开始批量重构算法文件")
    print("=" * 60)

    success_count = 0
    fail_count = 0

    for file_path in FILES_TO_UPDATE:
        if process_file(file_path):
            success_count += 1
        else:
            fail_count += 1

    print("\n" + "=" * 60)
    print(f"重构完成: 成功 {success_count} 个，失败 {fail_count} 个")
    print("=" * 60)


if __name__ == '__main__':
    main()
