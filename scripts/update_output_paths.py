#!/usr/bin/env python3
"""
快速批量更新输出路径脚本
"""

import os
import re
from pathlib import Path

ROOT_DIR = Path('/Users/littz/RL')

# 所有需要更新输出路径的文件
FILES = [
    ('src/Policy-Gradient-Methods/Action-Cirtic-Methods/qac.py', 'Policy-Gradient-Methods'),
    ('src/Policy-Gradient-Methods/Action-Cirtic-Methods/a2c.py', 'Policy-Gradient-Methods'),
    ('src/Policy-Gradient-Methods/Action-Cirtic-Methods/off_policy_actor_critic.py', 'Policy-Gradient-Methods'),
    ('src/Policy-Gradient-Methods/RAINFORCE/reinforce.py', 'Policy-Gradient-Methods'),
    ('src/Value-Function-Approximation/sarsa/sarsa_linear.py', 'Value-Function-Approximation'),
    ('src/Value-Function-Approximation/Q-learning/q_learning_linear.py', 'Value-Function-Approximation'),
    ('src/Value-Function-Approximation/deep-Q-learning/deep_q_learning.py', 'Value-Function-Approximation'),
    ('src/Temporal-Difference Learing/Q-learning/q_learning.py', 'Temporal-Difference-Learning'),
    ('src/Monte-Carlo-Learing/mc_exploring_starts.py', 'Monte-Carlo-Learning'),
    ('src/Value-iteration-and-Policy-iteration/value_iteration.py', 'Value-iteration-and-Policy-iteration'),
    ('src/Value-iteration-and-Policy-iteration/policy_iteration.py', 'Value-iteration-and-Policy-iteration'),
    ('src/Value-iteration-and-Policy-iteration/truncated_policy_iteration.py', 'Value-iteration-and-Policy-iteration'),
]


def update_output_paths(file_path, output_subdir):
    """更新单个文件的输出路径"""
    full_path = ROOT_DIR / file_path

    if not full_path.exists():
        print(f"⚠️  跳过不存在的文件: {file_path}")
        return False

    try:
        with open(full_path, 'r', encoding='utf-8') as f:
            content = f.read()

        original_content = content

        # 模式1: result_path = os.path.join(os.path.dirname(__file__), 'xxx.png')
        pattern1 = r"(\s+)(result_path(?:_\w+)?) = os\.path\.join\(os\.path\.dirname\(__file__\), '([^']+)'\)"

        def replace1(match):
            indent = match.group(1)
            var_name = match.group(2)
            filename = match.group(3)
            return (f"{indent}output_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'outputs', '{output_subdir}')\n"
                   f"{indent}os.makedirs(output_dir, exist_ok=True)\n"
                   f"{indent}{var_name} = os.path.join(output_dir, '{filename}')")

        content = re.sub(pattern1, replace1, content)

        # 模式2: save_path = os.path.join(os.path.dirname(__file__), 'xxx.png')
        pattern2 = r"(\s+)(save_path) = os\.path\.join\(os\.path\.dirname\(__file__\), '([^']+)'\)"

        def replace2(match):
            indent = match.group(1)
            var_name = match.group(2)
            filename = match.group(3)
            # 检查前面是否已经有 output_dir 定义
            if 'output_dir = os.path.join' in content[:match.start()]:
                return f"{indent}{var_name} = os.path.join(output_dir, '{filename}')"
            else:
                return (f"{indent}output_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'outputs', '{output_subdir}')\n"
                       f"{indent}os.makedirs(output_dir, exist_ok=True)\n"
                       f"{indent}{var_name} = os.path.join(output_dir, '{filename}')")

        content = re.sub(pattern2, replace2, content)

        if content != original_content:
            with open(full_path, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"✅ 已更新: {file_path}")
            return True
        else:
            print(f"⏭️  无需更新: {file_path}")
            return False

    except Exception as e:
        print(f"❌ 错误: {file_path} - {e}")
        return False


def main():
    print("=" * 70)
    print("批量更新输出路径到统一的 outputs 目录")
    print("=" * 70)

    updated = 0
    for file_path, output_subdir in FILES:
        if update_output_paths(file_path, output_subdir):
            updated += 1

    print("\n" + "=" * 70)
    print(f"完成！共更新 {updated}/{len(FILES)} 个文件")
    print("=" * 70)


if __name__ == '__main__':
    main()
