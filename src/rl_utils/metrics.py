"""
评估指标和统计工具模块

提供训练过程中常用的评估指标计算函数。
"""


def moving_average(values, window_size=200):
    """计算序列的滑动平均，用于平滑训练回报曲线。

    参数：
        values: 原始数值序列
        window_size: 滑动窗口大小

    返回：
        avg_values: 与原序列等长的滑动平均结果
    """
    if not values:
        return []

    window_size = max(1, min(window_size, len(values)))
    avg_values = []
    running_sum = 0.0

    for i, value in enumerate(values):
        running_sum += value
        if i >= window_size:
            running_sum -= values[i - window_size]
            avg_values.append(running_sum / window_size)
        else:
            avg_values.append(running_sum / (i + 1))

    return avg_values
