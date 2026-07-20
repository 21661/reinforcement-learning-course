/** 强化学习训练平台 —— 类型定义 */

/** 网格世界环境配置 */
export interface EnvConfig {
  rows: number;
  cols: number;
  start: [number, number];
  goal: [number, number];
  obstacles: [number, number][];
  gamma: number;
  reward_step: number;
  reward_goal: number;
  reward_obstacle: number;
  slip_prob: number;
  obstacle_impassable: boolean;
}

/** 算法元信息 */
export interface AlgorithmInfo {
  id: string;
  name: string;
  category: 'model_based' | 'monte_carlo' | 'td_learning';
  description: string;
  hyperparams: Record<string, HyperParamDef>;
}

/** 超参数定义 */
export interface HyperParamDef {
  label: string;
  default: number;
  type: 'int' | 'float';
}

/** 训练进度消息 */
export interface ProgressMessage {
  type: 'progress' | 'episode_progress';
  iteration?: number;
  episode?: number;
  loss?: number;
  return?: number;
  avg_return?: number;
  returns?: number[];
  loss_history?: number[];
  policy?: number[][];
  values?: number[][];
}

/** 配置消息 */
export interface ConfigMessage {
  type: 'config';
  env: EnvConfig;
}

/** 策略更新消息 */
export interface PolicyMessage {
  type: 'policy_update';
  policy: number[][];
  values: number[][];
}

/** 训练完成消息 */
export interface CompleteMessage {
  type: 'complete';
  policy: number[][];
  values: number[][];
  iterations?: number;
  episodes?: number;
  returns?: number[];
  loss_history?: number[];
}

/** 错误消息 */
export interface ErrorMessage {
  type: 'error';
  message: string;
}

/** 停止消息 */
export interface StoppedMessage {
  type: 'stopped';
  message: string;
}

/** WebSocket 联合消息类型 */
export type WSMessage =
  | ConfigMessage
  | ProgressMessage
  | PolicyMessage
  | CompleteMessage
  | ErrorMessage
  | StoppedMessage;

/** 训练状态 */
export type TrainingStatus = 'idle' | 'configuring' | 'running' | 'completed' | 'error';

/** 动作方向映射 */
export const ACTION_ARROWS = ['↑', '↓', '←', '→'];
export const ACTION_COLORS = ['#5B8FF9', '#61DDAA', '#65789B', '#F6BD16'];
