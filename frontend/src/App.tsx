import { useState, useCallback, useRef } from 'react';
import type { EnvConfig, WSMessage } from './types';
import { useWebSocket } from './hooks/useWebSocket';
import ConfigPanel from './components/ConfigPanel';
import GridWorldView from './components/GridWorldView';
import TrainingDashboard from './components/TrainingDashboard';

/** 默认环境配置 */
const DEFAULT_ENV: EnvConfig = {
  rows: 6,
  cols: 6,
  start: [0, 0],
  goal: [5, 5],
  obstacles: [],
  gamma: 0.9,
  reward_step: -1,
  reward_goal: 100,
  reward_obstacle: -10,
  slip_prob: 0.2,
  obstacle_impassable: false,
};

/** BFS 路径验证：检查从起点到终点是否存在不经过障碍物的路径 */
function hasValidPath(
  rows: number,
  cols: number,
  obstacles: [number, number][],
  start: [number, number],
  goal: [number, number],
): boolean {
  const obsSet = new Set(obstacles.map(([r, c]) => `${r},${c}`));
  if (obsSet.has(`${start[0]},${start[1]}`) || obsSet.has(`${goal[0]},${goal[1]}`)) {
    return false;
  }

  const visited = new Set<string>();
  const queue: [number, number][] = [start];
  visited.add(`${start[0]},${start[1]}`);
  const dirs = [[-1, 0], [1, 0], [0, -1], [0, 1]];

  while (queue.length > 0) {
    const [r, c] = queue.shift()!;
    if (r === goal[0] && c === goal[1]) return true;

    for (const [dr, dc] of dirs) {
      const nr = r + dr;
      const nc = c + dc;
      const key = `${nr},${nc}`;
      if (
        nr >= 0 && nr < rows &&
        nc >= 0 && nc < cols &&
        !visited.has(key) &&
        !obsSet.has(key)
      ) {
        visited.add(key);
        queue.push([nr, nc]);
      }
    }
  }
  return false;
}

/** 强化学习在线训练平台主页面 */
export default function App() {
  const { status, error, startTraining, stopTraining, disconnect } = useWebSocket();

  // 环境配置
  const [envConfig, setEnvConfig] = useState<EnvConfig>(DEFAULT_ENV);
  // 选中的算法
  const [algorithm, setAlgorithm] = useState('sarsa');
  // 超参数
  const [hyperparams, setHyperparams] = useState<Record<string, number>>({});
  // 后端返回的实际环境信息
  const [envInfo, setEnvInfo] = useState<EnvConfig | null>(null);
  // 当前策略和值函数
  const [policy, setPolicy] = useState<number[][] | undefined>();
  const [values, setValues] = useState<number[][] | undefined>();
  // 训练回报数据
  const [returns, setReturns] = useState<{ episode: number; return: number; avgReturn: number }[]>([]);
  // 损失历史（模型方法）
  const [lossHistory, setLossHistory] = useState<number[]>([]);
  // 当前步数
  const [currentStep, setCurrentStep] = useState(0);
  // 配置保存状态
  const [isConfigSaved, setIsConfigSaved] = useState(false);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [editMode, setEditMode] = useState<'obstacle' | 'start' | 'goal'>('obstacle');

  const totalStepsRef = useRef(0);

  const isRunning = status === 'running';
  const isModelBased = ['value_iteration', 'policy_iteration', 'truncated_policy_iteration'].includes(algorithm);

  /** 处理 WebSocket 消息 */
  const handleMessage = useCallback((msg: WSMessage) => {
    switch (msg.type) {
      case 'config': {
        setEnvInfo(msg.env);
        break;
      }
      case 'progress': {
        setCurrentStep(msg.iteration || 0);
        if (msg.loss_history) setLossHistory(msg.loss_history);
        if (msg.policy) setPolicy(msg.policy);
        if (msg.values) setValues(msg.values);
        break;
      }
      case 'episode_progress': {
        const ep = msg.episode || 0;
        setCurrentStep(ep);
        setReturns((prev) => {
          const next = [
            ...prev,
            {
              episode: ep,
              return: msg.return || 0,
              avgReturn: msg.avg_return || 0,
            },
          ];
          if (next.length > 200) return next.slice(-200);
          return next;
        });
        if (msg.policy) setPolicy(msg.policy);
        if (msg.values) setValues(msg.values);
        break;
      }
      case 'complete': {
        setPolicy(msg.policy);
        setValues(msg.values);
        if (msg.returns) {
          setReturns(
            msg.returns.map((r, i) => ({
              episode: i + 1,
              return: r,
              avgReturn: r,
            }))
          );
        }
        if (msg.loss_history) setLossHistory(msg.loss_history);
        break;
      }
      case 'error': {
        console.error('训练错误:', msg.message);
        break;
      }
    }
  }, []);

  /** 开始训练 */
  const handleStart = useCallback(() => {
    if (!isConfigSaved) return;

    // 重置状态
    setReturns([]);
    setLossHistory([]);
    setCurrentStep(0);
    setPolicy(undefined);
    setValues(undefined);
    setEnvInfo(null);
    setValidationError(null);

    totalStepsRef.current =
      hyperparams['n_episodes'] ||
      hyperparams['max_iterations'] ||
      0;

    startTraining(algorithm, envConfig as unknown as Record<string, unknown>, hyperparams, handleMessage);
  }, [isConfigSaved, algorithm, envConfig, hyperparams, startTraining, handleMessage]);

  /** 保存配置（含路径验证） */
  const handleSaveConfig = useCallback(() => {
    const { rows, cols, start, goal, obstacles } = envConfig;

    // 验证起点终点无障碍物
    if (obstacles.some(([r, c]) => r === start[0] && c === start[1])) {
      setValidationError('起点位置不能放置障碍物');
      setIsConfigSaved(false);
      return;
    }
    if (obstacles.some(([r, c]) => r === goal[0] && c === goal[1])) {
      setValidationError('终点位置不能放置障碍物');
      setIsConfigSaved(false);
      return;
    }

    // 验证存在可通行的路径
    if (!hasValidPath(rows, cols, obstacles, start, goal)) {
      setValidationError('当前障碍物布局没有可行路径到达终点，请至少留出一条通道');
      setIsConfigSaved(false);
      return;
    }

    setValidationError(null);
    setIsConfigSaved(true);
  }, [envConfig]);

  /** 手动编辑障碍物（点击右侧网格） */
  const handleToggleObstacle = useCallback((row: number, col: number) => {
    setIsConfigSaved(false);
    setValidationError(null);

    const current = envConfig.obstacles;
    const exists = current.some(([r, c]) => r === row && c === col);
    if (exists) {
      setEnvConfig({
        ...envConfig,
        obstacles: current.filter(([r, c]) => !(r === row && c === col)),
      });
    } else {
      setEnvConfig({
        ...envConfig,
        obstacles: [...current, [row, col]],
      });
    }
  }, [envConfig]);

  /** 移动起点 */
  const handleMoveStart = useCallback((row: number, col: number) => {
    setIsConfigSaved(false);
    setValidationError(null);
    // 移除新位置上的障碍物（如果有）
    setEnvConfig({
      ...envConfig,
      start: [row, col],
      obstacles: envConfig.obstacles.filter(([r, c]) => !(r === row && c === col)),
    });
  }, [envConfig]);

  /** 移动终点 */
  const handleMoveGoal = useCallback((row: number, col: number) => {
    setIsConfigSaved(false);
    setValidationError(null);
    setEnvConfig({
      ...envConfig,
      goal: [row, col],
      obstacles: envConfig.obstacles.filter(([r, c]) => !(r === row && c === col)),
    });
  }, [envConfig]);

  /** 重置 */
  const handleReset = useCallback(() => {
    disconnect();
    setReturns([]);
    setLossHistory([]);
    setCurrentStep(0);
    setPolicy(undefined);
    setValues(undefined);
    setEnvInfo(null);
  }, [disconnect]);

  /** 环境配置变化时取消保存状态 */
  const handleEnvConfigChange = useCallback((config: EnvConfig) => {
    setIsConfigSaved(false);
    setValidationError(null);
    setEnvConfig(config);
  }, []);

  const displayEnv = envInfo || envConfig;

  return (
    <div className="min-h-screen bg-gray-50">
      {/* 顶部导航 */}
      <header className="bg-white border-b border-gray-200 shadow-sm">
        <div className="max-w-7xl mx-auto px-4 py-3 flex items-center justify-between">
          <div>
            <h1 className="text-xl font-bold text-gray-800">RL GridWorld</h1>
            <p className="text-xs text-gray-500">强化学习算法在线训练平台</p>
          </div>
          <div className="flex items-center gap-3">
            {/* 状态指示器 */}
            <span
              className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium ${
                status === 'running'
                  ? 'bg-blue-100 text-blue-700'
                  : status === 'completed'
                  ? 'bg-green-100 text-green-700'
                  : status === 'error'
                  ? 'bg-red-100 text-red-700'
                  : 'bg-gray-100 text-gray-600'
              }`}
            >
              <span
                className={`w-2 h-2 rounded-full ${
                  status === 'running'
                    ? 'bg-blue-500 animate-pulse'
                    : status === 'completed'
                    ? 'bg-green-500'
                    : status === 'error'
                    ? 'bg-red-500'
                    : 'bg-gray-400'
                }`}
              />
              {status === 'idle' && '就绪'}
              {status === 'running' && '训练中'}
              {status === 'completed' && '已完成'}
              {status === 'error' && '错误'}
            </span>
            {isRunning && (
              <button
                onClick={() => { stopTraining(); handleReset(); }}
                className="px-4 py-1.5 bg-red-500 hover:bg-red-600 text-white text-sm rounded-lg transition-colors"
              >
                停止
              </button>
            )}
            {(status === 'completed' || status === 'error') && (
              <button
                onClick={handleReset}
                className="px-4 py-1.5 bg-gray-200 hover:bg-gray-300 text-gray-700 text-sm rounded-lg transition-colors"
              >
                重置
              </button>
            )}
          </div>
        </div>
      </header>

      {/* 错误提示 */}
      {error && (
        <div className="max-w-7xl mx-auto px-4 mt-3">
          <div className="bg-red-50 border border-red-200 rounded-lg px-4 py-3 text-sm text-red-700">
            {error}
          </div>
        </div>
      )}

      {/* 主内容 */}
      <main className="max-w-7xl mx-auto px-4 py-4">
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          {/* 左侧：配置面板 */}
          <div className="lg:col-span-1">
            <ConfigPanel
              envConfig={envConfig}
              onEnvConfigChange={handleEnvConfigChange}
              selectedAlgorithm={algorithm}
              onAlgorithmChange={setAlgorithm}
              hyperparams={hyperparams}
              onHyperparamsChange={setHyperparams}
              onStart={handleStart}
              disabled={isRunning}
              isConfigSaved={isConfigSaved}
              onSaveConfig={handleSaveConfig}
              validationError={validationError}
              editMode={editMode}
              onEditModeChange={setEditMode}
            />
          </div>

          {/* 右侧：可视化区域 */}
          <div className="lg:col-span-2 space-y-4">
            {/* 策略可视化（训练前：可编辑障碍物） */}
            <GridWorldView
              env={displayEnv}
              values={values}
              policy={policy}
              editable={!isRunning && status !== 'completed'}
              editMode={editMode}
              onToggleObstacle={handleToggleObstacle}
              onMoveStart={handleMoveStart}
              onMoveGoal={handleMoveGoal}
              title={
                isRunning
                  ? `实时策略 · ${
                      algorithm === 'value_iteration' ? '值迭代' :
                      algorithm === 'policy_iteration' ? '策略迭代' :
                      algorithm === 'truncated_policy_iteration' ? '截断策略迭代' :
                      algorithm === 'sarsa' ? 'Sarsa' :
                      algorithm === 'q_learning' ? 'Q-Learning' :
                      algorithm === 'mc_exploring_starts' ? 'MC' : ''
                    }`
                  : status === 'completed'
                  ? '最终策略'
                  : '编辑障碍物（点击格子切换 · 起点S/终点G 不可放置）'
              }
            />

            {/* 训练曲线 */}
            <TrainingDashboard
              returns={returns}
              lossHistory={lossHistory}
              currentStep={currentStep}
              totalSteps={totalStepsRef.current}
              algorithmType={isModelBased ? 'model_based' : 'episode_based'}
            />
          </div>
        </div>
      </main>
    </div>
  );
}
