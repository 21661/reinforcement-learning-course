import { useState, useEffect, useCallback } from 'react';
import type { AlgorithmInfo, EnvConfig } from '../types';

interface ConfigPanelProps {
  envConfig: EnvConfig;
  onEnvConfigChange: (config: EnvConfig) => void;
  selectedAlgorithm: string;
  onAlgorithmChange: (id: string) => void;
  hyperparams: Record<string, number>;
  onHyperparamsChange: (params: Record<string, number>) => void;
  onStart: () => void;
  disabled: boolean;
  /** 配置是否已保存（经过路径验证） */
  isConfigSaved: boolean;
  onSaveConfig: () => void;
  /** 路径验证错误消息 */
  validationError: string | null;
  /** 编辑模式 */
  editMode: 'obstacle' | 'start' | 'goal';
  onEditModeChange: (mode: 'obstacle' | 'start' | 'goal') => void;
}

/** 预设障碍物配置（原始模板） */
const OBSTACLE_PRESET_TEMPLATES: Record<string, { label: string; rows: number; cols: number; obstacles: [number, number][] }> = {
  '5x5简单': {
    label: '5×5 简单',
    rows: 5, cols: 5,
    obstacles: [[1,2],[2,2],[3,1]],
  },
  '6x6迷宫': {
    label: '6×6 迷宫',
    rows: 6, cols: 6,
    obstacles: [[1,1],[1,2],[1,3],[2,4]],
  },
  '10x10迷宫': {
    label: '10×10 迷宫',
    rows: 10, cols: 10,
    obstacles: [
      [0,3],[1,3],[1,5],[1,6],[1,7],[2,1],[2,3],[2,7],
      [3,1],[3,7],[4,1],[4,2],[4,3],[4,4],[5,4],[5,6],
      [5,7],[5,8],[6,2],[6,4],[6,6],[7,2],[7,6],[7,8],
      [8,2],[8,8],[9,8],
    ],
  },
};

/** 对预设障碍物做轻量随机扰动，生成每次不完全相同的布局 */
function randomizePreset(
  template: [number, number][],
  rows: number,
  cols: number,
  start: [number, number],
  goal: [number, number],
): [number, number][] {
  const specialSet = new Set([`${start[0]},${start[1]}`, `${goal[0]},${goal[1]}`]);
  // 取模板中的障碍物，以 70% 概率保留，再加少量随机扰动
  const kept = template.filter(() => Math.random() < 0.7);
  // 额外随机加几个（数量取决于网格大小）
  const extraCount = Math.floor((rows * cols) * 0.03);
  const result = new Set(kept.map(([r, c]) => `${r},${c}`));

  for (let i = 0; i < extraCount; i++) {
    const r = Math.floor(Math.random() * rows);
    const c = Math.floor(Math.random() * cols);
    if (!specialSet.has(`${r},${c}`)) {
      result.add(`${r},${c}`);
    }
  }

  return Array.from(result).map((s) => s.split(',').map(Number) as [number, number]);
}

/** 环境配置与算法选择面板 */
export default function ConfigPanel({
  envConfig,
  onEnvConfigChange,
  selectedAlgorithm,
  onAlgorithmChange,
  hyperparams,
  onHyperparamsChange,
  onStart,
  disabled,
  isConfigSaved,
  onSaveConfig,
  validationError,
  editMode,
  onEditModeChange,
}: ConfigPanelProps) {
  const [algorithms, setAlgorithms] = useState<AlgorithmInfo[]>([]);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [showAlgorithm, setShowAlgorithm] = useState(true);
  const [showHyperparams, setShowHyperparams] = useState(true);
  /** 当前激活的预设（同一时间只能一个激活），null 表示无预设激活 */
  const [activePreset, setActivePreset] = useState<string | null>(null);

  // 加载可用算法列表
  useEffect(() => {
    fetch('/api/algorithms')
      .then((r) => r.json())
      .then((data) => setAlgorithms(data.algorithms))
      .catch(() => {
        setAlgorithms([
          { id: 'value_iteration', name: '值迭代', category: 'model_based', description: '', hyperparams: {} },
          { id: 'policy_iteration', name: '策略迭代', category: 'model_based', description: '', hyperparams: {} },
          { id: 'sarsa', name: 'Sarsa', category: 'td_learning', description: '', hyperparams: {} },
          { id: 'q_learning', name: 'Q-Learning', category: 'td_learning', description: '', hyperparams: {} },
          { id: 'mc_exploring_starts', name: 'MC Exploring Starts', category: 'monte_carlo', description: '', hyperparams: {} },
        ]);
      });
  }, []);

  const currentAlgo = algorithms.find((a) => a.id === selectedAlgorithm);

  /** 更新环境配置的某个字段 */
  const updateEnv = useCallback((key: keyof EnvConfig, value: unknown) => {
    const newConfig = { ...envConfig, [key]: value };
    if (key === 'rows' || key === 'cols') {
      newConfig.goal = [newConfig.rows - 1, newConfig.cols - 1];
    }
    onEnvConfigChange(newConfig);
  }, [envConfig, onEnvConfigChange]);



  /** 切换预设：如果已激活则移除（清除所有障碍物），否则应用预设并随机生成 */
  const togglePreset = useCallback((presetKey: string) => {
    if (activePreset === presetKey) {
      // 取消激活：清空所有障碍物
      setActivePreset(null);
      onEnvConfigChange({ ...envConfig, obstacles: [] });
    } else {
      // 激活预设：随机生成障碍物
      const tmpl = OBSTACLE_PRESET_TEMPLATES[presetKey];
      setActivePreset(presetKey);
      const newObstacles = randomizePreset(
        tmpl.obstacles,
        envConfig.rows,
        envConfig.cols,
        envConfig.start,
        envConfig.goal,
      );
      onEnvConfigChange({ ...envConfig, obstacles: newObstacles });
    }
  }, [activePreset, envConfig, onEnvConfigChange]);

  /** 更新超参数 */
  const updateHyperparam = useCallback((key: string, value: number) => {
    onHyperparamsChange({ ...hyperparams, [key]: value });
  }, [hyperparams, onHyperparamsChange]);

  /** 处理保存配置 */
  const handleSave = useCallback(() => {
    // 取消激活的预设（手动编辑后预设不再有效）
    setActivePreset(null);
    onSaveConfig();
  }, [onSaveConfig]);

  return (
    <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-5 space-y-5">
      <h2 className="text-lg font-bold text-gray-800">环境配置</h2>

      {/* 网格大小 */}
      <div className="grid grid-cols-2 gap-3">
        <div>
          <label className="block text-sm text-gray-500 mb-1">行数</label>
          <input
            type="number"
            min={3}
            max={20}
            value={envConfig.rows}
            onChange={(e) => {
              const v = parseInt(e.target.value) || 6;
              if (v >= 3 && v <= 20) { updateEnv('rows', v); setActivePreset(null); }
            }}
            className="w-full px-3 py-2 border border-gray-300 rounded-lg text-sm focus:ring-2 focus:ring-blue-400 focus:border-transparent outline-none"
            disabled={disabled}
          />
        </div>
        <div>
          <label className="block text-sm text-gray-500 mb-1">列数</label>
          <input
            type="number"
            min={3}
            max={20}
            value={envConfig.cols}
            onChange={(e) => {
              const v = parseInt(e.target.value) || 6;
              if (v >= 3 && v <= 20) { updateEnv('cols', v); setActivePreset(null); }
            }}
            className="w-full px-3 py-2 border border-gray-300 rounded-lg text-sm focus:ring-2 focus:ring-blue-400 focus:border-transparent outline-none"
            disabled={disabled}
          />
        </div>
      </div>

      {/* 障碍物预设（开关式） */}
      <div>
        <label className="block text-sm text-gray-500 mb-1">
          障碍物预设（开关式 · 每次随机生成）
        </label>
        <div className="flex gap-2 flex-wrap">
          {Object.entries(OBSTACLE_PRESET_TEMPLATES).map(([key, tmpl]) => {
            const isActive = activePreset === key;
            return (
              <button
                key={key}
                onClick={() => togglePreset(key)}
                disabled={disabled}
                className={`px-3 py-1.5 text-xs rounded-full border transition-colors ${
                  isActive
                    ? 'bg-blue-500 text-white border-blue-500'
                    : 'border-gray-300 hover:bg-gray-100 text-gray-600'
                } disabled:opacity-50`}
              >
                {isActive ? '✓ ' : ''}{tmpl.label}
              </button>
            );
          })}
        </div>
        <div className="flex justify-between items-center mt-1">
          <p className="text-xs text-gray-400">点击激活 · 再次点击清除 · 点击右侧网格手动编辑</p>
          <span className="text-xs text-gray-500">
            障碍物: {envConfig.obstacles.length} 个
          </span>
        </div>
      </div>

      {/* 编辑模式切换 */}
      <div>
        <label className="block text-sm text-gray-500 mb-1">网格编辑模式</label>
        <div className="flex gap-2">
          {([
            ['obstacle', '放置障碍物'],
            ['start', '移动起点 S'],
            ['goal', '移动终点 G'],
          ] as const).map(([mode, label]) => (
            <button
              key={mode}
              onClick={() => onEditModeChange(mode)}
              disabled={disabled}
              className={`flex-1 px-2 py-1.5 text-xs rounded-lg border transition-colors ${
                editMode === mode
                  ? 'bg-blue-500 text-white border-blue-500'
                  : 'border-gray-300 hover:bg-gray-100 text-gray-600'
              } disabled:opacity-50`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* 高级选项 */}
      <button
        onClick={() => setShowAdvanced(!showAdvanced)}
        className="text-sm text-blue-500 hover:text-blue-600"
        disabled={disabled}
      >
        {showAdvanced ? '收起高级选项 ▲' : '展开高级选项 ▼'}
      </button>

      {showAdvanced && (
        <>
        <div className="grid grid-cols-2 gap-3 p-3 bg-gray-50 rounded-lg">
          <div>
            <label className="block text-xs text-gray-500 mb-1">折扣因子 γ</label>
            <input
              type="number"
              min={0}
              max={1}
              step={0.05}
              value={envConfig.gamma}
              onChange={(e) => updateEnv('gamma', parseFloat(e.target.value))}
              className="w-full px-3 py-2 border border-gray-300 rounded-lg text-sm focus:ring-2 focus:ring-blue-400 focus:border-transparent outline-none"
              disabled={disabled}
            />
          </div>
          <div>
            <label className="block text-xs text-gray-500 mb-1">滑动概率</label>
            <input
              type="number"
              min={0}
              max={1}
              step={0.05}
              value={envConfig.slip_prob}
              onChange={(e) => updateEnv('slip_prob', parseFloat(e.target.value))}
              className="w-full px-3 py-2 border border-gray-300 rounded-lg text-sm focus:ring-2 focus:ring-blue-400 focus:border-transparent outline-none"
              disabled={disabled}
            />
          </div>
          <div>
            <label className="block text-xs text-gray-500 mb-1">每步奖励</label>
            <input
              type="number"
              value={envConfig.reward_step}
              onChange={(e) => updateEnv('reward_step', parseInt(e.target.value))}
              className="w-full px-3 py-2 border border-gray-300 rounded-lg text-sm focus:ring-2 focus:ring-blue-400 focus:border-transparent outline-none"
              disabled={disabled}
            />
          </div>
          <div>
            <label className="block text-xs text-gray-500 mb-1">终点奖励</label>
            <input
              type="number"
              value={envConfig.reward_goal}
              onChange={(e) => updateEnv('reward_goal', parseInt(e.target.value))}
              className="w-full px-3 py-2 border border-gray-300 rounded-lg text-sm focus:ring-2 focus:ring-blue-400 focus:border-transparent outline-none"
              disabled={disabled}
            />
          </div>
        </div>
        <div className="flex items-center gap-3 px-1 mt-3">
          <input
            type="checkbox"
            id="obstacle_impassable"
            checked={envConfig.obstacle_impassable ?? false}
            onChange={(e) => updateEnv('obstacle_impassable', e.target.checked)}
            disabled={disabled}
            className="w-4 h-4 rounded border-gray-300 text-blue-600 focus:ring-blue-400"
          />
          <label htmlFor="obstacle_impassable" className="text-xs text-gray-600 select-none cursor-pointer">
            障碍物不可穿越（碰到原地不动，获得惩罚）
          </label>
        </div>
        </>
      )}

      {/* 算法选择 */}
      <button
        onClick={() => setShowAlgorithm(!showAlgorithm)}
        className="w-full flex items-center justify-between text-sm text-gray-500 hover:text-gray-700 disabled:opacity-50"
        disabled={disabled}
      >
        <span>选择算法</span>
        <span>{showAlgorithm ? '▲' : '▼'}</span>
      </button>

      {showAlgorithm && (
      <div>
        <div className="grid grid-cols-2 gap-2">
          {algorithms.map((algo) => (
            <button
              key={algo.id}
              onClick={() => onAlgorithmChange(algo.id)}
              disabled={disabled}
              className={`px-3 py-2 rounded-lg text-sm border transition-colors text-left ${
                selectedAlgorithm === algo.id
                  ? 'border-blue-500 bg-blue-50 text-blue-700'
                  : 'border-gray-200 hover:border-gray-300 text-gray-600'
              } disabled:opacity-50`}
            >
              <div className="font-medium">{algo.name}</div>
              <div className="text-xs text-gray-400 mt-0.5">
                {algo.category === 'model_based' ? '基于模型' :
                 algo.category === 'td_learning' ? '时序差分' : '蒙特卡洛'}
              </div>
            </button>
          ))}
        </div>
      </div>
      )}

      {/* 超参数 */}
      {currentAlgo && Object.keys(currentAlgo.hyperparams).length > 0 && (
        <>
        <button
          onClick={() => setShowHyperparams(!showHyperparams)}
          className="w-full flex items-center justify-between text-sm text-gray-500 hover:text-gray-700 disabled:opacity-50"
          disabled={disabled}
        >
          <span>{currentAlgo.name} 超参数</span>
          <span>{showHyperparams ? '▲' : '▼'}</span>
        </button>

        {showHyperparams && (
        <div>
          <div className="grid grid-cols-2 gap-3">
            {Object.entries(currentAlgo.hyperparams).map(([key, def]) => (
              <div key={key}>
                <label className="block text-xs text-gray-400 mb-1">
                  {def.label}
                </label>
                <input
                  type="number"
                  step={def.type === 'float' ? 0.01 : 1}
                  value={hyperparams[key] ?? def.default}
                  onChange={(e) =>
                    updateHyperparam(
                      key,
                      def.type === 'float' ? parseFloat(e.target.value) : parseInt(e.target.value)
                    )
                  }
                  className="w-full px-3 py-2 border border-gray-300 rounded-lg text-sm focus:ring-2 focus:ring-blue-400 focus:border-transparent outline-none"
                  disabled={disabled}
                />
              </div>
            ))}
          </div>
        </div>
        )}
        </>
      )}

      {/* 验证错误 */}
      {validationError && (
        <div className="bg-red-50 border border-red-200 rounded-lg px-3 py-2 text-sm text-red-600">
          {validationError}
        </div>
      )}

      {/* 保存配置成功提示 */}
      {isConfigSaved && !validationError && (
        <div className="bg-green-50 border border-green-200 rounded-lg px-3 py-2 text-sm text-green-600">
          配置已保存，可以开始训练
        </div>
      )}

      {/* 操作按钮 */}
      <div className="space-y-2">
        <button
          onClick={handleSave}
          disabled={disabled}
          className="w-full py-2.5 bg-gray-100 hover:bg-gray-200 disabled:bg-gray-50 text-gray-700 font-medium rounded-xl transition-colors text-sm border border-gray-300"
        >
          保存配置
        </button>
        <button
          onClick={onStart}
          disabled={disabled || !isConfigSaved}
          className={`w-full py-3 font-bold rounded-xl transition-colors text-base ${
            disabled || !isConfigSaved
              ? 'bg-gray-200 text-gray-400 cursor-not-allowed'
              : 'bg-blue-600 hover:bg-blue-700 text-white'
          }`}
        >
          {disabled ? '训练中...' : '开始训练'}
        </button>
      </div>
    </div>
  );
}

