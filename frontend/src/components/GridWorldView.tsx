import { useMemo, useCallback } from 'react';
import type { EnvConfig } from '../types';
import { ACTION_ARROWS } from '../types';

interface GridWorldViewProps {
  env: EnvConfig;
  values?: number[][];
  policy?: number[][];
  title?: string;
  /** 是否允许编辑 */
  editable?: boolean;
  /** 编辑模式：obstacle | start | goal */
  editMode?: 'obstacle' | 'start' | 'goal';
  /** 障碍物变化回调，参数为 (row, col) */
  onToggleObstacle?: (row: number, col: number) => void;
  /** 移动起点回调 */
  onMoveStart?: (row: number, col: number) => void;
  /** 移动终点回调 */
  onMoveGoal?: (row: number, col: number) => void;
}

/** 网格世界可视化组件 —— 热力图叠加策略箭头，支持点击编辑障碍物 */
export default function GridWorldView({
  env,
  values,
  policy,
  title,
  editable = false,
  editMode = 'obstacle',
  onToggleObstacle,
  onMoveStart,
  onMoveGoal,
}: GridWorldViewProps) {
  const { rows, cols, start, goal, obstacles } = env;
  const obsSet = useMemo(
    () => new Set(obstacles.map(([r, c]) => `${r},${c}`)),
    [obstacles]
  );

  // 值范围归一化
  const { vmin, vmax } = useMemo(() => {
    if (!values) return { vmin: 0, vmax: 1 };
    const flat = values.flat();
    const mn = Math.min(...flat);
    const mx = Math.max(...flat);
    return { vmin: mn, vmax: mx === mn ? mn + 1 : mx };
  }, [values]);

  /** 将值映射为颜色（白→橙→红） */
  const valueColor = (v: number): string => {
    if (vmax === vmin) return '#ffffff';
    const t = (v - vmin) / (vmax - vmin);
    const r = Math.round(255);
    const g = Math.round(255 - t * 120);
    const b = Math.round(255 - t * 200);
    return `rgb(${r},${g},${b})`;
  };

  /** 处理单元格点击 */
  const handleCellClick = useCallback(
    (r: number, c: number) => {
      if (!editable) return;
      const isGoal = r === goal[0] && c === goal[1];
      const isStart = r === start[0] && c === start[1];

      if (editMode === 'start') {
        // 不能放在终点上
        if (isGoal) return;
        onMoveStart?.(r, c);
      } else if (editMode === 'goal') {
        // 不能放在起点上
        if (isStart) return;
        onMoveGoal?.(r, c);
      } else {
        // 障碍物模式：起点和终点不可放置障碍物
        if (isStart || isGoal) return;
        onToggleObstacle?.(r, c);
      }
    },
    [editable, editMode, onToggleObstacle, onMoveStart, onMoveGoal, start, goal]
  );

  return (
    <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-4">
      {title && <h3 className="text-sm font-bold text-gray-700 mb-3">{title}</h3>}

      {editable && (
        <p className="text-xs text-gray-400 mb-2">
          {editMode === 'obstacle'
            ? '点击格子切换障碍物（起点S/终点G 不可放置）'
            : editMode === 'start'
            ? '点击格子移动起点 S（不能放在终点上）'
            : '点击格子移动终点 G（不能放在起点上）'}
        </p>
      )}

      <div
        className="grid gap-0.5"
        style={{
          gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))`,
          maxWidth: cols * 48 + 'px',
          margin: '0 auto',
        }}
      >
        {Array.from({ length: rows }, (_, r) =>
          Array.from({ length: cols }, (_, c) => {
            const isGoal = r === goal[0] && c === goal[1];
            const isStart = r === start[0] && c === start[1];
            const isObs = obsSet.has(`${r},${c}`);
            const act = policy?.[r]?.[c];
            const isSpecial = isGoal || isStart;
            // 除不可编辑的（障碍物模式下起点/终点不可点）外均可点击
            const canEdit = editable && !(editMode === 'obstacle' && isSpecial);

            // 背景色
            let bg: string;
            if (isObs) {
              bg = 'rgba(255,100,100,0.3)';
            } else if (values) {
              bg = valueColor(values[r]?.[c] ?? 0);
            } else {
              bg = '#f9fafb';
            }

            // 边框颜色
            const borderColor = isGoal ? '#ef4444' : isStart ? '#22c55e' : '#e5e7eb';

            return (
              <div
                key={`${r}-${c}`}
                className="relative flex items-center justify-center rounded-sm select-none"
                onClick={canEdit ? () => handleCellClick(r, c) : undefined}
                style={{
                  width: '100%',
                  aspectRatio: '1',
                  backgroundColor: bg,
                  border: `1.5px solid ${borderColor}`,
                  boxShadow: isSpecial ? `0 0 0 1.5px ${borderColor}` : undefined,
                  cursor: canEdit ? 'pointer' : undefined,
                }}
                title={
                  !canEdit
                    ? (isSpecial ? '起点/终点仅可在「移动起点/终点」模式下修改' : undefined)
                    : editMode === 'start'
                    ? `点击设为新起点 (${r}, ${c})`
                    : editMode === 'goal'
                    ? `点击设为新终点 (${r}, ${c})`
                    : isObs
                    ? `点击移除障碍物 (${r}, ${c})`
                    : `点击放置障碍物 (${r}, ${c})`
                }
              >
                {/* 可编辑模式下的悬停效果 */}
                {canEdit && (
                  <div
                    className={`absolute inset-0 rounded-sm opacity-0 hover:opacity-100 transition-opacity pointer-events-none ${
                      isObs ? 'bg-red-200/50' : 'bg-red-100/30'
                    }`}
                  />
                )}

                {/* 策略箭头 */}
                {act !== undefined && act !== -1 && (
                  <span
                    className="text-lg font-bold pointer-events-none"
                    style={{ color: isObs ? '#b45309' : '#1d4ed8' }}
                  >
                    {ACTION_ARROWS[act]}
                  </span>
                )}

                {/* 端点标记 */}
                {isGoal && (
                  <span className="absolute top-0.5 right-0.5 text-xs font-bold bg-red-500 text-white rounded-full w-4 h-4 flex items-center justify-center pointer-events-none">
                    G
                  </span>
                )}
                {isStart && (
                  <span className="absolute top-0.5 left-0.5 text-xs font-bold bg-green-500 text-white rounded-full w-4 h-4 flex items-center justify-center pointer-events-none">
                    S
                  </span>
                )}
                {/* 障碍物标记 */}
                {isObs && !isGoal && !isStart && (
                  <span className="absolute top-0.5 right-0.5 text-[10px] font-bold text-red-600 pointer-events-none">
                    B
                  </span>
                )}
                {/* 可编辑标记（非障碍物格子） */}
                {canEdit && !isObs && (
                  <span className="absolute top-0.5 right-0.5 text-[10px] text-gray-300 pointer-events-none opacity-0 hover:opacity-100">
                    +
                  </span>
                )}

                {/* 值函数数字 */}
                {values && (
                  <span className="absolute bottom-0.5 left-0.5 text-[9px] text-gray-500 font-mono leading-none pointer-events-none">
                    {values[r]?.[c]?.toFixed(0)}
                  </span>
                )}
              </div>
            );
          })
        )}
      </div>

      {/* 图例 */}
      <div className="flex items-center gap-4 mt-3 justify-center text-xs text-gray-500 flex-wrap">
        <div className="flex items-center gap-1">
          <div className="w-3 h-3 rounded-sm bg-green-500" /> 起点(S)
        </div>
        <div className="flex items-center gap-1">
          <div className="w-3 h-3 rounded-sm bg-red-500" /> 终点(G)
        </div>
        <div className="flex items-center gap-1">
          <div className="w-3 h-3 rounded-sm border border-red-300 bg-red-100/40" /> 障碍物(B)
        </div>
        <div className="flex items-center gap-1">
          <span className="text-blue-700 font-bold">→</span> 策略方向
        </div>
        {editable && (
          <div className="flex items-center gap-1">
            <span className="text-gray-400">🖱</span> 点击切换
          </div>
        )}
      </div>
    </div>
  );
}
