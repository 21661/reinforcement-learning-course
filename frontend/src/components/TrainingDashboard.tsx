import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from 'recharts';

interface TrainingDashboardProps {
  /** 进度消息列表（用于图表绘制） */
  returns: { episode: number; return: number; avgReturn: number }[];
  /** 损失历史（用于基于模型的方法） */
  lossHistory: number[];
  /** 当前回合/迭代数 */
  currentStep: number;
  /** 总步数 */
  totalSteps: number;
  /** 算法类型 */
  algorithmType: 'model_based' | 'episode_based';
}

/** 训练进度看板 —— 显示回报曲线和损失曲线 */
export default function TrainingDashboard({
  returns,
  lossHistory,
  currentStep,
  totalSteps,
  algorithmType,
}: TrainingDashboardProps) {
  const hasReturns = returns.length > 0;
  const hasLoss = lossHistory.length > 0;
  const progress = totalSteps > 0 ? Math.min(currentStep / totalSteps, 1) : 0;

  return (
    <div className="bg-white rounded-xl shadow-sm border border-gray-200 p-5 space-y-4">
      <h3 className="text-sm font-bold text-gray-700">训练进度</h3>

      {/* 进度条 */}
      <div className="space-y-1">
        <div className="flex justify-between text-xs text-gray-500">
          <span>
            {algorithmType === 'model_based' ? '迭代' : '回合'}: {currentStep}
            {totalSteps > 0 && ` / ${totalSteps}`}
          </span>
          <span>{(progress * 100).toFixed(1)}%</span>
        </div>
        <div className="w-full bg-gray-200 rounded-full h-2.5 overflow-hidden">
          <div
            className="bg-blue-500 h-full rounded-full transition-all duration-300"
            style={{ width: `${progress * 100}%` }}
          />
        </div>
      </div>

      {/* 回报曲线 */}
      {hasReturns && (
        <div>
          <h4 className="text-xs text-gray-500 mb-2">回合回报曲线</h4>
          <ResponsiveContainer width="100%" height={200}>
            <LineChart data={returns} margin={{ top: 5, right: 10, left: 0, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
              <XAxis dataKey="episode" tick={{ fontSize: 10 }} />
              <YAxis tick={{ fontSize: 10 }} />
              <Tooltip
                contentStyle={{ fontSize: 12, borderRadius: 8 }}
                formatter={(value: unknown) => {
                  const v = Number(value);
                  return isNaN(v) ? '-' : v.toFixed(1);
                }}
              />
              <Line
                type="monotone"
                dataKey="return"
                stroke="#e5e7eb"
                strokeWidth={1}
                dot={false}
                name="return"
              />
              <Line
                type="monotone"
                dataKey="avgReturn"
                stroke="#f97316"
                strokeWidth={2}
                dot={false}
                name="avgReturn"
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* 损失曲线（基于模型的方法） */}
      {hasLoss && (
        <div>
          <h4 className="text-xs text-gray-500 mb-2">收敛曲线（对数坐标）</h4>
          <ResponsiveContainer width="100%" height={200}>
            <LineChart
              data={lossHistory.map((loss, i) => ({ iter: i + 1, loss }))}
              margin={{ top: 5, right: 10, left: 0, bottom: 5 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
              <XAxis dataKey="iter" tick={{ fontSize: 10 }} />
              <YAxis tick={{ fontSize: 10 }} scale="log" domain={['auto', 'auto']} />
              <Tooltip
                contentStyle={{ fontSize: 12, borderRadius: 8 }}
                formatter={(value: unknown) => {
                  const v = Number(value);
                  return isNaN(v) ? '-' : v.toExponential(4);
                }}
              />
              <Line
                type="monotone"
                dataKey="loss"
                stroke="#3b82f6"
                strokeWidth={2}
                dot={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* 无数据提示 */}
      {!hasReturns && !hasLoss && (
        <div className="flex items-center justify-center h-40 text-gray-400 text-sm">
          <div className="text-center">
            <div className="text-2xl mb-2">📊</div>
            等待训练数据...
          </div>
        </div>
      )}
    </div>
  );
}
