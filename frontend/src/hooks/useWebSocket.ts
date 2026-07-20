import { useRef, useCallback, useState } from 'react';
import type { WSMessage, TrainingStatus } from '../types';

/** WebSocket 连接管理 Hook */
export function useWebSocket() {
  const wsRef = useRef<WebSocket | null>(null);
  const [status, setStatus] = useState<TrainingStatus>('idle');
  const [error, setError] = useState<string | null>(null);

  /** 建立 WebSocket 连接并开始训练 */
  const startTraining = useCallback(
    (
      algorithm: string,
      config: Record<string, unknown>,
      hyperparams: Record<string, number>,
      onMessage: (msg: WSMessage) => void
    ) => {
      if (wsRef.current) {
        wsRef.current.close();
      }

      const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const wsUrl = `${protocol}//${window.location.host}/ws/train`;
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      ws.onopen = () => {
        setStatus('running');
        setError(null);
        ws.send(
          JSON.stringify({
            type: 'start_training',
            algorithm,
            config,
            hyperparams,
          })
        );
      };

      ws.onmessage = (event) => {
        try {
          const msg: WSMessage = JSON.parse(event.data);
          onMessage(msg);
          if (msg.type === 'complete') {
            setStatus('completed');
          } else if (msg.type === 'error') {
            setStatus('error');
            setError(msg.message);
          }
        } catch {
          // 忽略解析错误
        }
      };

      ws.onerror = () => {
        setStatus('error');
        setError('WebSocket 连接失败，请确认后端已启动');
      };

      ws.onclose = () => {
        if (status === 'running') {
          setStatus('error');
          setError('连接已断开');
        }
      };
    },
    [status]
  );

  /** 停止训练 */
  const stopTraining = useCallback(() => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: 'stop_training' }));
    }
  }, []);

  /** 断开连接 */
  const disconnect = useCallback(() => {
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setStatus('idle');
    setError(null);
  }, []);

  return { status, setStatus, error, startTraining, stopTraining, disconnect };
}
