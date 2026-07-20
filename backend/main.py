"""
强化学习训练后端服务

基于 FastAPI + WebSocket，为 React 前端提供在线交互训练能力。
前端通过 WebSocket 发送训练配置，后端实时推送训练进度和结果。
"""

import asyncio
import json
import traceback
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from trainer import run_algorithm


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理，启动/关闭时的资源管理。"""
    yield


app = FastAPI(title="RL GridWorld Trainer", lifespan=lifespan)

# 允许前端跨域请求（开发环境下 Vite 默认端口 5173）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health_check():
    """健康检查接口。"""
    return {"status": "ok", "message": "RL GridWorld Trainer 运行中"}


@app.get("/api/algorithms")
async def get_algorithms():
    """返回支持的算法列表及其默认超参数。"""
    return {
        "algorithms": [
            {
                "id": "value_iteration",
                "name": "值迭代",
                "category": "model_based",
                "description": "直接迭代更新状态值函数，收敛后提取最优策略",
                "hyperparams": {
                    "theta": {"label": "收敛阈值", "default": 1e-6, "type": "float"},
                    "max_iterations": {"label": "最大迭代次数", "default": 10000, "type": "int"},
                    "report_every": {"label": "推送间隔", "default": 10, "type": "int"},
                },
            },
            {
                "id": "policy_iteration",
                "name": "策略迭代",
                "category": "model_based",
                "description": "策略评估与策略改进交替进行，直到策略不再变化",
                "hyperparams": {
                    "eval_theta": {"label": "评估收敛阈值", "default": 1e-6, "type": "float"},
                    "eval_max_iterations": {"label": "评估最大迭代", "default": 5000, "type": "int"},
                    "max_iterations": {"label": "最大改进轮次", "default": 200, "type": "int"},
                    "report_every": {"label": "推送间隔", "default": 1, "type": "int"},
                },
            },
            {
                "id": "truncated_policy_iteration",
                "name": "截断策略迭代",
                "category": "model_based",
                "description": "限制策略评估迭代次数，在值迭代和策略迭代之间平衡",
                "hyperparams": {
                    "eval_steps": {"label": "评估步数 k", "default": 5, "type": "int"},
                    "max_iterations": {"label": "最大改进轮次", "default": 200, "type": "int"},
                    "report_every": {"label": "推送间隔", "default": 1, "type": "int"},
                },
            },
            {
                "id": "sarsa",
                "name": "Sarsa",
                "category": "td_learning",
                "description": "On-policy TD 控制算法，使用当前策略生成的动作进行更新",
                "hyperparams": {
                    "n_episodes": {"label": "训练回合数", "default": 5000, "type": "int"},
                    "alpha": {"label": "学习率", "default": 0.1, "type": "float"},
                    "epsilon": {"label": "探索率 ε", "default": 0.1, "type": "float"},
                    "max_steps": {"label": "单回合最大步数", "default": 3000, "type": "int"},
                    "report_every": {"label": "推送间隔", "default": 100, "type": "int"},
                },
            },
            {
                "id": "q_learning",
                "name": "Q-Learning",
                "category": "td_learning",
                "description": "Off-policy TD 控制算法，使用贪心策略的 Q 值进行更新",
                "hyperparams": {
                    "n_episodes": {"label": "训练回合数", "default": 5000, "type": "int"},
                    "alpha": {"label": "学习率", "default": 0.1, "type": "float"},
                    "epsilon": {"label": "探索率 ε", "default": 0.1, "type": "float"},
                    "max_steps": {"label": "单回合最大步数", "default": 3000, "type": "int"},
                    "report_every": {"label": "推送间隔", "default": 100, "type": "int"},
                },
            },
            {
                "id": "mc_exploring_starts",
                "name": "MC Exploring Starts",
                "category": "monte_carlo",
                "description": "通过完整回合采样学习动作值函数，使用 exploring starts 保证探索",
                "hyperparams": {
                    "n_episodes": {"label": "训练回合数", "default": 50000, "type": "int"},
                    "max_steps": {"label": "单回合最大步数", "default": 3000, "type": "int"},
                    "report_every": {"label": "推送间隔", "default": 500, "type": "int"},
                },
            },
        ]
    }


@app.websocket("/ws/train")
async def ws_train(websocket: WebSocket):
    """WebSocket 训练端点。

    客户端发送 JSON：
        {"type": "start_training", "algorithm": "sarsa", "config": {...}, "hyperparams": {...}}
        {"type": "stop_training"}

    服务端推送 JSON：
        {"type": "config", "env": {...}}
        {"type": "progress", ...}
        {"type": "episode_progress", ...}
        {"type": "policy_update", ...}
        {"type": "complete", ...}
        {"type": "error", "message": "..."}
    """
    await websocket.accept()
    train_task = None

    async def run_and_send(algorithm, config, hyperparams):
        """在后台异步线程中运行训练，逐条推送消息。"""
        loop = asyncio.get_event_loop()
        try:
            # 用 run_in_executor 避免阻塞事件循环
            gen = run_algorithm(algorithm, config, hyperparams)
            done = False
            while not done:
                try:
                    msg = await loop.run_in_executor(None, next, gen)
                    if websocket.client_state.name == "DISCONNECTED":
                        break
                    await websocket.send_json(msg)
                    if msg.get("type") in ("complete", "error"):
                        done = True
                except StopIteration:
                    break
        except Exception as e:
            traceback.print_exc()
            try:
                await websocket.send_json({"type": "error", "message": str(e)})
            except Exception:
                pass

    try:
        while True:
            data = await websocket.receive_text()
            msg = json.loads(data)

            if msg.get("type") == "start_training":
                # 取消之前的训练任务（如果有）
                if train_task and not train_task.done():
                    train_task.cancel()
                algorithm = msg["algorithm"]
                config = msg.get("config", {})
                hyperparams = msg.get("hyperparams", {})
                train_task = asyncio.create_task(
                    run_and_send(algorithm, config, hyperparams)
                )
            elif msg.get("type") == "stop_training":
                if train_task and not train_task.done():
                    train_task.cancel()
                await websocket.send_json({"type": "stopped", "message": "训练已停止"})

    except WebSocketDisconnect:
        if train_task and not train_task.done():
            train_task.cancel()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
