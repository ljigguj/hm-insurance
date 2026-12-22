# 安心保前端

基于 React、TypeScript 和 Ant Design 的保险商城与智能顾问页面，支持产品筛选、流式对话、条款引用、方案确认和记忆管理。

## 本地运行

先按[仓库启动说明](../README.md#本地运行)准备基础服务并启动后端。然后在 `frontend` 目录执行以下命令。

```powershell
npm ci
npm run dev
```

访问[商城首页](http://localhost:5173/)或[智能顾问](http://localhost:5173/advisor)。运行 `npm run build` 检查 TypeScript 类型并生成 `dist/` 生产构建。

## 后端地址配置

本地开发默认代理到 `http://127.0.0.1:8001`。如需覆盖，复制 `.env.example` 为 `.env.local` 后修改 `VITE_BACKEND_HOST` 和 `VITE_BACKEND_PORT`。

容器运行时通过 `BACKEND_HOST` 和 `BACKEND_PORT` 配置 Nginx 代理目标，默认值为 `backend:8001`。
