# 安心保 · 智能保险顾问

安心保把保险商城、条款问答和方案管理放在同一个对话里。用户可以按险种和预算筛选产品，追问具体条款并查看引用原文，再通过多轮对话调整方案。用户确认后，系统才会把方案写入数据库。

**技术栈**　React 18 · TypeScript · FastAPI · LangGraph · PostgreSQL · Milvus · Ollama

[本地运行](#本地运行) · [条款知识库](#构建条款知识库) · [评测结果](#评测结果) · [开发文档](#开发文档)

## 可以怎样使用

| 在智能顾问里输入 | 可以观察到的行为 |
| --- | --- |
| 我 30 岁，有社保，年预算 5000 元，想了解医疗险和意外险。 | 顾问按险种查询在售产品，基于候选结果给出建议。用户可以选择是否保存个人资料。 |
| 星相守 2 号的等待期是多久？ | 产品目录有个人版和转保版。名称无法唯一匹配时，顾问会追问版本。 |
| 我问的是个人版。 | 顾问在指定产品内检索条款，回答中的 `[ref-001]` 等编号对应本轮检索到的原文。 |
| 帮我保存刚才的方案。 | 顾问展示方案确认卡。用户可以确认保存或拒绝，刷新后仍可继续处理待确认的方案。 |
| 我之前保存过哪些方案？ | 顾问从当前账号查询已保存的方案和产品状态。 |

保存方案与实际投保是两个独立操作。理赔和人工客服目前只提供意图识别和提示，尚未接入外部业务系统。

## 系统设计

```mermaid
flowchart TD
    UI["React 商城与智能顾问"] -->|HTTP| API["FastAPI · 身份认证与会话校验"]
    API --> Graph["LangGraph 意图路由"]
    Graph --> Advisor["保险顾问子图"]
    Graph --> Other["闲聊、理赔提示、转人工提示与兜底"]
    Advisor --> Catalog["产品筛选与名称匹配"]
    Catalog -->|确定产品 ID| Search["Milvus 向量检索 + BM25 + GTE 重排"]
    Search -->|父块 ID| Evidence["PostgreSQL 条款章节"]
    Evidence --> Answer["带引用的回答"]
    Advisor -->|请求保存| Approval{"用户确认"}
    Approval -->|同意| Plans["PostgreSQL 方案与明细"]
    Approval -->|拒绝| Cancel["取消保存"]
    API -->|SSE 回复、引用与确认卡| UI
```

- **产品与条款匹配**　工具先核对名称和版本，再校验本轮匹配出的 `product_id`。检索时按产品过滤，用短文本子块匹配问题，再按 `parent_id` 去重、取回完整章节，保留适用条件和例外。对能够唯一定位的期限问题，直接摘录条款定义。
- **工具调用控制**　每轮最多调用 6 次工具，过滤已成功执行的重复调用。连续 2 次调用失败或需要用户澄清时，结束本轮工具循环。
- **会话与记忆**　PostgreSQL Checkpointer 按 `thread_id` 保存消息和审批进度。长对话使用摘要和近期消息构建模型输入。用户确认的家庭成员资料按账号单独保存，可跨会话查看、修改和删除。
- **保存与恢复**　服务端从登录令牌取得用户身份。保存工具通过 `interrupt()` 暂停，前端向同一会话提交决定后，由 `Command(resume=...)` 恢复执行。

## 本地运行

以下命令使用 PowerShell。准备 Git、Python 3.14、uv、Node.js 20、npm、Docker Compose 和 Ollama。Docker Compose 负责启动基础服务，前后端分别在本机运行。

### 1. 准备配置

首次克隆后复制配置模板。已有本地配置时请跳过对应的复制命令。

```powershell
git clone https://github.com/ljigguj/hm-insurance.git
Set-Location hm-insurance
Copy-Item deploy/.env.example deploy/.env
Copy-Item deploy/milvus/user.example.yaml deploy/milvus/user.yaml
Copy-Item agent-service/.env.example agent-service/.env
```

| 文件 | 需要设置的内容 |
| --- | --- |
| [deploy/.env](deploy/.env.example) | 分别设置 `POSTGRES_PASSWORD` 和 `MINIO_ROOT_PASSWORD`。 |
| [agent-service/.env](agent-service/.env.example) | `DB_PASSWORD` 与上面的 PostgreSQL 密码一致。为 `AUTH_JWT_SECRET` 生成至少 32 个字符的独立随机值。 |
| 同一份后端配置 | 设置百炼的 `DASHSCOPE_API_KEY`、`OPENAI_BASE_URL`、可用的 `CHAT_MODEL` 和条款解析所用的 `MINERU_TOKEN`。默认对话模型为 `qwen3.8-omni-flash`。 |
| [deploy/milvus/user.yaml](deploy/milvus/user.example.yaml) | 将 `credential.dashscope_apikey.apikey` 的占位符替换为可调用重排服务的密钥。Milvus 独立读取这份配置。 |

可用 `python -c "import secrets; print(secrets.token_urlsafe(48))"` 生成 JWT 密钥。请将真实密钥保留在本机，仓库只提交配置模板。

### 2. 启动基础服务

在仓库根目录执行，确保 Docker 和 Ollama 已运行。

```powershell
docker compose -f deploy/docker-compose.yml up -d
docker compose -f deploy/docker-compose.yml ps
ollama pull qwen3-embedding:0.6b
```

等待 PostgreSQL、etcd、MinIO 和 Milvus 通过健康检查。PostgreSQL 首次使用空数据卷时会执行 [初始化脚本](deploy/postgres/init)，创建业务表并写入 12 款示例产品。已有数据卷不会自动重跑初始化脚本。

### 3. 启动后端

```powershell
Set-Location agent-service
uv sync --frozen
uv run python -m app.main
```

在新终端执行 `Invoke-RestMethod http://127.0.0.1:8001/healthy`，预期返回 `status = ok`。可在 [FastAPI 接口文档](http://127.0.0.1:8001/docs) 查看请求结构。

### 4. 启动前端

在另一个终端从仓库根目录执行。

```powershell
Set-Location frontend
npm ci
npm run dev
```

打开 [保险商城](http://localhost:5173/)，注册并登录后进入 [智能顾问](http://localhost:5173/advisor)。可以先浏览产品、创建会话和测试寒暄。体验带原文引用的条款问答前，需要完成知识库入库。

## 构建条款知识库

仓库包含产品目录和标注题集，原始条款 PDF 需自行准备。请使用有权处理的资料，解析与整理过程中会向 MinerU 和配置的模型服务发送内容，并可能产生费用。

1. 执行下方命令列出在售产品所需的 PDF 文件名。多款产品可能共用一份文件。
2. 将文件放入 `agent-service/data/raw/kb/`，文件名与 `products.clause_name` 完全一致。
3. 运行入库脚本。脚本会逐款替换旧索引和条款章节，建议先在开发数据库验证。

```powershell
# 在仓库根目录查询默认数据库
docker compose -f deploy/docker-compose.yml exec postgres psql -U insurance -d insurance -c "SELECT DISTINCT clause_name FROM products WHERE status = 'active' ORDER BY clause_name;"

# 准备好 PDF 后执行
Set-Location agent-service
uv run python scripts/ingest_rag.py
```

脚本用 MinerU 解析 PDF，按 Markdown 标题划分章节。父块写入 PostgreSQL，子块写入 Milvus 的 `insurance_collection`。默认使用 1024 维向量、中文 BM25 和 `gte-rerank-v2` 重排。

## 评测结果

一次完整的本地评测覆盖 20 道业务题和 100 道条款题，执行错误为 0。该次对话和评审均使用 `qwen3.8-flash`，与当前默认模型不同。

| 指标 | 结果 | 统计范围 |
| --- | ---: | --- |
| 工具选择及关键参数准确率 | 97.41% | 113 / 116 个需调用工具的任务 |
| 任务完成率（按规则） | 95.83% | 115 / 120 个任务 |
| 条款回答引用覆盖率 | 97.00% | 97 / 100 条回答 |
| 引用准确率 | 99.56% | 225 / 226 次已复核引用 |
| 回答忠实度 | 98.60% | 351 / 356 条已复核事实有依据 |
| 幻觉率 | 1.40% | 5 / 356 条已复核事实缺少依据 |

100 条条款回答中，模型成功复核 93 条，另有 7 条评审失败。最后三项只统计成功复核的样本，属于模型评审估计值。对比不同版本时，请固定题集、条款版本和评审模型。

### 运行测试与评测

在配置好环境的 `agent-service` 目录执行。默认单元测试使用本地模型替身。Agent 评测需要已入库的知识库，并会消耗模型和重排服务额度。

```powershell
uv run python -m unittest discover -s tests -v
uv run python -m evals agent --limit 3
uv run python -m evals agent --judge-model
```

结果保存在 `agent-service/evals/reports/`。逐题记录可能包含原文和模型回复，仅保存在本地。更多选项见 [评测说明](agent-service/evals/README.md)。

## 开发文档

| 入口 | 内容 |
| --- | --- |
| [智能顾问](agent-service/app/agents) · [业务接口](agent-service/app/modules) | 意图路由、工具调用、会话、登录和方案管理 |
| [条款检索](agent-service/app/rag) · [检索算法笔记](docs/retrieval-algorithms-explained.md) | 文档切分、入库、混合检索与重排 |
| [跨会话记忆](docs/advisor-memory.md) | 画像确认、按账号隔离、版本冲突与集成测试 |
| [前端](frontend/README.md) | Vite 代理配置、开发与构建 |
| [后训练数据准备](agent-service/post_training/README.md) | 校验示例并导出 SFT、DPO 数据，未包含训练后的模型权重 |
