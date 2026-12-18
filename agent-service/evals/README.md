# 安心保量化评测

在 `agent-service` 目录下执行。开发环境使用项目的 Python 3.14 和现有 `.env`。查看命令、离线复算无需调用模型。首次安装依赖可运行 `uv sync --frozen`。

```powershell
.\.venv\Scripts\python.exe -m evals --help
.\.venv\Scripts\python.exe -m evals intent
.\.venv\Scripts\python.exe -m evals retrieval
.\.venv\Scripts\python.exe -m evals agent
.\.venv\Scripts\python.exe -m evals perf --concurrency 2 --requests 20 --warmup 2
```

每次运行在 `evals/reports/<UTC时间>-<命令>/` 输出 `report.md`、`summary.json` 和逐条记录 `run.json`。缺少分母的分数为 `null`。比例使用 0 至 1，检索差值使用百分点。采集过程中有执行错误、评审失败或无法定位的标注时，报告会保留并返回非零退出码。答错题目计入分数。

## 采集条件

| 命令 | 数据和依赖 |
| --- | --- |
| intent | 40 条自编意图样本，每类 8 条。调用项目的规则和模型路由。 |
| retrieval | 20 道条款题。需要已入库的 PostgreSQL 父块、Milvus 子块、Ollama 向量模型和已配置的 GTE 重排序服务。 |
| agent | 8 个业务任务和同一组 20 道条款题，调用项目主图、模型和工具。使用独立的内存检查点，保存任务到确认卡为止。 |
| perf | 需要启动后端。默认连接 http://127.0.0.1:8001，可用 `--base-url` 指定服务根地址。交互输入评测账号的 access_token，或从环境变量 `EVAL_ACCESS_TOKEN` 读取。 |

前三个命令支持 `--limit 3` 小批量采集和 `--cases 文件路径` 替换题集。所有采集命令支持 `--timeout 90`。模型、重排和接口调用会消耗相应的服务额度。使用合成问题，报告包含模型回答和检索原文。

## 计分口径

- 意图。规则命中的寒暄映射为 chitchat。Accuracy 为正确条数除以全部样本数。对标准标签及预测标签的并集，逐类以 2TP / (2TP + FP + FN) 求 F1，再取算术平均。模型调用失败计为错误，避免被判为正确的 fallback。
- 检索。产品 ID 对应 `deploy/postgres/init/01-init-biz-schema.sql`。题目中的 `pages` 是本地条款 PDF 的物理页码，从 1 起算。`evidence` 是对应原文片段，去除空白和标点后在该产品的 PostgreSQL 父块内定位。每个片段必须唯一命中。UUID 重建时可重新定位。匹配不到或命中多处时查看 `label_error`，按当前入库版本核对原文再评。
- 对照方式。三组均限定同一产品，取前 5 个子块并按首次出现顺序去重父块。纯向量检索 dense 字段。混合组的 dense 与 BM25 各取 10 个候选，以 RRF 融合。重排组直接调用业务检索器，使用 GTE 对两路候选重排。三组均有结果记录的题才参与对比，合法空结果计零分。
- 排名指标。以已标注的相关父块为准，Recall@5 是命中数除以相关父块总数，MRR@5 取首个相关父块排名的倒数，无命中取 0。nDCG@5 使用二元相关性和 1/log₂(排名+1) 折损，再除以理想排序得分。三者均按题平均。
- Agent。工具准确率以需要工具的任务为分母，检查工具名及产品 ID、险种、查询参数等关键字段。任务完成率以所有任务为分母。推荐必须调用候选工具并提及返回的产品，保存必须中断并展示目标产品，寒暄应直接回复。条款题要求查对产品、回答命中约定关键词、引用可解析且引用的章节覆盖标注原文。任务完成率是规则分。
- 性能。使用独立会话发送同一个问题。预建会话、预热和清理排除在计时窗口之外。首段文字耗时从发起 POST 到客户端收到第一段非空 message，包含网络与路由耗时。完成延迟截至收到 done 和 [DONE]。P50/P95 对成功请求使用最近秩法。成功吞吐量按成功数除以整批墙钟时间计算，错误、超时及提前断流另计。评测结束会清理此次创建的临时会话。用 `--prompt` 固定问题，分别记录不同并发度的结果。

## 复核条款回答

在 `run.json` 的 `rows[].calls` 中可以对照 `match_product_name` 收到的产品名、工具返回的数据库 ID 和 `query_product_clause` 使用的 ID。匹配到错误产品或条款调用被拒绝时，工具选择和参数判为错误。历史报告仍可离线复算。

默认自动统计引用编号是否存在且匹配产品。引用准确率衡量来源是否支持所标注的表述，需要额外复核。单独使用 `--judge-model` 时，评审和业务共用 `CHAT_MODEL`，也可以显式指定同一百炼服务上的其他评审模型。省略整个选项可跳过语义评审，节省额度。

```powershell
uv run python -m evals agent --judge-model
.\.venv\Scripts\python.exe -m evals agent --judge-model "评审模型名"
```

也可以复制 `run.json`，对照每条记录中的 `answer`、`sources` 和 PDF，把条款题的 `review` 从 null 改为以下结构。示例假设回答包含两条事实、两次引用。

```json
{
  "method": "human",
  "claims": [
    {"text": "第一条具体事实", "supported": true},
    {"text": "第二条具体事实", "supported": false}
  ],
  "citations": [true, false]
}
```

`claims` 覆盖全部可核实事实，包括缺少引用的事实。原文无法支持、与原文矛盾或缺少关键前提时判为 false。`citations` 按每一次 [ref-001] 等引用出现的顺序逐个填写。没有引用时填空数组。重复编号指向不同条款时判为无效。修改后可离线复算。

```powershell
.\.venv\Scripts\python.exe -m evals score .\reviewed.json
```

引用准确率 = 有效且支持对应表述的引用次数 / 已复核引用总次数。回答忠实度 = 有依据的事实数 / 已复核事实数。这里将幻觉率定义为无依据事实占比，与忠实度互补。报告同时记录非空回答数、带引用回答数、复核来源及覆盖量。引用真实性、回答忠实度和按题完成率分别解读。对外使用时注明自编题集、样本量、模型和评审方式。
