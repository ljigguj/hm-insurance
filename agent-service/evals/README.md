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
| retrieval | 默认 100 道条款题。需要已入库的 PostgreSQL 父块、Milvus 子块、Ollama 向量模型和已配置的 GTE 重排序服务。 |
| agent | 默认 120 题，包括 20 道业务题和 100 道条款题。使用独立的内存检查点，保存任务到确认卡为止。 |
| rejudge | 读取已有 Agent 的 run.json，只调用评审模型。可用 --dry-run 预览，无需启动业务服务或数据库。 |
| score | 只根据已有工具记录、回答和复核结论离线计分，不调用任何模型。 |
| perf | 需要启动后端。默认连接 http://127.0.0.1:8001，可用 `--base-url` 指定服务根地址。交互输入评测账号的 access_token，或从环境变量 `EVAL_ACCESS_TOKEN` 读取。 |

前三个命令支持 `--limit 3` 小批量采集和 `--cases 文件路径` 替换题集。所有采集命令支持 `--timeout 90`。模型、重排和接口调用会消耗相应的服务额度。使用合成问题，报告包含模型回答和检索原文。

## 选择评测范围

原始题集仍在 `data/tasks.jsonl` 和 `data/clauses.jsonl`。新增两份 `*_extra.jsonl` 包含 12 道业务题和 80 道条款题，覆盖 12 款产品。完整题集和原基线的题集指纹不同，比较优化效果时请使用同一题集。

```powershell
# 复跑与历史报告相同的 28 道题，使用当前的业务代码和评审规则
uv run python -m evals agent --baseline --judge-model
# 单独跑原有的 20 道检索题
uv run python -m evals retrieval --baseline
# 先做 4 道澄清题
uv run python -m evals agent --case-id a09 a10 a11 a12
# 全量 120 道，最多另评审 100 条回答
uv run python -m evals agent --judge-model
```

澄清题检查工具返回的 ambiguous 或 not_found、产品关键词及追问内容，不能跳过匹配或擅自查条款。多险种推荐需要分别提到各险种查询返回的产品。条款题的页码指原 PDF 物理页；数据库中的父块需与当前入库版本一致。两款产品共用同一份 PDF 时，仍按产品 ID 分开评分。

## 计分口径

- 意图。规则命中的寒暄映射为 chitchat。Accuracy 为正确条数除以全部样本数。对标准标签及预测标签的并集，逐类以 2TP / (2TP + FP + FN) 求 F1，再取算术平均。模型调用失败计为错误，避免被判为正确的 fallback。
- 检索。产品 ID 对应 `deploy/postgres/init/01-init-biz-schema.sql`。题目中的 `pages` 是本地条款 PDF 的物理页码，从 1 起算。`evidence` 是对应原文片段，去除空白和标点后在该产品的 PostgreSQL 父块内定位。每个片段必须唯一命中。UUID 重建时可重新定位。匹配不到或命中多处时查看 `label_error`，按当前入库版本核对原文再评。
- 对照方式。三组均限定同一产品，取前 5 个子块并按首次出现顺序去重父块。纯向量检索 dense 字段。混合组的 dense 与 BM25 各取 10 个候选，以 RRF 融合。重排组直接调用业务检索器，使用 GTE 对两路候选重排。三组均有结果记录的题才参与对比，合法空结果计零分。
- 排名指标。以已标注的相关父块为准，Recall@5 是命中数除以相关父块总数，MRR@5 取首个相关父块排名的倒数，无命中取 0。nDCG@5 使用二元相关性和 1/log₂(排名+1) 折损，再除以理想排序得分。三者均按题平均。
- Agent。工具准确率以需要工具的任务为分母，检查工具名及产品 ID、险种、查询参数等关键字段。任务完成率以所有任务为分母。推荐必须调用候选工具并提及返回的产品，保存必须中断并展示目标产品，寒暄应直接回复。条款题要求查对产品、回答命中约定关键词、引用可解析且引用的章节覆盖标注原文。任务完成率是规则分。
- 性能。使用独立会话发送同一个问题。预建会话、预热和清理排除在计时窗口之外。首段文字耗时从发起 POST 到客户端收到第一段非空 message，包含网络与路由耗时。完成延迟截至收到 done 和 [DONE]。P50/P95 对成功请求使用最近秩法。成功吞吐量按成功数除以整批墙钟时间计算，错误、超时及提前断流另计。评测结束会清理此次创建的临时会话。用 `--prompt` 固定问题，分别记录不同并发度的结果。

## 排查推荐任务

在服务可用时，运行 `uv run python -m evals agent --case-id a01 a03` 只复跑两道推荐题。该命令调用业务模型，默认跳过语义评审。复算旧记录可用 `uv run python -m evals score <run.json路径>`，另存的新报告会更新逐题评分，但不会重新执行失败的任务。

推荐必须先按目标险种查询候选产品。允许额外匹配并核实条款，匹配 ID 必须属于已返回的候选，查条款时必须使用最近匹配到的 ID。旧报告缺少候选 ID 时，用候选全名核对匹配输入。拒绝调用、查询其他产品或调用保存工具均会使推荐任务判错。

每轮最多执行 6 次工具调用，重复的成功调用会被过滤。连续两次工具返回错误、需要澄清产品或完成保存处理时，顾问会关闭工具并生成最终答复。在 `rows[].advisor_stop_reason` 中查看停止原因，在 `rows[].calls` 中查看已发出的调用和候选 ID。超时或图执行异常时也会保留已采集的轨迹。

## 复核条款回答

在 `run.json` 的 `rows[].calls` 中可以对照 `match_product_name` 收到的产品名、工具返回的数据库 ID 和 `query_product_clause` 使用的 ID。匹配到错误产品或条款调用被拒绝时，工具选择和参数判为错误。历史报告仍可离线复算。

### 复用已有回答

将下方路径改为要复评的 Agent 报告。复评发送原问题、回答、引用顺序和目标产品资料。已有事实清单时还会发送待核实的事实文本。不会重新执行 Agent、查询知识库或发送旧评分、旧理由和标注答案。评审模型会消耗额度。若要评估修改后的顾问，需要重新运行 agent。

```powershell
$run = ".\evals\reports\20261221T081019935962Z-agent\run.json"
uv run python -m evals rejudge $run --dry-run
uv run python -m evals rejudge $run --case-id q08 q15
uv run python -m evals rejudge $run
uv run python -m evals rejudge $run --only-missing --limit 5
```

### 对比同一份回答

第三版评审默认沿用所选报告中的事实文本和顺序。模型只返回各序号的判断、理由和证据，缺项或乱序会标为评审失败。引用仍按回答中的每次出现逐条判断。新采集的回答先按独立结论拆分，适用条件与结论放在一起。已知旧清单漏掉某个结论、混入回答未提到的信息，或者手动编辑了旧版回答时，使用 `--resplit` 重新提取。新版报告使用回答指纹检查文本变更。旧版没有指纹，请保留未编辑的原报告。

```powershell
$run = ".\evals\reports\20261222T072454983523Z-rejudge\run.json"
# 只查看题号与固定事实数，不消耗额度
uv run python -m evals rejudge $run --dry-run
# 沿用原事实清单核查商品与条款的对应关系
uv run python -m evals rejudge $run --case-id q01 q02
# 需要重建事实清单时单独执行，会改变统计分母
uv run python -m evals rejudge $run --resplit --case-id q01 q02
```

每个来源保留 `product_id`、目录销售名 `product_name`、条款文件名 `clause_name`、章节路径和正文。旧报告缺少目录销售名时，`matched_names` 提供本轮匹配工具成功解析到同一产品 ID 的查询名，可能是简称。跨产品、歧义编号、被拒绝或未成功的匹配不能用来建立关联。文件名与销售名不同本身不构成扣分理由。名称映射只确认来源归属，具体权益、时间和例外仍需原文证明。

对单一产品且仅询问等待期、犹豫期或宽限期长度的提问，顾问尝试摘录唯一对应章节的完整定义及相关例外。命中时 `advisor_stop_reason` 为 `clause_excerpt`，不再发起最后一次模型调用。复杂提问或无法明确摘录时由模型继续处理。比较新旧回答时使用同一批题和同一评审版本，不要把复评旧回答的分数当成新顾问的效果。

默认按 CHAT_MODEL 复评，可传 `--judge-model 模型名`。只复评有回答且执行成功的条款题，保留 method 为 human 的人工结论。使用 `--only-missing` 只补评未复核或评审失败的条目，重试时应传入上次复评生成的新 run.json。没有待评题或使用 `--dry-run` 时不产生新目录。

原报告保持不变。新目录里的 `reviews.md` 展示逐项判断、理由和证据摘录。局部复评时，`summary.json` 中的 `quality` 统计全部可用复核，包含未改动的旧结论。`rejudged_quality` 仅统计当次所选回答。失败的条目会清除旧结论并记录 judge_error，避免旧分数冒充新结果。复评命令的退出码只反映本次评审是否成功，未选题目的历史错误仍保留在汇总里。

### 解读证据

新版 `review.claims[].evidence` 记录来源编号和连续原文，`review.citation_details` 逐次记录位置、编号、判断、理由和摘录。重复出现同一编号也会分开评判。`review.citations` 继续保存布尔值，兼容历史记录。程序检查摘录能否在对应来源中定位，忽略空白和全半角等字符差异。编号错位、支持结论缺失证据或摘录无法定位时，记录 InvalidReview 和 judge_error_detail。摘录可定位仍需结合语义判断是否真正支持回答。

### 采集时评审与人工复核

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
