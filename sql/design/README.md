# Maritime-RAG 数据库表结构改进方案

这是一套根据当前代码设计的 PostgreSQL 表结构，统一放在 `schema_v2.sql` 中。目标是让资料版本、向量快照、会话任务和评测结果都能追溯，并减少跨批次重复存储的向量。

**当前状态：设计与 SQL 约束验证完成，尚未迁移业务数据，尚未修改运行代码。** 当前程序继续读取 `maritime_rag` 和 `data/chat/sessions.sqlite3`。新的 SQL 使用独立 schema `maritime_rag_v2`，不是可直接替换现有数据库的兼容补丁。

## 1. 当前系统与改进目标

代码依据：`src/storage/import_vectors.py`、`database.py`、`conversation_store.py`，以及 `src/rag/search.py`、`src/ui/chat_server.py`、`src/evaluation/` 和 `src/tools/maritime_tools.py`。

| 当前情况 | 改进设计 | 直接用途 |
| --- | --- | --- |
| PostgreSQL 有 6 张业务表和迁移记录表；旧 `documents.document_id` 是来源内容摘要 | 区分稳定的逻辑文档和具体内容版本 | 同一法规的修订版不会被误当成毫无关联的资料 |
| 标题、文件名、人工别名不能形成统一的数据关联 | `documents` + `document_aliases` | `COLREGs`、中文标题、数字文件名可指向同一资料；歧义仍保留 |
| 切块主要记录 chunker 版本，完整配置没有独立实体 | `chunk_sets` | 相同 PDF 使用不同分块大小、解析配置时可同时保留 |
| 每个入库批次保存一份完整向量 | `embedding_vectors` + `run_chunks` | 未改变的实际向量输入可跨批次复用 |
| 图片主要保存路径 | `document_assets` + `chunk_assets` | 明确文件位置、校验值、归属和引用；仍可使用现有文件存储 |
| 会话在 SQLite，运行任务和幂等请求在内存 | `chat_sessions` + `chat_turns` | 为重启后识别中断任务、恢复请求状态提供持久化基础 |
| 工具和引用包含在整段回答 JSON 中 | `tool_calls` + `turn_citations` | 可以单独检查失败工具和具体引用 |
| 检索评测主要保存 JSON/CSV | 检索与评测共用请求、命中表 | 比较三种策略，保留失败和零结果，避免耗时重复统计 |

这些是数据模型改进，不代表检索准确率已经提升。分词、关键词构造、双语扩展、RRF 和 rerank 仍由现有检索逻辑负责。

## 2. 表清单与关键字段

共 21 张表，可分阶段接入。字段类型、默认值、检查约束和全部索引以 `schema_v2.sql` 为准；下面列出主要业务字段。

### 2.1 资料和检索核心：11 张

| 表 | 关键字段 | 职责 |
| --- | --- | --- |
| `documents` | `document_id UUID`、`catalog_key`、`canonical_title`、`source_type`、`authority` | 稳定的资料身份，例如某份指南或某条通函，不随文件内容变化 |
| `document_aliases` | `document_id`、`alias`、`normalized_alias` | 中文名、英文名、简称、法规编号；同一别名可属于多份资料 |
| `document_versions` | `version_id`、`document_id`、`source_uri`、`source_file`、`version_label`、`publication_status`、生效日期 | 某一版真实来源内容，保留原始标题、作者和来源 |
| `document_assets` | `asset_id`、`version_id`、`asset_kind`、`storage_backend`、`storage_uri`、`content_sha256` | 原 PDF、解析 JSON、Markdown、图片和公式原图等产物 |
| `chunk_sets` | `chunk_set_id`、`version_id`、解析/切块配置、tokenizer 身份、`status` | 一份内容在一套完整配置下生成的切块集合 |
| `chunks` | `chunk_id`、`chunk_set_id`、`version_id`、`chunk_index`、`text`、`embedding_text`、页码、`search_tsv` | 不可变的检索文本，数据库校验实际输入摘要 |
| `chunk_assets` | `chunk_id`、`asset_id`、`version_id`、`role` | 切块与图片、公式、扫描页的多对多关系 |
| `embedding_models` | `model_id`、`model_identity`、`inference_config`、维度和归一化参数 | 完整的向量空间身份，不只存一个模型名称 |
| `embedding_vectors` | `(model_id, embedding_text_sha256)`、`embedding vector(1024)` | 可复用的向量值，相同身份与输入只存一份 |
| `embedding_runs` | `run_id`、`model_id`、`status`、`is_current`、`expected_rows`、`manifest` | 一次完整的可发布知识库快照 |
| `run_chunks` | `run_id`、`model_id`、`chunk_id`、输入摘要、`vector_row` | 指定快照包含哪些切块及其对应向量 |

当前 BGE-M3 配置继续使用 1024 维、归一化、内积检索。未来更换维度时应另建向量表或独立迁移；不要为了通用性放弃维度约束。

`version_id` 可沿用旧文档摘要；`document_id` 是新增的逻辑 UUID。文件名只作来源属性，不作为跨版本、跨评测的主键。法规是否已失效需要人工或可信来源核实，不能靠文件修改时间推断。

### 2.2 聊天和工具：4 张

| 表 | 关键字段 | 职责 |
| --- | --- | --- |
| `chat_sessions` | `session_id`、`title`、创建/更新时间 | 一段聊天会话 |
| `chat_turns` | `turn_id`、`session_id`、`turn_no`、`request_id`、`question`、`task_state`、`result_payload`、worker 和租约时间 | 一次请求、任务执行状态和最终回答；保留原始 JSON 便于兼容 |
| `tool_calls` | `tool_call_id`、`turn_id`、`call_no`、MCP 服务/工具名、参数、结果、状态、耗时起止 | MCP 执行记录，包括失败、中断和取消 |
| `turn_citations` | `turn_id`、`source_label`、`run_id`、`chunk_id`、`quote`、`source_snapshot` | 回答引用，支持知识库、网页和工具证据 |

一次 UI 请求对应一个 `chat_turns`，不额外引入独立 messages 表。这样更接近现有“问题 + 完整回答”的接口。后续确需逐 token 持久化或多代理消息时再增加消息/事件表。

### 2.3 检索与评测：6 张

| 表 | 关键字段 | 职责 |
| --- | --- | --- |
| `retrieval_queries` | `query_id`、`run_id`、`turn_id` 或评测关联、原问题、词法查询、策略、参数、状态、`elapsed_ms` | 一次实际检索；零命中也有一行 |
| `retrieval_hits` | `query_id`、`rank`、`chunk_id`、双路排名/分数、融合分数、`manual_relevant` | 每条命中，保留 Top-K 比较和人工标注 |
| `evaluation_sets` | `dataset_id`、`dataset_key`、`version`、`content_sha256` | 题库身份和版本 |
| `evaluation_questions` | `question_id`、`dataset_id`、`external_id`、问题、分类、`annotation_state` | 题目与标注完整性；不同版本的 `Q001` 不混用 |
| `evaluation_evidence` | `question_id`、`version_id`、可空 `chunk_id`、页码、原文、标注人 | 已确认的标准证据，以具体来源版本和原文为基础 |
| `evaluation_runs` | `evaluation_run_id`、`dataset_id`、`run_id`、配置、代码版本、汇总 | 固定题库版本、固定知识库快照的一轮评测 |

`evaluation_runs.config` 保存 strategies、top_k、candidate_k、双语扩展、RRF 参数、rerank、冷热启动处理等设置。相同问题的不同参数实验分属不同 evaluation_run，同一实验的重复运行使用 `repeat_no`。

## 3. 关系图

```mermaid
erDiagram
    documents ||--o{ document_aliases : "别名"
    documents ||--o{ document_versions : "内容版本"
    document_versions ||--o{ document_assets : "来源文件与图片"
    document_versions ||--o{ chunk_sets : "解析和切块配置"
    chunk_sets ||--o{ chunks : "块序号"
    chunks ||--o{ chunk_assets : "图文关联"
    document_assets ||--o{ chunk_assets : "同一来源版本"
    embedding_models ||--o{ embedding_vectors : "同一向量空间"
    embedding_models ||--o{ embedding_runs : "快照"
    embedding_runs ||--o{ run_chunks : "成员"
    chunks ||--o{ run_chunks : "文本"
    embedding_vectors ||--o{ run_chunks : "复用向量"
    chat_sessions ||--o{ chat_turns : "问答"
    chat_turns ||--o{ tool_calls : "调用"
    chat_turns ||--o{ turn_citations : "引用"
    run_chunks ||--o{ turn_citations : "固定来源快照"
    chat_turns o|--o{ retrieval_queries : "检索"
    evaluation_sets ||--o{ evaluation_questions : "题目"
    evaluation_questions ||--o{ evaluation_evidence : "标准证据"
    evaluation_sets ||--o{ evaluation_runs : "评测批次"
    evaluation_runs o|--o{ retrieval_queries : "每题每策略"
    retrieval_queries ||--o{ retrieval_hits : "排名"
    run_chunks ||--o{ retrieval_hits : "所属快照"
```

核心链路：**资料 → 内容版本 → 切块集合 → 切块 → 快照成员 → 可复用向量**。引用和评测都关联到实际快照中的切块。

## 4. 写入、发布、检索规则

### 4.1 导入与发布

1. 识别逻辑资料和内容版本；相同文件内容重复导入复用已有版本，不按文件名覆盖。
2. 用版本 ID、解析器/切块器版本、完整配置、tokenizer 身份和标题上下文生成 `chunk_set_id`。配置采用固定的规范化 JSON 序列化后求 SHA-256。
3. 创建 loading 切块集合，插入 chunks、assets 和关联，再校验数量和连续索引，标记 ready。
4. 新 `chunk_id` 应包含 `chunk_set_id + chunk_index + embedding_text_sha256` 等不可变身份。不要直接覆盖同 ID 的正文。
5. 创建 loading 的 embedding_run。先写入或核实已有向量，再写 run_chunks。
6. 使用现有入库校验思想逐一检查 manifest、模型身份、文件摘要和实际向量值。唯一键冲突只表示“已有记录”，不表示内容一定正确。
7. 在事务中执行 `SELECT maritime_rag_v2.publish_run(:run_id)`。它检查数量、连续行号、切块集合状态和同一文档版本的配置一致性，然后切换当前快照。

SQL 防止未完成批次发布、ready 成员变动以及多个当前快照。发布函数使用事务级 advisory lock；正式运行角色应只允许通过发布入口切换 `is_current`，不授予随意改表的管理权限。一次长检索仍需像现有代码一样在只读一致性快照中固定 run_id。

切块和向量记录不可修改；已 ready 的切块集合不可修改。该草案保守保留这些历史记录，尚未提供自动垃圾回收器；清理需要先核对引用、评测和旧批次的保留范围。

### 4.2 检索索引和去重的取舍

- FTS 在 chunks 上建立 GIN 索引，继续由查询预处理保留 Rule 5 等编号并做必要的双语扩展。更换表结构本身不解决跨语言词项问题。
- embedding_vectors 建立 HNSW 内积索引。检索必须连接 run_chunks，限制到固定 run_id 和 model_id，再应用文档/版本过滤。
- 共享向量可能对应多个切块。取出向量候选后，必须展开当前快照中的全部对应切块，并按最终切块数量裁剪，不能把“向量 Top-K”当成“切块 Top-K”。
- 不能先在全部历史向量中取 Top-K，再事后过滤当前快照。HNSW 应有候选扩展和 exact 回退，默认先保留现有 exact 行为作为对照。
- 共享向量会增加一次关联，是否更快需实测，不能仅因表更规范就宣称性能提升。若只有一个快照，空间收益也可能有限。

下面是用小语料精确检索的 SQL 形状，`:query_vector` 等是说明性参数，不是 psql 可直接运行的语法：

```sql
WITH eligible AS MATERIALIZED (
    SELECT r.chunk_id, v.embedding
    FROM maritime_rag_v2.run_chunks r
    JOIN maritime_rag_v2.embedding_vectors v
      ON v.model_id = r.model_id
     AND v.embedding_text_sha256 = r.embedding_text_sha256
    WHERE r.run_id = :pinned_run_id
      AND r.model_id = :pinned_model_id
)
SELECT chunk_id, -(embedding <#> :query_vector::vector) AS dense_score
FROM eligible
ORDER BY embedding <#> :query_vector::vector, chunk_id
LIMIT :candidate_k;
```

生产查询还需连接 chunks/document_versions 添加过滤和来源信息；pgvector 扩展不在默认 search_path 时，要像现有代码一样设置扩展 schema。

### 4.3 聊天的并发和删除

- `(session_id, request_id)` 唯一。同 ID 重试先读已有记录，并核对 question，不能直接覆盖旧问题。
- 同一会话最多一个 queued/running/cancelling 任务，由部分唯一索引保证。全局最多两个任务仍由调度器管理。
- 创建新轮次时锁定会话行，分配递增 turn_no；工作线程领取任务、写 worker_id、续租，不能只靠 UI 状态。
- 完成回答、引用和任务终态应在同一事务保存。`result_payload` 保留现有接口字段，单独字段用于查询。
- 运行中的任务会阻止删除该轮或整个会话。取消先请求 worker 停止，确认后写 cancelled；不能只删除数据库任务行来假装停止执行。
- 重启后只处理**租约已过期**的任务，将其标记 interrupted，并向 UI 返回中断状态。不自动重发已发生外部调用的请求。
- 删除已结束会话时，问答、工具、引用及其检索日志一并级联删除；知识库资料不会被会话删除。
- 清空会话只删除该会话问答，保留会话行，并重置标题。标题和 updated_at 由会话存储层在同一事务更新，DDL 不自动维护更新时间。

持久化字段是恢复能力的基础，真正实现还需修改 ConversationStore、ChatApplication 和调度逻辑；单独建表不会让当前内存任务自动恢复。

## 5. 评测口径

每次检索先记录 retrieval_queries，结束后写 elapsed_ms 和状态，再记录各条命中。没有结果时也保存一次完整的检索记录。

```sql
-- 每次检索只计一次耗时，包含成功零结果，失败单独统计。
SELECT q.requested_strategy,
       count(*) AS requests,
       count(*) FILTER (WHERE q.state = 'failed') AS failures,
       count(*) FILTER (WHERE q.state = 'complete' AND NOT EXISTS (
           SELECT 1 FROM maritime_rag_v2.retrieval_hits h WHERE h.query_id = q.query_id
       )) AS zero_results,
       avg(q.elapsed_ms) FILTER (WHERE q.state = 'complete') / 1000.0 AS avg_seconds
FROM maritime_rag_v2.retrieval_queries q
WHERE q.evaluation_run_id = :evaluation_run_id
GROUP BY q.requested_strategy;
```

评分服务仍需执行以下规则：

- 题库发布为不可变版本；已有评测使用的题目/金标准有修订时建立新 dataset version。当前 SQL 约束版本与题目归属，题库冻结和版本复制由应用/导入流程负责。
- `source_hints` 只是提示，不是标准答案，不能用“文件名包含提示”直接判断正确。
- `manual_relevant = NULL` 表示没标注，不能当作 false。没有完整标准证据时 Recall 保留 NULL，不能用零结果率替代准确率。
- Precision@K 只取 `rank <= K`；需要清楚说明分母采用 K 还是实际返回数量。SQL 拒绝超过 top_k 的排名，连续性由写入服务校验，不强制一轮完成时必须有 K 条。
- Recall 按已确认的证据集合计算；如果多块共同覆盖同一条证据，应按证据编号去重，不能机械按块数求 Recall。
- negative 是人工确认的无证据样本，用拒答/无证据误召回等指标单列，不把零金标准当作 Recall=0 或 1。
- 评测开始固定 dataset_id、run_id、配置和代码版本。当前批次随后切换时，继续检索原已固定批次，而不是混入新批次。
- 新切块配置产生新 chunk_id 时，以来源版本、页码和原文复核金标准映射；无法映射的题目不能默认为错误。

如果后续评测模型回答，可继续在 evaluation_runs.summary 和报告文件中保存生成评分；需要逐题多模型实验时再独立增加 generation_evaluations，当前不把未使用的评分类别塞入核心表。

## 6. 旧数据如何迁移

| 旧来源 | 新结构 | 处理要求 |
| --- | --- | --- |
| `maritime_rag.documents` | documents + document_versions | 旧 document_id 作为 version_id；按人工确认的文档身份归组，不能只看标题或文件名相似就合并 |
| 旧标题、人工别名 | document_aliases | 保留歧义和中文规范名；以往配置已被删除的别名需要重新确认，不猜测恢复 |
| `document_assets`、原 PDF/Markdown/JSON 路径 | document_assets | 文件存在时计算摘要；路径缺失如实记录在 metadata，不能声称内容已入库 |
| `chunks` 与各批次关联 | chunk_sets + chunks + chunk_assets | 恢复完整配置；无法恢复则按旧 run+document 建 legacy 集合并标记未知配置 |
| `embedding_models` | embedding_models | 原 model_id、model_identity 与推理配置原样核对，保留身份算法 |
| `embedding_runs` | embedding_runs | 保留 manifest、run_id 和原行号，先 loading 校验完整后发布 |
| `chunk_embeddings` | embedding_vectors + run_chunks | 按 model_id+输入哈希分组去重，并逐值比较向量；相同键的向量不同则停止该组迁移，不能任意取第一条 |
| SQLite sessions/turns | chat_sessions + chat_turns | 保留会话身份与顺序，旧 32 位 hex UUID 可解析为 UUID；旧轮次使用稳定的 legacy request_id |
| 回答 JSON | result_payload + tool_calls + turn_citations | 原始 JSON 完整保留；引用能定位才建立关联，旧网页/工具引用保存快照，无法证实的验证状态为 unverified |
| 题库 JSON 与评测 CSV | evaluation_* + retrieval_* | 校验题库版本、问题文本、批次、排名、重复行和耗时；没有运行身份的旧结果只作历史报告，不能伪造关联 |

**chunk_id 不能保证原样保留。** 旧切块可能在不同集合中复用同一个 ID，新设计需要按集合生成新 ID。迁移时建立 `(old_run_id, old_chunk_id) → new_chunk_id` 映射，同时转换引用和评测；因 embedding_text 和 model_id 不变，已有向量可复用，通常无需重新推理。切块文本或模型身份改变时必须另行处理。

迁移按“先写新结构 → 逐批核对数量、哈希、向量及来源 → 对照同一批次的检索结果 → 切换代码 → 保留旧库作为回退”的顺序执行。SQLite 只有已保存轮次，无法从中恢复已经丢失的内存任务和 request_id。

现有数据库检查时只应用了 001、002；003 是已有的独立历史约束迁移。本设计不替代或隐式执行它。原迁移文件不能因为新 SQL 已合并就删除，否则现有迁移版本校验会报错。

## 7. 分阶段落地

1. **先完善资料身份和快照**：接入 11 张核心表，修改 import_vectors、SearchEngine、图片/来源读取；先验证 exact、lexical、hybrid 的结果，再评估向量去重的空间收益。
2. **再迁移聊天**：实现 PostgreSQL ConversationStore、租约、持久化 request_id、事务化保存和会话删除，完成后再切换 UI 存储。
3. **最后接入检索与评测记录**：修改检索入口和离线评测写入；CSV/JSON 保留为导出格式。

当前单用户本地应用不需要额外的用户、组织、权限、租户、计费表。港口、AIS 和天气仍由现有 CSV 工具读取；当前数据量下不强行迁移。后续查询量增大时可另加：

| 可选业务表 | 主要字段与索引建议 |
| --- | --- |
| `ports` | port_id、UN/LOCODE、name、国家、经纬度、来源、数据时间；UN/LOCODE 有值时唯一，名称不是唯一键 |
| `ais_positions` | mmsi、observed_at、来源、lat/lon、sog/cog；按 `(mmsi, observed_at, source)` 唯一，时间+MMSI 索引 |
| `weather_observations` | station_id、observed_at、source、气象值及单位；按站点+时间+来源唯一，保留观测时间和抓取时间 |

这些可选表不在本次 21 张表的 DDL 中，也不会让现有工具自动获得实时数据。

## 8. 验证与使用

文件：

- `schema_v2.sql`：统一建表 SQL，含外键、唯一约束、GIN/HNSW 索引、不可变数据及发布检查。
- `verify_schema.py`：用独立随机 schema 和合成数据验证 SQL；无论成功或失败都会回滚。使用项目现有 DB_* 配置，不打印密钥、不调用模型、不调用外部工具。

```powershell
python -B sql/design/verify_schema.py
```

验证目标环境为实际连接到的 PostgreSQL 17.6、pgvector 0.8.7，已通过 39 项检查并确认全部回滚。验证涵盖全部 21 张表的创建、文本哈希、向量复用、模型/来源外键、发布失败回滚、会话幂等与删除、评测版本隔离、未标注值和零结果耗时。它验证结构与关键约束，不代表已有应用完成适配，也不代表真实语料上的性能与检索质量已评估。

`schema_v2.sql` 自带一个事务，不使用 `IF NOT EXISTS` 掩盖半成品结构；目标 schema 已存在时会失败。验证器会换成随机 schema 并移除最外层提交，最后检查回滚后 schema 已不存在。正式新建结构需要另行部署该 SQL；现有 `python src/run.py database` 只读取 sql 顶层的编号迁移，不会自动执行 design 子目录。
