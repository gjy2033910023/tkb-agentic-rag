# TKB Agentic RAG

面向中望软件技术知识库（TKB）的 Agentic RAG 示例项目。它把 LangGraph Agent、混合检索、意图路由、安全拦截和召回评测整合在一起，用于演示如何让大模型基于企业技术文档回答问题，并返回可追溯的来源。

知识库内容来自公开页面：

<https://confluence.zwcad.com/display/TKB/Technical+Knowledge+Base>

## 主要能力

- **LangGraph Agent 编排**：大模型自主决定检索关键词、检索轮次和最终回答。
- **混合检索**：BM25 + 向量召回，经 RRF 融合后使用 Cross-Encoder 精排。
- **产品过滤**：按 `product_family`、`product_line`、`product_tags` 过滤，避免跨产品误召回。
- **多轮检索**：证据不足时自动改写查询继续检索，默认最多 5 轮。
- **安全拦截**：正则匹配常见提示词注入和越狱表达，命中后直接返回固定安全回复。
- **意图路由**：使用大模型判断问题是否与中望软件相关，无关问题走拒答节点。
- **来源引用**：回答自动附带命中文档的标题和 URL。
- **召回评测**：内置 100 条模拟用户问题，以及完整的 Agent 召回测试脚本。
- **版本区分**：评测问题覆盖产品版本差异，包括同功能不同版本的操作对比。

## 架构

```text
用户问题
   |
   v
apply_guardrail（正则安全拦截）
   |
   +-- 命中 --> 固定安全回复
   |
   +-- 未命中
         |
         v
   intent_router（大模型意图识别）
         |
         +-- 无关 --> refuse_anwser --> 拒答
         |
         +-- 相关
               |
               v
         agent（Qwen）
               |
               +--> search_knowledge(query, top_k, product?)
               |          |
               |          +--> Qdrant 向量召回
               |          +--> BM25 词法召回
               |                   |
               |                   v
               |                RRF 融合
               |                   |
               |                   v
               |             Cross-Encoder 精排
               |                   |
               |                   v
               |             Top-K 证据页面
               |
               +--> 证据是否足够？
                      |
                      +-- 不足且未达上限 --> 再次检索
                      |
                      +-- 足够或达到上限 --> 最终回答 + 来源
```

Agent 默认最多检索 5 轮。达到上限后，程序会要求模型基于已有证据直接回答。

## 项目结构

```text
agent_pipeline.py             LangGraph 主流程与命令行入口
nodes/
  apply_guardrail.py          提示词注入安全拦截
  intent_router.py            中望软件相关意图识别
  refuse_anwser.py            无关问题拒答
tools/
  search_query.py             混合检索工具 search_knowledge
ingest_title_vectors.py       构建 Qdrant 标题向量库
build_answer_text.py          清洗 Confluence 页面正文并写入 answer_text
tag_products.py               根据页面路径补充产品标签
eval/
  generate_questions.py       合成评测问题
  test/test_agent_recall.py   测试 Agent 召回能力
  data/                       100 条评测问题及统计
.env.example                  环境变量模板
requirements.txt              Python 依赖
LICENSE                       MIT License
```

## 环境要求

- Python 3.10+
- Qdrant 服务
- Qwen / DashScope API Key
- 本地已缓存的 BGE 向量模型
- 本地已缓存的 Cross-Encoder 精排模型

创建虚拟环境并安装依赖：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

如果机器上已有 PyTorch 和 Transformers，可以复用系统包以加快安装：

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 配置

```bash
cp .env.example .env
```

至少填写 Qwen API Key：

```dotenv
QWEN_API_KEY=your-key
```

默认使用 DashScope 的 OpenAI 兼容接口和 `qwen-plus` 模型。需要切换模型或网关时，修改：

```dotenv
QWEN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
QWEN_MODEL=qwen-plus
```

主要配置项：

| 变量 | 说明 | 默认值 |
| --- | --- | --- |
| `QDRANT_URL` | Qdrant 地址 | `http://127.0.0.1:6333` |
| `QDRANT_COLLECTION` | 向量集合名 | `tkb_title_baseline` |
| `EMBEDDING_MODEL` | 标题向量模型 | `BAAI/bge-small-zh-v1.5` |
| `RERANK_MODEL` | Cross-Encoder 精排模型 | `mixedbread-ai/mxbai-rerank-xsmall-v1` |
| `MAX_SEARCHES` | Agent 最大检索轮次 | `5` |
| `DEFAULT_TOP_K` | 工具默认返回条数 | `5` |
| `VECTOR_CANDIDATES` | 向量召回候选数 | `30` |
| `BM25_CANDIDATES` | BM25 召回候选数 | `30` |
| `RERANK_CANDIDATES` | 精排候选数 | `10` |
| `INTENT_LLM_API_KEY` | 意图识别模型 Key，留空复用主模型 | 空 |
| `INTENT_LLM_BASE_URL` | 意图识别模型地址，留空复用主模型 | 空 |
| `INTENT_LLM_MODEL` | 意图识别模型名，留空复用主模型 | 空 |
| `CONFLUENCE_BASE` | 页面链接和附件解析基地址 | `https://confluence.example.com` |

如需解析公开 TKB 的真实页面链接，设置：

```dotenv
CONFLUENCE_BASE=https://confluence.zwcad.com
```

`.env` 包含真实密钥，已被 `.gitignore` 排除，不要提交到仓库。

## 启动 Qdrant

使用 Docker：

```bash
docker run --rm -p 6333:6333 -p 6334:6334 \
  -v "$PWD/qdrant_storage:/qdrant/storage" \
  qdrant/qdrant
```

或使用本地 Qdrant 二进制：

```bash
QDRANT__STORAGE__STORAGE_PATH="$PWD/qdrant_storage" \
QDRANT__SERVICE__HTTP_PORT=6333 \
QDRANT__SERVICE__GRPC_PORT=6334 \
QDRANT__TELEMETRY_DISABLED=true \
qdrant
```

## 数据准备

仓库**不包含**完整的 6466 个源页面 JSON、Qdrant 存储目录和 BM25 缓存。需要从公开 TKB 自行拉取页面并准备本地 JSON 树：

<https://confluence.zwcad.com/display/TKB/Technical+Knowledge+Base>

每个页面 JSON 至少应包含以下字段：

```json
{
  "id": "123456",
  "title": "示例页面标题",
  "url": "https://confluence.zwcad.com/pages/viewpage.action?pageId=123456",
  "space": {"key": "TKB"},
  "path": ["Technical Knowledge Base", "产品线", "分类"],
  "product_family": "ZWCAD",
  "product_line": "ZWCAD Mechanical",
  "product_tags": ["ZWCAD"],
  "answer_text": "清洗后的页面正文..."
}
```

推荐的准备流程：

```bash
# 先小样本检查产品标签
python tag_products.py --data-dir source-data --dry-run --samples 12

# 写入产品标签
python tag_products.py --data-dir source-data

# 从 body.storage 清洗并写入 answer_text
python build_answer_text.py --data-dir source-data

# 建立标题向量库
python ingest_title_vectors.py --data-dir source-data
```

说明：

- `tag_products.py` 默认原地修改页面 JSON。
- `build_answer_text.py` 默认原地写入 `answer_text`，可先用 `--dry-run` 检查。
- `ingest_title_vectors.py` 首次运行会创建集合；重建集合时使用 `--recreate`，该参数会删除旧集合。
- `search_knowledge` 会从 Qdrant payload 构建本地 BM25 语料，并缓存到 `.cache/tkb_bm25_corpus.json.gz`。
- 如果 Qdrant 数据变了但点数没变，BM25 缓存可能不会自动失效，此时删除缓存文件后重新运行即可。

## 运行 Agent

直接提问：

```bash
python agent_pipeline.py "中望CAD 打开图纸后文字变成问号怎么办？"
```

进入交互式提问：

```bash
python agent_pipeline.py
```

限制检索轮次：

```bash
python agent_pipeline.py --max-searches 3 "中望3D 2025 如何编辑形位公差？"
```

回答正文由模型生成，程序会自动附加来源标题和 URL。

## 检索细节

工具定义在 `tools/search_query.py`：

```python
search_knowledge(
    query: str,
    top_k: int = 5,
    product: str | None = None,
    doc_type: str | None = None,
)
```

检索流程：

1. **向量召回**：使用 BGE 对页面标题编码，在 Qdrant 中检索。
2. **BM25 召回**：对标题和 `answer_text` 分词后做词法检索。
3. **RRF 融合**：融合两路排名，默认 `RRF_K=60`。
4. **Cross-Encoder 精排**：对融合候选重新打分。
5. **返回结果**：包含 `page_id`、标题、URL、产品元信息、`answer_text` 和检索诊断字段。

`product` 会同时匹配 `product_family`、`product_line` 和 `product_tags`，并支持常见别名，例如“中望CAD”“ZWCAD”“中望3D”“ZW3D”。

`doc_type` 目前仅保留参数兼容，不参与检索，因为 Qdrant payload 中没有该字段。

## 安全与意图路由

### 安全拦截

`nodes/apply_guardrail.py` 使用正则表达式识别常见提示词注入和越狱表达。命中后不会调用大模型，直接返回：

```text
请求被安全策略拦截。
```

### 意图路由

`nodes/intent_router.py` 使用大模型把问题分为：

- `RELATED`：与中望软件及其产品相关，进入检索 Agent。
- `UNRELATED`：无关问题，进入 `nodes/refuse_anwser.py` 拒答。

意图识别模型默认复用主 Qwen 配置；也可以通过 `INTENT_LLM_API_KEY`、`INTENT_LLM_BASE_URL`、`INTENT_LLM_MODEL` 使用独立模型。

拒答回复为：

```text
抱歉，我只能回答与中望软件（ZWsoft）产品及技术支持相关的问题。
```

## 召回评测

仓库内置 100 条单轮模拟用户问题，位于 `eval/data/`：

- 75 条只依赖单条知识
- 25 条依赖多条知识
- 41 条包含版本信息
- 覆盖 125 个唯一参考页面
- 覆盖 ZW3D、ZWCAD、教育产品、ZWSIM、ZWCAD Linux、PLM、BCSTD、ZWCAD API、Cloud2D、ZW3D Linux、订阅版、CAD看图大师等产品线

数据文件：

```text
eval/data/questions.jsonl   每行一条，适合直接跑评测
eval/data/questions.json    同内容 JSON 数组
eval/data/stats.json        数据统计和生成参数
```

### 重新生成评测数据

需要先准备 `source-data` 并配置 Qwen API：

```bash
# 只做页面选择，不调用大模型
python eval/generate_questions.py --dry-run

# 调用大模型生成问题
python eval/generate_questions.py --workers 4
```

### 测试 Agent 召回能力

运行前请确保 Qdrant 已启动，并在 `.env` 中配置好 `QWEN_API_KEY`。脚本会调用意图模型和 Agent，跑完整 100 题会产生较多 API 请求。

```bash
# 全量 100 题
python eval/test/test_agent_recall.py

# 先跑 10 题
python eval/test/test_agent_recall.py --limit 10

# 指定题目
python eval/test/test_agent_recall.py --ids single-001,multi-001

# 调整召回截断 K 和检索轮次
python eval/test/test_agent_recall.py --recall-k 5 --max-searches 5
```

脚本会跑完整的 `agent_pipeline`，从 Agent 实际调用 `search_knowledge` 的返回结果中计算：

- `Recall@K`：参考页面出现在任一检索调用前 K 名即算命中。
- `FullHit@K`：该题所有参考页面都在前 K 名内。
- `MRR@K`：参考页面排名倒数的均值，未进前 K 记 0。
- 平均检索轮次、多轮检索题占比、拒答/拦截/报错数量。

结果按“单知识 / 多知识 / 总体”分别输出，默认写入：

```text
eval/test/results/agent_recall_<时间戳>.json
```

该目录已加入 `.gitignore`。

## 数据来源与许可

- 知识库来源：<https://confluence.zwcad.com/display/TKB/Technical+Knowledge+Base>
- 仓库包含源代码、评测问题及参考页面元数据，不包含完整源页面正文、Qdrant 存储目录和本地缓存。
- 源代码使用 MIT License。
- 本项目是独立技术示例，与任何产品厂商无隶属关系。
- 如需加入其他数据，请确认拥有相应的发布权限，不要提交内部、机密或第三方受限内容。
