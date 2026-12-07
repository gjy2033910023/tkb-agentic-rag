# TKB Agentic RAG

TKB Agentic RAG 是一个以中望软件技术知识库（TKB）为公开示例的端到端 Agentic RAG 工程实践。项目不止于一个“向量检索 + 大模型回答”的 Demo，而是覆盖从 Confluence 页面清洗、产品标签与向量入库，到 BM25 + BGE 向量混合召回、RRF 融合、Cross-Encoder 精排，再到 LangGraph 多轮检索 Agent、会话记忆压缩、意图路由、安全拦截、忠实性检查与自纠正的完整链路；最终通过 FastAPI + React 提供可登录、可保存历史会话的 Web 应用。

项目同时内置 100 条模拟用户问题，分别统计首轮/末轮 Recall@K、FullHit@K、MRR 和检索轮次，让“检索是否召回、回答是否有据、系统是否可运行”都能被量化验证；后端按 `api -> services -> agent / retrieval / repositories -> core` 分层，支持 Web、CLI 和离线评测三种使用方式。

**适用范围**：中望软件 TKB 仅作为公开、可复现的示例场景，而不是项目的适用范围限制。除数据源、产品别名和业务提示词外，检索链路、Agent 编排、会话记忆、忠实性检查、权限与历史会话以及离线评测框架都可迁移到其他企业知识库或个人文档库，其他企业或个人开发者都可以据此参考、裁剪或迁移到自己的知识库场景。

知识库内容来自公开页面：

<https://confluence.zwcad.com/display/TKB/Technical+Knowledge+Base>

## 1. 主要能力

- **LangGraph Agent 编排**：大模型自主决定检索关键词、检索轮次和最终回答。
- **混合检索**：BM25 + 向量召回，经 RRF 融合后使用 Cross-Encoder 精排。
- **产品过滤**：按 `product_family`、`product_line`、`product_tags` 过滤，避免跨产品误召回。
- **多轮检索**：证据不足时自动改写查询继续检索，默认最多 5 轮。
- **会话记忆压缩**：按会话保存记忆，三级利用率自动在原文、滑动窗口和 LLM 摘要之间切换。
- **忠实性检查**：正常回答后检查证据支持，必要时自纠正一次；可配置关闭，默认开启。
- **安全拦截**：正则匹配常见提示词注入和越狱表达，命中后直接返回固定安全回复。
- **意图路由**：使用大模型判断问题是否与中望软件相关，无关问题走拒答节点。
- **来源引用**：回答自动附带命中文档的标题和 URL。
- **召回评测**：内置 100 条模拟用户问题，以及完整的 Agent 召回测试脚本。
- **版本区分**：评测问题覆盖产品版本差异，包括同功能不同版本的操作对比。

## 2. 快速开始

以下命令均在仓库根目录执行，适用于首次本地运行。需要 Python 3.10+、Docker（或本地 Qdrant）和一个可用的主模型 API Key。仓库不包含知识库数据，问答前必须先完成第 4 步入库。

1. 创建虚拟环境并安装 Python 依赖：

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. 生成配置并填写主模型 Key：

   ```bash
   cp .env.example .env
   ```

   ```dotenv
   MAIN_API_KEY=your-key
   ```

3. 启动 Qdrant（另开终端，保持运行）：

   ```bash
   docker run --rm -p 6333:6333 -p 6334:6334 \
     -v "$PWD/qdrant_storage:/qdrant/storage" \
     qdrant/qdrant
   ```

4. 如果你已经有按页面树导出的 `source-data`，执行以下命令完成入库；仓库不包含该目录，获取方式见[数据准备](#8-数据准备)：

   ```bash
   python scripts/tag_products.py --data-dir source-data
   python scripts/build_answer_text.py --data-dir source-data
   python -m app.cli.ingest_title_vectors --data-dir source-data
   ```

5. 启动后端：

   ```bash
   uvicorn app.main:app --reload --port 8000
   ```

   健康检查：`curl http://127.0.0.1:8000/api/health`；交互式 API 文档：<http://127.0.0.1:8000/docs>。

6. 可选：构建前端并由 FastAPI 托管：

   ```bash
   cd frontend
   npm install
   npm run build
   cd ..
   ```

   重新访问 <http://127.0.0.1:8000/> 即可使用网页界面。也可以不构建前端，直接用接口或命令行：

   ```bash
   python -m app.cli.agent "中望CAD 打开图纸后文字变成问号怎么办？"
   ```

`.env.example` 默认允许首次运行自动下载 BGE 与 Cross-Encoder 模型；离线环境请预先缓存模型，并把 `EMBEDDING_LOCAL_FILES_ONLY`、`RERANK_LOCAL_FILES_ONLY` 改为 `true`。国内网络可设置 `HF_ENDPOINT=https://hf-mirror.com`。

## 3. 架构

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
         +-- 无关 --> refuse_anwser --> compact_memory --> 拒答
         |
         +-- 相关
               |
               v
         agent（主模型，默认 Qwen）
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
                      +-- 正常结束 --> check_faithfulness
                      |                   |
                      |                   +-- 忠实 --> compact_memory --> 最终回答 + 来源
                      |                   +-- 不忠实 --> 自纠正一次
                      |                                      |
                      |                                      +-- 复查通过 --> compact_memory --> 最终回答 + 来源
                      |                                      +-- 仍不忠实 --> compact_memory --> 固定拒答
                      |
                      +-- 达到上限 --> force_answer --> compact_memory --> 最终回答 + 来源（跳过检查）
```

Agent 默认最多检索 5 轮。正常结束时会进入 `check_faithfulness`；如果达到检索上限后由 `force_answer` 直接退出，则跳过忠实性检查。正常回答、达到上限和意图拒答路径最后都会进入 `compact_memory`，计算新的会话记忆，由 `chat_service` 写入 SQLite 后再返回回答。关闭忠实性检查时，`agent` 正常结束会直接进入 `compact_memory`。安全拦截路径不更新会话记忆。

后端按 `api -> services -> agent / retrieval / repositories -> core` 分层；命令行入口复用 `services`、`agent` 和 `retrieval`；`observability` 作为横切模块记录可选运行日志。

## 4. 项目结构

```text
app/                          后端（FastAPI + LangGraph Agent）
  main.py                     FastAPI 应用工厂、lifespan 和静态前端挂载
  asgi.py                     ASGI 入口（等价 app.main:app）
  api/
    dependencies.py           Cookie 会话与当前用户依赖
    routes/
      health.py               健康检查
      auth.py                 注册、登录、退出、当前用户
      conversations.py        会话列表、详情、删除
      chat.py                 聊天接口
    schemas/
      auth.py                 认证请求模型
      chat.py                 聊天请求/响应模型
  services/
    auth_service.py           注册、登录、退出业务逻辑
    conversation_service.py   会话列表、详情、删除业务逻辑
    chat_service.py           Agent 调用、记忆加载/落库与聊天编排
  agent/
    graph.py                  LangGraph 图构建与节点路由
    state.py                  AgentState
    prompts.py                系统提示词
    llm.py                    主模型与检查模型构建
    sources.py                最终回答与来源格式化
    nodes/
      apply_guardrail.py      提示词注入安全拦截
      intent_router.py        中望软件相关意图识别
      refuse_anwser.py        无关问题拒答
      check_faithfulness.py   最终回答忠实性检查与一次自纠正
      compact_memory.py       会话级记忆压缩计算
  retrieval/
    embedding.py              BGE 标题/查询向量编码
    qdrant.py                 Qdrant REST 客户端
    ingestion.py              页面标题向量入库循环
    text.py                   标题清洗
    search.py                 混合检索工具 search_knowledge
  repositories/
    db.py                     SQLite 连接与建表
    users.py                  用户存储
    sessions.py               登录会话存储
    conversations.py          会话与消息存储
    memory.py                 会话记忆存储
  core/
    config.py                 环境变量、路径和运行配置
    security.py               密码哈希与 token
    llm_options.py            thinking 开关
  observability/
    tracing.py                可选完整结构化运行日志
  cli/
    agent.py                  命令行 Agent
    ingest_title_vectors.py   命令行标题向量入库
  agent_pipeline.py           兼容入口（委托 app.cli.agent）
  ingest_title_vectors.py     兼容入口（委托 app.cli.ingest_title_vectors）
frontend/                     前端（React + Vite）
  index.html
  vite.config.js              开发代理 /api -> 127.0.0.1:8000
  src/App.jsx                 登录、会话与对话界面
  src/styles.css
scripts/
  build_answer_text.py        清洗 Confluence 页面正文并写入 answer_text
  tag_products.py             根据页面路径补充产品标签
eval/
  generate_questions.py       合成评测问题
  test/test_agent_recall.py   测试 Agent 召回能力
  data/                       100 条评测问题及统计
.env.example                  环境变量模板
requirements.txt              Python 依赖
LICENSE                       MIT License
```

## 5. 环境要求

- Python 3.10+
- Node.js 18+（仅前端开发与构建）
- Qdrant 服务
- 主模型 API Key（默认 DashScope / Qwen）
- 首次运行需访问 Hugging Face 下载 BGE 向量模型和 Cross-Encoder 精排模型

`requirements.txt` 声明后端、Agent 和本地模型所需的 Python 依赖；前端依赖在 `frontend/package.json` 中单独声明。

创建虚拟环境并安装依赖：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

如果只需要 CPU 版 PyTorch，先安装 CPU wheel，再安装其余依赖：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

如果机器上已有 PyTorch 和 Transformers，可以复用系统包以加快安装：

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
```

如果需要 CUDA 版 PyTorch，请先按 <https://pytorch.org/get-started/locally/> 选择对应版本安装，再执行 `pip install -r requirements.txt`。

## 6. 配置

```bash
cp .env.example .env
```

至少填写主模型 API Key：

```dotenv
MAIN_API_KEY=your-key
```

首次运行可保持模板中的 `EMBEDDING_LOCAL_FILES_ONLY=false` 和 `RERANK_LOCAL_FILES_ONLY=false`，Transformers 会自动下载 BGE 和 Cross-Encoder 模型并缓存到 Hugging Face 缓存目录。模型下载完成或部署到离线/内网机器后，可将两项改为 `true`，避免运行时访问外网。国内网络可设置：

```dotenv
HF_ENDPOINT=https://hf-mirror.com
```

默认使用 DashScope 的 OpenAI 兼容接口和 `qwen-plus` 模型。需要切换模型或网关时，修改：

```dotenv
MAIN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
MAIN_MODEL=qwen-plus
```

`check_faithfulness` 默认复用主模型配置。需要让它使用独立模型时，填写 `CHECK_API_KEY`、`CHECK_BASE_URL`、`CHECK_MODEL`；任意一项留空时会回退到对应的 `MAIN_*` 配置。

DashScope 的 Qwen3 系列默认开启思考模式（`enable_thinking`），检查类调用会产生大量 reasoning token。设置 `MAIN_ENABLE_THINKING=false` 可关闭主模型的思考模式；`CHECK_ENABLE_THINKING`、`INTENT_LLM_ENABLE_THINKING` 留空时跟随 `MAIN_ENABLE_THINKING`。该参数通过 OpenAI 兼容接口的 `extra_body` 发送，只有显式填写 true/false 时才传出，因此切换到不支持该参数的模型供应商时保持留空即可；填写其他值会在启动时报错。

主要配置项：

| 变量 | 说明 | 默认值 |
| --- | --- | --- |
| `MAIN_API_KEY` | 主模型 API Key | 必填 |
| `MAIN_BASE_URL` | 主模型 OpenAI 兼容接口地址 | `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| `MAIN_MODEL` | 主模型名称 | `qwen-plus` |
| `MAIN_ENABLE_THINKING` | 主模型是否开启 Qwen 思考模式，留空不发送该参数 | 空 |
| `CHECK_API_KEY` | 忠实性检查模型 Key，留空复用 `MAIN_API_KEY` | 空 |
| `CHECK_BASE_URL` | 忠实性检查模型地址，留空复用 `MAIN_BASE_URL` | 空 |
| `CHECK_MODEL` | 忠实性检查模型名，留空复用 `MAIN_MODEL` | 空 |
| `CHECK_ENABLE_THINKING` | 忠实性检查模型思考模式，留空复用 `MAIN_ENABLE_THINKING` | 空 |
| `QDRANT_URL` | Qdrant 地址 | `http://127.0.0.1:6333` |
| `QDRANT_COLLECTION` | 向量集合名 | `tkb_title_baseline` |
| `EMBEDDING_MODEL` | 标题向量模型 | `BAAI/bge-small-zh-v1.5` |
| `EMBEDDING_DEVICE` | 向量模型设备，支持 `auto` / `cpu` / `cuda` / `mps` | `cpu` |
| `EMBEDDING_MAX_LENGTH` | 向量模型最大 token 长度 | `512` |
| `EMBEDDING_LOCAL_FILES_ONLY` | 是否只使用本地缓存的向量模型；`false` 允许首次自动下载 | `false`（`.env.example`） |
| `RERANK_MODEL` | Cross-Encoder 精排模型 | `mixedbread-ai/mxbai-rerank-xsmall-v1` |
| `RERANK_DEVICE` | 精排模型设备，留空跟随 `EMBEDDING_DEVICE` | `cpu` |
| `RERANK_LOCAL_FILES_ONLY` | 是否只使用本地缓存的精排模型；`false` 允许首次自动下载 | `false`（`.env.example`） |
| `MAX_SEARCHES` | Agent 最大检索轮次 | `5` |
| `CHECK_FAITHFULNESS` | 正常结束时是否执行忠实性检查 | `true` |
| `DEFAULT_TOP_K` | 工具默认返回条数 | `5` |
| `VECTOR_CANDIDATES` | 向量召回候选数 | `30` |
| `BM25_CANDIDATES` | BM25 召回候选数 | `30` |
| `RERANK_CANDIDATES` | 精排候选数 | `10` |
| `INTENT_LLM_API_KEY` | 意图识别模型 Key，留空复用 `MAIN_API_KEY` | 空 |
| `INTENT_LLM_BASE_URL` | 意图识别模型地址，留空复用 `MAIN_BASE_URL` | 空 |
| `INTENT_LLM_MODEL` | 意图识别模型名，留空复用 `MAIN_MODEL` | 空 |
| `INTENT_LLM_ENABLE_THINKING` | 意图识别模型思考模式，留空复用 `MAIN_ENABLE_THINKING` | 空 |
| `MEMORY_MAX_TOKENS` | 会话记忆压缩使用的 token 预算 | `128000` |
| `MEMORY_K_TURNS` | 滑动窗口保留的最近问答轮数 | `2` |
| `MEMORY_LLM_API_KEY` | 会话摘要模型 Key，留空复用 `MAIN_API_KEY` | 空 |
| `MEMORY_LLM_BASE_URL` | 会话摘要模型地址，留空复用 `MAIN_BASE_URL` | 空 |
| `MEMORY_LLM_MODEL` | 会话摘要模型名，留空复用 `MAIN_MODEL` | 空 |
| `MEMORY_LLM_ENABLE_THINKING` | 会话摘要模型思考模式，留空复用 `MAIN_ENABLE_THINKING` | 空 |
| `BM25_CACHE_PATH` | BM25 语料缓存路径，不设置时使用 `app/.cache/tkb_bm25_corpus.json.gz` | 未设置 |
| `RRF_K` | RRF 融合常数 | `60` |
| `BM25_MAX_ANSWER_CHARS` | 构建 BM25 语料时每条正文的最大字符数 | `1200` |
| `CONFLUENCE_BASE` | 页面链接和附件解析基地址 | `https://confluence.zwcad.com` |
| `APP_DB_PATH` | 用户与会话 SQLite 路径，留空使用 `.data/app.db` | 空 |

旧版 `QWEN_API_KEY`、`QWEN_BASE_URL`、`QWEN_MODEL` 已移除；现有配置需要改为对应的 `MAIN_*` 变量。

`.env.example` 已将 `CONFLUENCE_BASE` 设为公开 TKB 地址 `https://confluence.zwcad.com`；如果使用镜像或私有部署，再改成对应地址即可。

`.env` 包含真实密钥，已被 `.gitignore` 排除，不要提交到仓库。

## 7. 启动 Qdrant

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

## 8. 数据准备

仓库**不包含**完整的 6466 个源页面 JSON、Qdrant 存储目录和 BM25 缓存。如果只验证安装，可以跳过本节；但问答功能需要先准备数据并完成入库，否则检索不到知识库内容。

需要从公开 TKB 自行拉取页面，并按页面树准备本地 JSON 目录（入库脚本会递归读取 `source-data` 下的 `*.json`）：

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
python scripts/tag_products.py --data-dir source-data --dry-run --samples 12

# 写入产品标签
python scripts/tag_products.py --data-dir source-data

# 从 body.storage 清洗并写入 answer_text
python scripts/build_answer_text.py --data-dir source-data

# 可选：先处理少量文件，验证模型下载和 Qdrant 连接
python -m app.cli.ingest_title_vectors --data-dir source-data --limit 50

# 全量建立标题向量库
python -m app.cli.ingest_title_vectors --data-dir source-data
```

说明：

- 入库前请确保 Qdrant 已启动；`--limit 50` 只是抽样验证，验证完成后仍需执行全量命令。
- `app/cli/ingest_title_vectors.py` 会读取 `.env` 中的 `QDRANT_URL`、`QDRANT_COLLECTION`、`EMBEDDING_MODEL`、`EMBEDDING_MAX_LENGTH` 和 `EMBEDDING_LOCAL_FILES_ONLY`，也可以用命令行参数覆盖。
- `scripts/tag_products.py` 默认原地修改页面 JSON。
- `scripts/build_answer_text.py` 默认原地写入 `answer_text`，可先用 `--dry-run` 检查。
- `app/cli/ingest_title_vectors.py` 首次运行会创建集合；重建集合时使用 `--recreate`，该参数会删除旧集合。
- `python -m app.ingest_title_vectors` 作为兼容入口仍然可用，内部委托 `app.cli.ingest_title_vectors`。
- `search_knowledge` 会从 Qdrant payload 构建本地 BM25 语料，并缓存到 `app/.cache/tkb_bm25_corpus.json.gz`。
- 如果 Qdrant 数据变了但点数没变，BM25 缓存可能不会自动失效，此时删除缓存文件后重新运行即可。

## 9. 运行服务

### 9.1 启动后端

```bash
uvicorn app.main:app --reload --port 8000
```

启动时会预热检索：加载 BGE/精排模型并构建 BM25 语料，通常需要 20–40 秒，完成后日志会输出 `Retrieval warm-up complete`。首次运行还需要下载模型，耗时会更长。预热失败（例如 Qdrant 未启动）不会阻止服务启动，只在首个请求时重试。

接口：

- `GET /api/health`：健康检查。
- `POST /api/auth/register`：注册，请求体 `{"username": "...", "password": "..."}`，成功后自动登录。
- `POST /api/auth/login`：登录。
- `POST /api/auth/logout`：退出并清除登录 Cookie。
- `GET /api/auth/me`：当前登录用户。
- `GET /api/conversations`：当前用户的历史会话列表。
- `GET /api/conversations/{id}`：会话详情及全部消息。
- `DELETE /api/conversations/{id}`：删除会话及其消息。
- `POST /api/chat`（需登录）：请求体 `{"question": "...", "conversation_id": 1, "max_searches": 5, "check_faithfulness": true}`，返回 `{"answer": "...", "elapsed_seconds": 1.23, "conversation_id": 1, "title": "..."}`。`conversation_id` 省略时自动新建会话。

`max_searches` 和 `check_faithfulness` 可省略，分别回退到 `MAX_SEARCHES` 和 `CHECK_FAITHFULNESS`。同一 `conversation_id` 下的追问会注入该会话的压缩记忆；省略 `conversation_id` 时会先创建新会话。交互式 API 文档位于 <http://127.0.0.1:8000/docs>。

### 9.2 启动前端（开发模式）

```bash
cd frontend
npm install
npm run dev
```

打开 <http://127.0.0.1:5173>。Vite 已监听 `0.0.0.0`，同一局域网内也可以用 `http://<本机IP>:5173` 访问，Vite 会把 `/api` 代理到 `http://127.0.0.1:8000`。如果其他机器仍无法访问，请检查防火墙是否放行 5173 端口。

问答期间界面会显示已等待秒数和当前阶段提示（理解问题、检索知识库、生成回答、忠实性检查），避免长时间等待被误认为卡死。

### 9.3 生产构建

```bash
cd frontend
npm run build
```

构建产物在 `frontend/dist`。之后启动 `uvicorn app.main:app --port 8000`，FastAPI 会直接在 `/` 提供前端页面；不需要再单独启动 Vite。

### 9.4 命令行方式

Agent 仍保留命令行入口：

```bash
# 直接提问
python -m app.cli.agent "中望CAD 打开图纸后文字变成问号怎么办？"

# 交互式提问
python -m app.cli.agent

# 限制检索轮次
python -m app.cli.agent --max-searches 3 "中望3D 2025 如何编辑形位公差？"
```

`python -m app.agent_pipeline` 作为兼容入口仍然可用，内部委托 `app.cli.agent`。回答正文由模型生成，程序会自动附加来源标题和 URL。

## 10. 实现细节

### 10.1 用户与历史会话

- 使用用户名 + 密码注册和登录；密码通过 PBKDF2-HMAC-SHA256 加盐哈希后存入 SQLite。
- 登录状态使用 HttpOnly Cookie `tkb_session`，有效期 7 天，退出登录会立即失效。
- 会话按用户隔离：侧边栏可以新建、查看和删除历史会话；新会话在首次提问时自动创建，标题取问题前 40 个字符。
- 同一会话的追问会注入该会话的压缩记忆，而不是固定条数的原始消息；历史回答中的“来源”段落会被剔除。
- 数据默认保存在 `.data/app.db`，可通过 `APP_DB_PATH` 修改；该目录已加入 `.gitignore`，删除数据库文件会清空全部用户、会话和记忆。
- 当前最小版本不包含邮箱验证、找回密码、会话重命名和会话搜索。

### 10.2 会话记忆压缩

每次正常回答或达到检索上限后，`app/agent/nodes/compact_memory.py` 会把当前问答追加到会话记忆，并按 token 利用率选择压缩级别；`app/services/chat_service.py` 在 Agent 返回后把新记忆写入 SQLite：

| 条件 | 处理方式 |
| --- | --- |
| 利用率 < `MEMORY_MAX_TOKENS` 的 50%，且记忆中的问答轮数 ≤ `MEMORY_K_TURNS` | 保留全部原文 |
| 利用率达到 50%–80%，或问答轮数 > `MEMORY_K_TURNS` | 滑动窗口，只保留最近 `MEMORY_K_TURNS` 轮原文，更早的丢弃 |
| 利用率 ≥ 80% | 使用摘要模型把当前记忆压缩成一段摘要，替换原有记忆 |

说明：

- token 利用率使用启发式估算：`estimate_tokens(text) = len(text) / 1.5`，按中文场景约 1 token ≈ 1.5 字符。
- 记忆结构为“可选摘要 + 最近原始问答轮次”，按会话保存在 SQLite 的 `conversation_memory` 表中。
- 下次提问时，摘要会拼接到 System Prompt，最近原始问答轮次会作为历史消息加入 Agent 输入；前端仍展示完整原始消息。
- 摘要模型默认复用 `MAIN_*`，可通过 `MEMORY_LLM_*` 使用独立模型；摘要失败时回退到滑动窗口，不阻塞回答。
- 摘要调用最多输入最近约 6 万字符，输出摘要最多 1500 字，避免超过模型上下文。
- `compact_memory` 在回答返回前同步执行；意图拒答也会记录到会话记忆，安全拦截路径不更新记忆。
- 旧会话如果还没有记忆记录，会先按最近 `MEMORY_K_TURNS` 轮消息临时构建记忆，之后自动落库。

### 10.3 检索细节

工具定义在 `app/retrieval/search.py`：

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

### 10.4 安全与意图路由

#### 10.4.1 安全拦截

`app/agent/nodes/apply_guardrail.py` 使用正则表达式识别常见提示词注入和越狱表达。命中后不会调用大模型，直接返回：

```text
请求被安全策略拦截。
```

#### 10.4.2 意图路由

`app/agent/nodes/intent_router.py` 使用大模型把问题分为：

- `RELATED`：与中望软件及其产品相关，进入检索 Agent。
- `UNRELATED`：无关问题，进入 `app/agent/nodes/refuse_anwser.py` 拒答。

意图识别模型默认复用主模型配置；也可以通过 `INTENT_LLM_API_KEY`、`INTENT_LLM_BASE_URL`、`INTENT_LLM_MODEL` 使用独立模型。

拒答回复为：

```text
抱歉，我只能回答与中望软件（ZWsoft）产品及技术支持相关的问题。
```

### 10.5 忠实性检查

`app/agent/nodes/check_faithfulness.py` 在 Agent 正常结束、准备返回最终回答前，检查回答是否忠实于已获得的检索证据。该节点默认开启，可以通过环境变量或命令行关闭：

```dotenv
CHECK_FAITHFULNESS=false
```

```bash
python -m app.cli.agent --no-check-faithfulness "中望CAD 打开图纸后文字变成问号怎么办？"
```

行为说明：

- 检查器默认复用 `MAIN_*` 主模型配置；也可以通过 `CHECK_API_KEY`、`CHECK_BASE_URL`、`CHECK_MODEL` 使用独立模型。
- 只检查 Agent 正常结束的回答；达到最大检索轮次后由 `force_answer` 退出时不进入该节点。
- 没有调用过 `search_knowledge`、没有可用证据时跳过检查，保留原回答。
- 证据取检索结果 Top 6，每条 `answer_text` 最多截断到 3000 字。
- 回答不忠实时先让模型仅依据证据自纠正一次，再复查；复查仍不忠实则返回固定拒答。
- 检查器调用失败或返回无法解析的 JSON 时，保留当前回答，并在状态和日志中记录 `unchecked`。
- 忠实性拒答不会附加来源链接；检查结果写入 LangGraph 状态的 `faithfulness` 字段，开启运行日志时也会完整保存。

评测时如需关闭检查以减少额外模型调用：

```bash
CHECK_FAITHFULNESS=false python eval/test/test_agent_recall.py --limit 10
```

---

## 11. 调试与评测

以下内容与部署和日常使用相对独立，主要用于调试、效果评估和问题排查。

### 11.1 运行日志

默认不写日志。需要记录一次完整 Agent 运行时，可以通过命令行参数或环境变量开启：

```bash
python -m app.cli.agent --log-dir logs/agent "中望CAD 打开图纸后文字变成问号怎么办？"
```

```bash
AGENT_LOG_DIR=logs/agent python -m app.cli.agent "中望CAD 打开图纸后文字变成问号怎么办？"
```

评测时也可以直接开启，不需要修改评测脚本：

```bash
AGENT_LOG_DIR=logs/agent python eval/test/test_agent_recall.py --limit 10
```

日志目录结构：

```text
logs/agent/<run_id>/
  meta.json          本次运行的模型、轮次上限、进程和工作目录
  run.jsonl          每个问题一行摘要
  turns/
    turn-0001.json   第 1 个问题的完整结构化日志
    turn-0002.json   第 2 个问题，依此类推
```

每个 `turn-*.json` 保存完整的 System、Human、AI、Tool 消息、工具调用参数、工具返回内容、`search_count`、安全拦截和意图路由状态、最终回答、耗时及异常信息。工具返回中的 `answer_text` 不截断。

同一进程内多次调用会复用同一个 `run_id`，按 `turn-0001`、`turn-0002` 递增；不同进程各自生成独立运行目录。日志可能包含完整知识库正文和用户问题，不会记录 `.env` 或 API Key；`logs/` 已加入 `.gitignore`，不要提交。

### 11.2 召回评测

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

#### 11.2.1 重新生成评测数据

需要先准备 `source-data` 并配置主模型 API：

```bash
# 只做页面选择，不调用大模型
python eval/generate_questions.py --dry-run

# 调用大模型生成问题
python eval/generate_questions.py --workers 4
```

#### 11.2.2 测试 Agent 召回能力

运行前请确保 Qdrant 已启动，并在 `.env` 中配置好 `MAIN_API_KEY`。脚本会调用意图模型和 Agent，跑完整 100 题会产生较多 API 请求。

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

脚本会跑完整的 Agent 图，并分别统计第一轮和最后一轮 `search_knowledge` 的召回指标：

- `First Recall@K`：第一次检索的前 K 名召回率，只统计实际检索至少 2 次的题目。
- `Last Recall@K`：最后一次检索的前 K 名召回率，统计实际检索至少 1 次的题目。
- `FullHit@K`：该轮前 K 名是否同时包含全部参考页面；多知识题必须全部命中。
- `MRR@K`：该轮每个参考页面排名倒数的均值，未进前 K 记 0。
- 只有 1 次检索的题目只计入最后一轮；拒答、拦截、报错等 0 次检索题不进入第一轮/最后一轮指标。
- 检索轮次表会报告总检索轮次、平均轮次、实际检索题占比和多轮检索题占比。
- `AvgCalls` 包含 0 次检索题；`AvgSearched` 只对实际发生检索的题目求平均。

每轮指标独立计算，不会合并多轮结果，也不会取多轮中的最好排名。

结果按“单知识 / 多知识 / 总体”分别输出，默认写入：

```text
eval/test/results/agent_recall_<时间戳>.json
```

该目录已加入 `.gitignore`。

### 11.3 常见问题

#### 11.3.1 启动后提问提示检索索引未就绪，或回答没有来源

依次检查：

1. Qdrant 是否已启动：`curl http://127.0.0.1:6333/collections`。
2. `.env` 中的 `QDRANT_URL`、`QDRANT_COLLECTION` 是否与入库时一致。
3. 是否已执行 `python -m app.cli.ingest_title_vectors --data-dir source-data`，并且集合中的点数为非 0。

服务启动时的检索预热失败不会阻止后端启动，但第一个请求仍会重试；如果仍然失败，请查看后端日志中的 Qdrant 或模型错误。

#### 11.3.2 首次运行卡在下载模型，或提示 local_files_only

确认 `.env` 中 `EMBEDDING_LOCAL_FILES_ONLY` 和 `RERANK_LOCAL_FILES_ONLY` 为 `false`；国内网络可设置 `HF_ENDPOINT=https://hf-mirror.com`。离线机器需要提前把两个模型缓存到 Hugging Face 缓存目录，再改为 `true`。

#### 11.3.3 更新了 Qdrant 数据但检索结果没变

BM25 语料缓存在 `app/.cache/tkb_bm25_corpus.json.gz`。如果 Qdrant 集合点数没有变化，缓存不会自动失效；停止服务后删除该文件，再重新启动或发起检索。

#### 11.3.4 Qdrant 报存储目录被占用

同一个 `qdrant_storage` 只能由一个 Qdrant 进程使用。先停止已有 Qdrant 容器或进程，再重新启动；不要为了解锁而删除 `qdrant_storage`，否则会丢失已入库的向量。

#### 11.3.5 前端页面打不开

开发模式需要同时运行后端和 `npm run dev`，并访问 <http://127.0.0.1:5173>；生产模式需要先执行 `npm run build`，再通过后端 <http://127.0.0.1:8000/> 访问。局域网访问时请检查防火墙是否放行 5173 或 8000 端口。

## 12. 数据来源与许可

- 知识库来源：<https://confluence.zwcad.com/display/TKB/Technical+Knowledge+Base>
- 仓库包含源代码、评测问题及参考页面元数据，不包含完整源页面正文、Qdrant 存储目录和本地缓存。
- 源代码使用 MIT License。
- 本项目是独立技术示例，与任何产品厂商无隶属关系。
- 如需加入其他数据，请确认拥有相应的发布权限，不要提交内部、机密或第三方受限内容。
