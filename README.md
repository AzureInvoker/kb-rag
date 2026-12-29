# kb-rag

通用知识库 —— 向量 + BM25 + RRF + Rerank 混合检索，可选 LightRAG 知识图谱增强。

## v1.1.0 检索增强

- **BM25 全文**：标题 + 标签 + 正文关键词匹配
- **RRF 融合**：向量与 BM25 用 Reciprocal Rank Fusion 合并（替代固定 0.6/0.4）
- **Reranker**：可选 `BAAI/bge-reranker-v2-m3` 二次排序
- **长文档分块**：超过 `chunking.min_chars` 自动切块（路径脑 `mb_*` 不受影响）
- **内置评测**：`python scripts/eval_recall.py`

## 架构

```
kb-rag/
├── config.py / config.example.yaml
├── run.sh
├── server/
│   ├── taxonomy.py        doc_type / 治理常量
│   ├── engine.py          核心引擎（ChromaDB + BM25 + RRF）
│   ├── retrieval.py       RRF / 分块 / Reranker
│   ├── lightrag_engine.py LightRAG 知识图谱
│   ├── api.py             FastAPI + MCP
│   ├── mcp_handler.py     MCP 工具
│   └── static/            管理前端（含控件专区）
└── scripts/
    ├── backfill_content.py / backfill_taxonomy.py
    ├── mark_stale.py / archive_stale.py
    ├── export_kb.py / import_kb.py
    └── eval_recall.py
```

## 快速开始

```bash
uv sync
cp config.example.yaml config.yaml
# 编辑 config.yaml（端口 8766、DeepSeek API Key、LightRAG 等）

./run.sh start
./run.sh test
```

## 文档类型

| doc_type | 用途 |
|----------|------|
| `doc` | 文档 / 手册 / 问答（含原 wiki、faq） |
| `test_case` | 测试用例 |
| `rule` | 团队规范 |
| `ui_control` | UI 控件（必填 `app`，**不进** LightRAG） |

`ui_control.metadata` 常用字段（除 `app` 外均可选）：

| 字段 | 说明 |
|------|------|
| `screen` / `control_id` | 页面名、控件 id |
| `parent_control_id` | 父级控件 id（兼容 `parent_id`） |
| `purpose` | 节点作用（控件用途描述） |
| `page_id` | 所在页面 id |
| `page_type` | `native` / `h5` |

路径探索经验只用 `mb_*`，不要写成 kb。

## 升级已有库（无需重建路径脑）

```bash
# A 日常：回填全文 + 分类治理 meta（不 reembed）
python scripts/backfill_content.py
python scripts/backfill_taxonomy.py --dry-run
python scripts/backfill_taxonomy.py
python scripts/mark_stale.py --dry-run
# 确认后：python scripts/mark_stale.py --apply

# B 换嵌入模型 / 灾难恢复
python scripts/export_kb.py -o backup/kb_export.jsonl
python scripts/import_kb.py backup/kb_export.jsonl --wipe

# 可选：长文档重新分块 / 图谱重建
python scripts/reindex_chunks.py
rm -rf .lightrag_storage && python scripts/backfill_lightrag.py
```

## 配置要点

三处嵌入模型建议保持一致：

```yaml
engine.embed_model: "BAAI/bge-small-zh-v1.5"
memory.embed_model: "BAAI/bge-small-zh-v1.5"
lightrag.embed_model: "BAAI/bge-small-zh-v1.5"
```

检索见 `retrieval`；新鲜度/降权见 `governance`（`config.example.yaml`）。

## MCP 工具

| 工具 | 功能 |
|------|------|
| kb_search / kb_agentic_search | 混合检索（归一化 score + app/game 过滤） |
| kb_add / kb_add_batch / kb_update | 写入 / 更新 |
| kb_deprecate / kb_reverify | 淘汰 / 重新验证 |
| kb_delete / kb_list / kb_stats | 删除 / 浏览 / 统计 |
| mb_check / mb_remember / mb_avoid / mb_prune | 路径脑（独立库） |


## Maintenance and security notes

- The HTTP server defaults to loopback (127.0.0.1). The local UI and local MCP
  HTTP clients can work without a token on loopback only. For LAN deployments,
  set the API host to the intended interface and set KB_API_TOKEN to a strong
  secret in the server environment. Use HTTPS (e.g. a trusted reverse proxy)
  outside loopback; the token is not encryption. MCP/REST clients send
  Authorization: Bearer <token>. Browsers can use HTTP Basic authentication
  with username kb and the same token as password. Do not put tokens in URLs,
  source files, or logs. Cross-origin browser writes are blocked.
- Bulk deletion requires an explicit valid document type. Missing or empty
  types no longer represent "delete everything".
- Existing memory data created by old releases may have type doc in the
  dedicated memory store. After stopping writers and backing up the memory
  directory, run python scripts/repair_memory_type.py for a preview, then
  explicitly add --apply if the count is expected. No automatic migration.
- REST and MCP mutations return graph synchronization status or a warning.
  A failed graph operation blocks graph reads until a verified rebuild; the
  vector write may already have succeeded. Stop the server, back up and move
  the old graph storage directory aside, then use scripts/backfill_lightrag.py
  on a fresh directory with graph enabled. Verify status before serving traffic.
  Rebuild the graph after any direct offline import, wipe or manual database edit.
  Vector and graph storage do not share a transaction; never operate on their
  data files while the server is running. A sudden process crash can still
  require a consistency check or rebuild.
- Exact app/game/category filtering now returns no matches instead of silently
  returning another application's controls. Reranking uses a positive rank
  score with quality/freshness penalties; raw RRF and reranker scores are retained.
- Storage replacement encodes all chunks before writing and uses one batched
  upsert with best-effort rollback; keep backups because Chroma does not expose
  a cross-operation/multi-store transaction to this application.

## Markdown fidelity and existing records

REST and MCP single and batch creation preserve the original body, including Markdown indentation, CRLF, literal backslashes and trailing spaces. Labels and tags are still normalized. Read back the parent via `GET /api/v1/items/{id}` or `kb_get` for the original body; a search hit summary is an excerpt, not a backup.

**Existing records are not automatically repaired.** Many different documents yield the same flattened text, so never infer line breaks. Take an export and a storage snapshot before a repair. Match the original Markdown by both logical ID and local path; set aside duplicates, missing sources and differing business text. Review a diff against the authoritative source (including any sync-only ID line). On a disposable restore, PATCH the approved body **by existing ID**, then GET and compare exact text, including line endings/indentation. Check scoped retrieval before rolling out. No bulk repair or new review date is implied by this change.

Legacy category/game/app fields found only in nested metadata are now visible in item details, list filters and BM25 matching. A nonempty top-level field wins conflicts. Chroma vector filtering still uses indexed top-level fields: validate and backfill those fields on a copy before expecting full legacy vector recall. Explicit top-level updates win over conflicting nested fields.
