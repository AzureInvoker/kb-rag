"""
LightRAG 知识图谱引擎 — DeepSeek/Ollama 双模式封装

支持两种 LLM 后端：
  deepseek: 通过 OpenAI 兼容 API 调用（推荐，建图成本极低）
  ollama:   调用本地 Ollama 实例（内网部署用）

嵌入统一使用 sentence-transformers（CPU 即可）。
"""

import asyncio
import os
import threading
import logging
from pathlib import Path
from typing import Optional, Union
from collections.abc import AsyncIterator

logger = logging.getLogger("lightrag_engine")


def _build_llm_func(provider: str, api_key: str, base_url: str, model: str):
    """
    根据 provider 返回一个兼容 LightRAG 的 llm_model_func。

    LightRAG 期望的函数签名：
      async def func(
          prompt: str,
          system_prompt: str | None = None,
          history_messages: list[dict] | None = None,
          **kwargs,
      ) -> str | AsyncIterator[str]:
    """

    if provider == "deepseek":
        import openai

        client = openai.AsyncOpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com/v1",
        )

        async def deepseek_llm(
            prompt,
            system_prompt=None,
            history_messages=None,
            **kwargs,
        ) -> str:
            # 从 kwargs 中提取模型名（LightRAG 会传）
            model_name = model
            if "hashing_kv" in kwargs:
                try:
                    model_name = kwargs["hashing_kv"].global_config.get("llm_model_name", model)
                except Exception:
                    pass

            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            if history_messages:
                messages.extend(history_messages)
            messages.append({"role": "user", "content": prompt})

            resp = await client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=kwargs.get("temperature", 0.1),
                max_tokens=kwargs.get("max_tokens", 2048),
                stream=False,
            )
            return resp.choices[0].message.content

        return deepseek_llm

    elif provider == "ollama":
        import httpx

        async def ollama_llm(
            prompt,
            system_prompt=None,
            history_messages=None,
            **kwargs,
        ) -> str:
            model_name = model
            if "hashing_kv" in kwargs:
                try:
                    model_name = kwargs["hashing_kv"].global_config.get("llm_model_name", model)
                except Exception:
                    pass

            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            if history_messages:
                messages.extend(history_messages)
            messages.append({"role": "user", "content": prompt})

            payload = {
                "model": model_name,
                "messages": messages,
                "stream": False,
                "options": {"temperature": kwargs.get("temperature", 0.1)},
            }
            async with httpx.AsyncClient(timeout=300) as http:
                resp = await http.post(f"{base_url}/api/chat", json=payload)
                resp.raise_for_status()
                return resp.json()["message"]["content"]

        return ollama_llm

    else:
        raise ValueError(f"不支持的 LLM provider: {provider}，仅支持 deepseek/ollama")


def _build_embed_func(model_name: str):
    """返回一个兼容 LightRAG 的 embedding_func

    需要用 @wrap_embedding_func_with_attrs 装饰，LightRAG 内部会访问 .func 属性。
    """
    from lightrag.utils import wrap_embedding_func_with_attrs
    from sentence_transformers import SentenceTransformer

    # 全局缓存模型，避免重复加载
    if not hasattr(_build_embed_func, "_model"):
        logger.info(f"加载嵌入模型: {model_name}")
        _build_embed_func._model = SentenceTransformer(model_name, device="cpu")
    model = _build_embed_func._model

    @wrap_embedding_func_with_attrs(
        embedding_dim=model.get_embedding_dimension(),
        max_token_size=512,
        model_name=model_name,
    )
    async def embed_func(texts: list[str]) -> "np.ndarray":
        import numpy as np
        embeddings = model.encode(texts, show_progress_bar=False)
        return np.array(embeddings, dtype=np.float32)

    return embed_func


class LightRAGEngine:
    """LightRAG 知识图谱引擎封装"""

    def __init__(self, config):
        self.cfg = config
        self._rag = None
        self._ready = False
        self._error = None
        self._storages_initialized = False
        self._loop = None
        self._loop_lock = threading.Lock()
        self._mutation_lock = asyncio.Lock()
        self._dirty = False

    def _dirty_path(self) -> Path:
        path = Path(self.cfg.lightrag_working_dir)
        if not path.is_absolute():
            path = Path(__file__).parent.parent / path
        return path / ".kb_graph_dirty"

    def _mark_dirty(self, message: str) -> None:
        self._dirty = True
        self._error = "Graph index out of sync; rebuild before querying: " + message
        try:
            path = self._dirty_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("Graph needs rebuild.\n", encoding="utf-8")
        except OSError:
            logger.exception("Could not persist graph dirty marker")
        logger.error("%s", self._error)

    def _submit(self, coro):
        with self._loop_lock:
            if self._loop is None:
                self._loop = asyncio.new_event_loop()
                threading.Thread(target=self._loop.run_forever, daemon=True,
                                 name="kb-lightrag-loop").start()
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    async def _await_graph(self, coro):
        return await asyncio.wrap_future(self._submit(coro))

    def _lazy_init(self):
        if self._rag is not None:
            return
        if not self.cfg.lightrag_enabled:
            self._ready = False
            self._error = "LightRAG 未启用（config.lightrag.enabled = false）"
            return

        try:
            from lightrag import LightRAG, QueryParam

            working_dir = self.cfg.lightrag_working_dir
            if not os.path.isabs(working_dir):
                working_dir = str(Path(__file__).parent.parent / working_dir)
            os.makedirs(working_dir, exist_ok=True)

            # LLM 函数
            llm_func = _build_llm_func(
                provider=self.cfg.llm_provider,
                api_key=self._resolve_api_key(),
                base_url=self.cfg.ollama_base_url,
                model=self.cfg.llm_model,
            )

            # 嵌入函数
            embed_func = _build_embed_func(self.cfg.lightrag_embed_model)

            self._rag = LightRAG(
                working_dir=working_dir,
                llm_model_func=llm_func,
                llm_model_name=self.cfg.llm_model,
                embedding_func=embed_func,
                chunk_token_size=1200,
                chunk_overlap_token_size=100,
                top_k=self.cfg.lightrag_top_k,
                max_parallel_insert=2,
                max_graph_nodes=self.cfg.lightrag_max_graph_nodes,
            )

            self._QueryParam = QueryParam
            self._ready = True
            logger.info(f"LightRAG 初始化成功 (provider={self.cfg.llm_provider}, model={self.cfg.llm_model})")

        except Exception as e:
            self._ready = False
            self._error = str(e)
            logger.error(f"LightRAG 初始化失败: {e}")

    async def _init_storages_async(self):
        """异步初始化 LightRAG 存储（懒加载，首次 async_search 时自动调）"""
        if self._storages_initialized:
            return True
        if not self._ready or self._rag is None:
            return False
        try:
            await self._rag.initialize_storages()
            self._storages_initialized = True
            logger.info("LightRAG 存储初始化完成")
            return True
        except Exception as e:
            self._ready = False
            self._error = str(e)
            logger.error(f"LightRAG 存储初始化失败: {e}")
            return False

    async def _ensure_storages_async(self):
        """确保存储已初始化，async_search 入口调用"""
        if not self._storages_initialized:
            await self._init_storages_async()

    def _resolve_api_key(self) -> str:
        key = self.cfg.deepseek_api_key
        if key.startswith("${") and key.endswith("}"):
            env_name = key[2:-1]
            key = os.getenv(env_name, "")
        return key

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def error(self) -> Optional[str]:
        return self._error

    def is_available(self) -> bool:
        if not self.cfg.lightrag_enabled or self._dirty or self._dirty_path().exists():
            return False
        return self._rag is None or self._ready

    async def async_insert(self, texts: list[str], ids: list[str] = None) -> dict:
        return await self._await_graph(self._insert_on_loop(texts, ids))

    async def _insert_on_loop(self, texts: list[str], ids: list[str] = None) -> dict:
        async with self._mutation_lock:
            result = await self._insert_unlocked(texts, ids)
            if self.cfg.lightrag_enabled and not result.get("ok"):
                self._mark_dirty(result.get("message", "Graph insert failed"))
            return result

    async def _insert_unlocked(self, texts: list[str], ids: list[str] = None) -> dict:
        """异步插入（从 async MCP handler 中直接 await）"""
        if not self.is_available():
            return {"ok": False, "message": self._error or "LightRAG 不可用"}
        # 过滤极短或空文本，避免 LLM 提取无意义噪音节点与浪费 Token
        valid_pairs = []
        for idx, t in enumerate(texts):
            clean_t = (t or "").strip()
            if len(clean_t) >= 15:  # 至少 15 个有效字符
                item_id = ids[idx] if ids and idx < len(ids) else None
                valid_pairs.append((clean_t, item_id))

        if not valid_pairs:
            return {"ok": True, "message": "文本过短或为空，跳过图谱抽取", "track_id": None}

        filter_texts = [p[0] for p in valid_pairs]
        filter_ids = [p[1] for p in valid_pairs] if ids else None

        self._lazy_init()
        await self._ensure_storages_async()
        if not self._ready:
            return {"ok": False, "message": self._error or "存储初始化失败"}
        try:
            track_id = await self._rag.ainsert(filter_texts, ids=filter_ids)
            return {"ok": True, "message": f"成功插入 {len(filter_texts)} 条", "track_id": track_id}
        except Exception as e:
            logger.error(f"LightRAG async_insert 失败: {e}")
            return {"ok": False, "message": str(e)}

    def insert(self, texts: list[str], ids: list[str] = None) -> dict:
        return self._submit(self._insert_on_loop(texts, ids)).result()

    async def _sync_change_on_loop(self, removed_ids, items) -> dict:
        """Synchronize after a vector write; fail closed if reconciliation fails."""
        async with self._mutation_lock:
            if not removed_ids and not items:
                return {"ok": True, "skipped": True}
            if not self.cfg.lightrag_enabled:
                if self._dirty_path().parent.exists():
                    self._mark_dirty("Knowledge changed while graph indexing was disabled")
                return {"ok": True, "skipped": True, "message": "Graph disabled"}
            if not self.is_available():
                self._mark_dirty(self._error or "Graph unavailable during knowledge mutation")
                return {"ok": False, "message": self._error}
            self._lazy_init()
            await self._ensure_storages_async()
            try:
                if not self._ready:
                    raise RuntimeError(self._error or "Graph initialization failed")
                for doc_id in dict.fromkeys(removed_ids):
                    result = await self._rag.adelete_by_doc_id(doc_id)
                    if getattr(result, "status", None) not in ("success", "not_found"):
                        raise RuntimeError(f"Graph delete failed for {doc_id}")
                if items:
                    result = await self._insert_unlocked(
                        [item.get_lightrag_text() for item in items], [item.id for item in items])
                    if not result.get("ok"):
                        raise RuntimeError(result.get("message") or "Graph insert failed")
                return {"ok": True}
            except Exception as exc:
                self._mark_dirty(str(exc))
                return {"ok": False, "message": self._error}

    async def async_sync_change(self, removed_ids, items) -> dict:
        return await self._await_graph(self._sync_change_on_loop(removed_ids, items))

    def sync_change(self, removed_ids, items) -> dict:
        return self._submit(self._sync_change_on_loop(removed_ids, items)).result()

    def search(self, query: str, n_results: int = 5) -> dict:
        return self._submit(self._search_on_loop(query, n_results)).result()

    async def async_search(self, query: str, n_results: int = 5) -> dict:
        return await self._await_graph(self._search_on_loop(query, n_results))

    async def _search_on_loop(self, query: str, n_results: int = 5) -> dict:
        async with self._mutation_lock:
            return await self._search_unlocked(query, n_results)

    async def _search_unlocked(self, query: str, n_results: int = 5) -> dict:
        """异步搜索（从 async MCP handler 中直接 await）"""
        if not self.is_available():
            return {"ok": False, "message": self._error or "LightRAG 不可用", "entities": [], "relationships": [], "chunks": []}
        self._lazy_init()
        await self._ensure_storages_async()
        if not self._ready:
            return {"ok": False, "message": self._error or "存储初始化失败", "entities": [], "relationships": [], "chunks": []}
        try:
            param = self._QueryParam(
                mode=self.cfg.lightrag_mode,
                top_k=n_results * 2,
                chunk_top_k=n_results,
                only_need_context=True,
            )
            result = await self._rag.aquery_data(query, param=param)

            if result.get("status") != "success":
                return {"ok": False, "message": result.get("message", "未知错误"), "entities": [], "relationships": [], "chunks": []}

            data = result.get("data", {})
            entities = []
            for e in data.get("entities", []):
                entities.append({
                    "name": e.get("entity_name", ""),
                    "type": e.get("entity_type", ""),
                    "description": e.get("description", ""),
                })
            relationships = []
            for r in data.get("relationships", []):
                relationships.append({
                    "source": r.get("src_id", ""),
                    "target": r.get("tgt_id", ""),
                    "description": r.get("description", ""),
                    "weight": r.get("weight", 0),
                })
            chunks = []
            for c in data.get("chunks", []):
                chunks.append({
                    "content": c.get("content", "")[:500],
                    "doc_id": c.get("doc_id", ""),
                })

            return {
                "ok": True,
                "message": f"找到 {len(entities)} 个实体, {len(relationships)} 条关系, {len(chunks)} 个片段",
                "entities": entities[:n_results * 2],
                "relationships": relationships[:n_results],
                "chunks": chunks[:n_results],
            }

        except Exception as e:
            logger.error(f"LightRAG async_search 失败: {e}")
            return {"ok": False, "message": str(e), "entities": [], "relationships": [], "chunks": []}

    def get_status(self) -> dict:
        return self._submit(self._status_on_loop()).result()

    async def async_get_status(self) -> dict:
        return await self._await_graph(self._status_on_loop())

    async def _status_on_loop(self) -> dict:
        async with self._mutation_lock:
            if not self.is_available():
                return {"enabled": self.cfg.lightrag_enabled, "ready": False,
                        "message": self._error or ("Graph requires rebuild" if self._dirty_path().exists()
                                                   else "Graph disabled")}
            self._lazy_init()
            await self._ensure_storages_async()
            if not self._ready:
                return {"enabled": True, "ready": False, "message": self._error}
            try:
                status = await self._rag.get_processing_status()
                graph = await self._rag.get_knowledge_graph("*", max_nodes=self.cfg.lightrag_max_graph_nodes)
                nodes = getattr(graph, "nodes", None) or (graph.get("nodes", []) if isinstance(graph, dict) else [])
                return {"enabled": True, "ready": True, "provider": self.cfg.llm_provider,
                        "model": self.cfg.llm_model, "node_count": len(nodes), "processing_status": status}
            except Exception as exc:
                return {"enabled": True, "ready": False, "message": str(exc)}

    async def _resolve_graph_label(self, query: str) -> Optional[str]:
        """将用户输入解析为图谱中的真实实体 ID。

        LightRAG get_knowledge_graph 对 node_label 做精确匹配（大小写敏感）。
        这里先用 search_labels 做大小写不敏感 / 子串模糊匹配，再回落精确 ID。
        """
        q = (query or "").strip()
        if not q or q == "*":
            return q or "*"
        graph_store = getattr(self._rag, "chunk_entity_relation_graph", None)
        if graph_store is None:
            return q
        try:
            if hasattr(graph_store, "search_labels"):
                matches = await graph_store.search_labels(q, limit=20)
                if matches:
                    q_lower = q.lower()
                    for m in matches:
                        if str(m).lower() == q_lower:
                            return str(m)
                    return str(matches[0])
            if hasattr(graph_store, "has_node") and await graph_store.has_node(q):
                return q
        except Exception as e:
            logger.warning(f"resolve graph label 失败，回落原始 query: {e}")
        return q

    async def async_get_graph_data(self, max_nodes: Optional[int] = None, query: Optional[str] = None) -> dict:
        return await self._await_graph(self._graph_data_on_loop(max_nodes, query))

    async def _graph_data_on_loop(self, max_nodes, query) -> dict:
        async with self._mutation_lock:
            return await self._graph_data_unlocked(max_nodes, query)

    async def _graph_data_unlocked(
        self,
        max_nodes: Optional[int] = None,
        query: Optional[str] = None,
    ) -> dict:
        """按关键词获取图谱子图（默认不全量 *），供前端可视化"""
        if not self.is_available():
            return {"ok": False, "message": self._error or "LightRAG 不可用", "nodes": [], "edges": []}
        self._lazy_init()
        await self._ensure_storages_async()
        if not self._ready:
            return {"ok": False, "message": self._error or "存储初始化失败", "nodes": [], "edges": []}
        try:
            # 前端可视化默认限额；全量仅当显式 query="*" 且传入较大 max_nodes
            limit_nodes = max_nodes if max_nodes is not None else 150
            raw_query = (query or "").strip() or "*"
            kg_query = await self._resolve_graph_label(raw_query)
            if kg_query == "*" and max_nodes is None:
                limit_nodes = min(limit_nodes, 200)
            graph = await self._rag.get_knowledge_graph(kg_query, max_nodes=limit_nodes)
            nodes = []
            edges = []
            if graph:
                # KnowledgeGraph 是 Pydantic 模型，不是 dict
                kg_nodes = getattr(graph, "nodes", None) or (graph.get("nodes") if isinstance(graph, dict) else [])
                kg_edges = getattr(graph, "edges", None) or (graph.get("edges") if isinstance(graph, dict) else [])
                for n in (kg_nodes or []):
                    n_id = n.id if not isinstance(n, dict) else n.get("id", "")
                    n_labels = n.labels if not isinstance(n, dict) else n.get("labels", [])
                    n_props = n.properties if not isinstance(n, dict) else n.get("properties", {})
                    nodes.append({
                        "id": n_id,
                        "name": n_id,
                        "type": n_labels[0] if n_labels else "entity",
                        "description": (n_props.get("description", "") or "")[:200],
                    })
                for e in (kg_edges or []):
                    e_id = e.id if not isinstance(e, dict) else e.get("id", "")
                    e_type = e.type if not isinstance(e, dict) else e.get("type", "")
                    e_source = e.source if not isinstance(e, dict) else e.get("source", "")
                    e_target = e.target if not isinstance(e, dict) else e.get("target", "")
                    e_props = e.properties if not isinstance(e, dict) else e.get("properties", {})
                    edges.append({
                        "source": e_source,
                        "target": e_target,
                        "label": e_type or e_props.get("description", ""),
                        "weight": e_props.get("weight", 1),
                    })
            return {
                "ok": True,
                "nodes": nodes,
                "edges": edges,
                "query": raw_query,
                "resolved_query": kg_query,
            }
        except Exception as e:
            logger.error(f"get_graph_data 失败: {e}")
            return {"ok": False, "message": str(e), "nodes": [], "edges": []}
