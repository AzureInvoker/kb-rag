"""Read-only regression tests (mocked storage/models/LLM)."""
import asyncio
import json
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.parent))
from server.engine import VectorEngine
from server.models import KnowledgeItem
from server.retrieval import Reranker, dedupe_by_parent
from server.lightrag_engine import LightRAGEngine
from server.graph_sync import graph_changes
from server.taxonomy import normalize_doc_type
from server import api


class FakeCollection:
    def __init__(self):
        self.rows = {}

    def get(self, ids=None, where=None, include=None, limit=None):
        selected = [i for i in self.rows if (ids is None or i in ids)
                    and (not where or VectorEngine._matches_where(self.rows[i]["metadata"], where))]
        # Reverse ordering to ensure parent retrieval does not depend on return order.
        selected = list(reversed(selected))[:limit]
        return {"ids": selected, "documents": [self.rows[i]["document"] for i in selected],
                "metadatas": [self.rows[i]["metadata"] for i in selected],
                "embeddings": [self.rows[i]["embedding"] for i in selected]}

    def upsert(self, ids, embeddings, documents, metadatas):
        for i, emb, doc, meta in zip(ids, embeddings, documents, metadatas):
            self.rows[i] = {"embedding": emb, "document": doc, "metadata": meta}

    def update(self, ids, metadatas):
        for i, meta in zip(ids, metadatas):
            self.rows[i]["metadata"].update(meta)

    def delete(self, ids):
        for i in ids:
            self.rows.pop(i, None)


class Encoder:
    fail = False
    def encode(self, texts):
        if self.fail:
            raise RuntimeError("mock encoder failure")
        return SimpleNamespace(tolist=lambda: [[1.0, 0.0] for _ in texts])


def make_engine():
    engine = object.__new__(VectorEngine)
    engine._collection = FakeCollection()
    engine._embedder = Encoder()
    engine._write_lock = threading.RLock()
    engine._enable_chunking = True
    engine._chunk_min_chars = 16
    engine._chunk_size = 12
    engine._chunk_overlap = 2
    engine._freshness_sla_days = {}
    engine._auto_curated_penalty = 0.5
    engine._stale_penalty = 0.85
    engine._rrf_k = 60
    engine._invalidate_bm25 = lambda: None
    return engine


class MaintenanceTests(unittest.TestCase):
    def test_memory_type_and_counters(self):
        engine = make_engine()
        item = KnowledgeItem(id="memory", doc_type="brain_memory", title="target",
                             content="note", metadata={"tries": 1, "avg_pleasure": 4, "reliability": 1.0})
        self.assertEqual(normalize_doc_type("brain_memory"), "brain_memory")
        engine.add(item)
        self.assertEqual(engine.get_by_id("memory")["doc_type"], "brain_memory")
        engine.update("memory", metadata={"tries": 2, "avg_pleasure": 0, "reliability": 0})
        self.assertEqual(engine.get_by_id("memory")["metadata"]["avg_pleasure"], 0)
        self.assertEqual(engine.get_by_id("memory")["metadata"]["reliability"], 0)

    def test_mb_remember_reuses_record_and_updates_note(self):
        from server.mcp_handler import handle_tool
        engine = make_engine()
        mem = make_engine()
        args = {"target": "synthetic", "method": "unit", "pleasure": 4, "note": "first"}
        handle_tool("mb_remember", args, engine, None, mem)
        args.update(pleasure=-4, note="second")
        handle_tool("mb_remember", args, engine, None, mem)
        self.assertEqual(len(engine.collection.rows), 0)
        self.assertEqual(len(mem.collection.rows), 1)
        item = mem.get_by_id(next(iter(mem.collection.rows)))
        self.assertEqual(item["doc_type"], "brain_memory")
        self.assertEqual(item["content"], "second")
        self.assertEqual(item["metadata"]["tries"], 2)
        self.assertEqual(item["metadata"]["avg_pleasure"], 0)
        self.assertEqual(item["metadata"]["success_count"], 1)
        self.assertEqual(item["metadata"]["fail_count"], 1)

    def test_empty_type_never_deletes(self):
        engine = make_engine()
        engine.add(KnowledgeItem(id="d", title="example", content="old"))
        for bad in ("", "  ", "unknown", None):
            with self.assertRaises(ValueError):
                engine.delete_many(bad)
        self.assertEqual(engine.get_by_id("d")["content"], "old")

    def test_failed_update_preserves_parent_and_old_chunks(self):
        engine = make_engine()
        old = "original full document " * 5
        engine.add(KnowledgeItem(id="d", title="example", content=old))
        self.assertEqual(engine.get_by_id("d")["content"], old)
        engine._embedder.fail = True
        with self.assertRaises(RuntimeError):
            engine.update("d", content="replacement")
        self.assertEqual(engine.get_by_id("d")["content"], old)
        engine._embedder.fail = False
        engine.update("d", content="replacement")
        self.assertEqual(engine.get_by_id("d")["content"], "replacement")
        self.assertEqual(set(engine.collection.rows), {"d"})

    def test_failed_upsert_restores_old_parent(self):
        engine = make_engine()
        engine.add(KnowledgeItem(id="d", title="example", content="old"))
        upsert = engine.collection.upsert
        count = 0
        def fail_once(*args, **kwargs):
            nonlocal count
            count += 1
            upsert(*args, **kwargs)
            if count == 1:
                raise RuntimeError("synthetic partial failure")
        engine.collection.upsert = fail_once
        with self.assertRaises(RuntimeError):
            engine.update("d", content="new text " * 10)
        self.assertEqual(engine.get_by_id("d")["content"], "old")
        self.assertEqual(set(engine.collection.rows), {"d"})

    def test_scoped_filter_never_relaxes(self):
        engine = make_engine()
        rows = [{"id": "A", "score": 0.9, "rrf_score": 0.02, "app": "wrong"}]
        self.assertEqual(engine._postprocess_results(rows, n_results=5, app="target"), [])
        where = engine._build_where(doc_type="doc", app="target", game="game")
        self.assertTrue(engine._matches_where({"doc_type": "doc", "app": "target", "game": "game"}, where))
        self.assertFalse(engine._matches_where({"doc_type": "doc", "app": "wrong", "game": "game"}, where))

    def test_rerank_order_survives_postprocessing(self):
        engine = make_engine()
        rows = [{"id": "A", "score": .05, "rrf_score": .05}, {"id": "B", "score": .03, "rrf_score": .03}]
        reranker = Reranker("fake")
        reranker._model = SimpleNamespace(predict=lambda pairs: [-1, 5])
        rows = reranker.rerank("query", rows, 2)
        for rank, row in enumerate(rows):
            row["_rank_score"] = 1 / (60 + rank + 1)
        result = engine._postprocess_results(dedupe_by_parent(rows), n_results=2)
        self.assertEqual([r["id"] for r in result], ["B", "A"])
        self.assertEqual(result[0]["rerank_score"], 5)
        self.assertEqual(result[0]["rrf_score"], .03)

    def test_doc_type_update_rebuilds_chunk_layout(self):
        engine = make_engine()
        engine.add(KnowledgeItem(id="d", title="example", content="long text " * 10, doc_type="doc"))
        self.assertGreater(len(engine.collection.rows), 1)
        engine.update("d", doc_type="ui_control", app="test.app", metadata={"control_id": "button"})
        self.assertEqual(set(engine.collection.rows), {"d"})
        self.assertEqual(engine.get_by_id("d")["doc_type"], "ui_control")
        self.assertEqual(engine.get_by_id("d")["app"], "test.app")

    def test_graph_lifecycle_routing(self):
        old = KnowledgeItem(id="d", title="title", content="a long document for graph")
        retired = KnowledgeItem(id="d", title="title", governance_status="archived")
        self.assertEqual(graph_changes([old], [retired]), (["d"], []))
        self.assertEqual(graph_changes([retired], [old]), ([], [old]))
        self.assertEqual(graph_changes([], [KnowledgeItem(id="mem", doc_type="brain_memory")]), ([], []))

    def test_graph_sync_async_and_sync_same_loop(self):
        cfg = SimpleNamespace(lightrag_enabled=True, lightrag_working_dir="ignored")
        graph = LightRAGEngine(cfg)
        graph._dirty_path = lambda: SimpleNamespace(exists=lambda: False)
        graph._ready = True
        graph._storages_initialized = True
        calls = []
        async def insert(texts, ids):
            calls.append(("insert", id(asyncio.get_running_loop()), ids))
            return "track"
        async def delete(doc_id):
            calls.append(("delete", id(asyncio.get_running_loop()), doc_id))
            return SimpleNamespace(status="success")
        graph._rag = SimpleNamespace(ainsert=insert, adelete_by_doc_id=delete)
        try:
            self.assertTrue(graph.insert(["long enough document"], ["d"])["ok"])
            item = KnowledgeItem(id="d", title="title", content="new long content")
            self.assertTrue(asyncio.run(graph.async_sync_change(["d"], [item]))["ok"])
            self.assertEqual([c[0] for c in calls], ["insert", "delete", "insert"])
            self.assertEqual(len({c[1] for c in calls}), 1)
        finally:
            graph._loop.call_soon_threadsafe(graph._loop.stop)

    def test_asgi_http_add_delete_and_auth_without_startup(self):
        import httpx
        engine = make_engine()
        graph = SimpleNamespace(sync_change=lambda before, after: {"ok": True})
        cfg = SimpleNamespace(api_token="fake-test-token", freshness_sla_days={})
        async def exercise():
            transport = httpx.ASGITransport(app=api.app, client=("127.0.0.1", 12345))
            async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
                body = {"title": "test item", "content": "body"}
                self.assertEqual((await client.post("/api/v1/items", json=body)).status_code, 401)
                headers = {"Authorization": "Bearer fake-test-token"}
                response = await client.post("/api/v1/items", json=body, headers=headers)
                self.assertEqual(response.status_code, 201, response.text)
                item_id = response.json()["id"]
                response = await client.delete("/api/v1/items", params={"doc_type": ""}, headers=headers)
                self.assertEqual(response.status_code, 400, response.text)
                self.assertEqual(engine.get_by_id(item_id)["content"], "body")
                response = await client.patch("/api/v1/items/" + item_id, json={"content": "new"}, headers=headers)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(engine.get_by_id(item_id)["content"], "new")
                response = await client.delete("/api/v1/items/" + item_id, headers=headers)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertIsNone(engine.get_by_id(item_id))
        with patch.object(api, "get_config", return_value=cfg), patch.dict(
            api.app.state._state, {"cfg": cfg, "engine": engine, "lightrag": graph}
        ):
            asyncio.run(exercise())

    def test_auth_middleware_and_add_conversion(self):
        from starlette.requests import Request
        from starlette.responses import JSONResponse
        async def next_handler(req):
            return JSONResponse({"ok": True})
        def request(host, client, authorization="", origin=""):
            return Request({"type":"http", "method":"POST", "scheme":"http", "path":"/",
                            "server":(host,80), "client":(client,1234),
                            "headers":[(b"host", host.encode()), (b"authorization", authorization.encode()),
                                       (b"origin", origin.encode())]})
        for token, req, expected in (
            ("", request("localhost", "127.0.0.1"), 200),
            ("", request("localhost", "192.0.2.1"), 403),
            ("", request("example.invalid", "127.0.0.1"), 403),
            ("test-secret", request("localhost", "127.0.0.1"), 401),
            ("test-secret", request("localhost", "192.0.2.1", "Bearer test-secret"), 200),
            ("test-secret", request("localhost", "192.0.2.1", "Bearer test-secret", "http://evil.invalid"), 403),
        ):
            with patch.object(api, "get_config", return_value=SimpleNamespace(api_token=token)):
                self.assertEqual(asyncio.run(api.require_api_auth(req, next_handler)).status_code, expected)
        with patch.dict(api.app.state._state, {"cfg": SimpleNamespace(freshness_sla_days={})}):
            item = api.KnowledgeItem_from_pydantic(api.ItemCreate(title="test", app="package"))
            self.assertEqual(item.app, "package")


if __name__ == "__main__":
    unittest.main(verbosity=2)
