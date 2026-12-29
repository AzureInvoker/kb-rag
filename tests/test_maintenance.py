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



class FidelityTests(unittest.TestCase):
    body = "  # case\r\n\r\n- step  \r\n\t1. observe\n~~~python\n    print(r'C:\\new\\run')\n~~~\n| A | B |\n|---|---|\n| 1 | 2 |\n"

    def test_rest_create_batch_and_patch_roundtrip(self):
        import httpx
        e = make_engine()
        cfg = SimpleNamespace(api_token="", freshness_sla_days={})
        graph = SimpleNamespace(sync_change=lambda ids, items: {"ok": True})
        async def exercise():
            tr = httpx.ASGITransport(app=api.app, client=("127.0.0.1", 12345))
            async with httpx.AsyncClient(transport=tr, base_url="http://localhost") as c:
                single = await c.post("/api/v1/items", json={"title": "single", "content": self.body})
                batch = await c.post("/api/v1/items/batch", json={"items": [
                    {"title": "batch", "content": self.body}, {"title": "blank", "content": " \r\n "}]})
                self.assertEqual(single.status_code, 201, single.text)
                self.assertEqual(batch.status_code, 201, batch.text)
                first = single.json()["id"]
                second, blank = batch.json()["ids"]
                for item_id, expected in [(first, self.body), (second, self.body), (blank, " \r\n ")]:
                    response = await c.get("/api/v1/items/" + item_id)
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json()["content"], expected)
                self.assertGreater(len(e._parent_record_ids(first)), 1)
                self.assertEqual((await c.patch("/api/v1/items/" + first, json={"content": ""})).json()["content"], "")
                self.assertEqual((await c.get("/api/v1/items/" + first)).json()["content"], "")
                by_id = {r["id"]: r["text"] for r in e.get_all_texts()}
                self.assertEqual(by_id[second], self.body)
        with patch.object(api, "get_config", return_value=cfg), patch.dict(
            api.app.state._state, {"cfg": cfg, "engine": e, "lightrag": graph}
        ):
            asyncio.run(exercise())

    def test_mcp_single_batch_update_and_get(self):
        from server.mcp_handler import handle_tool
        e = make_engine()
        graph = SimpleNamespace(sync_change=lambda ids, items: {"ok": False, "message": "offline-test"})
        for title, method in [("single", "kb_add"), ("batch", "kb_add_batch")]:
            args = {"title": title, "content": self.body}
            reply = handle_tool(method, {"items": [args]} if method.endswith("batch") else args, e, graph)
            self.assertIn("offline-test", reply["content"][0]["text"])
            item_id = next(row["id"] for row in e.get_all() if row["title"] == title)
            for body in (self.body, self.body + "  "):
                if body != self.body:
                    handle_tool("kb_update", {"id": item_id, "content": body}, e, graph)
                reply = handle_tool("kb_get", {"id": item_id}, e, graph)
                self.assertEqual(e.get_by_id(item_id)["content"], body)
                self.assertTrue(reply["content"][0]["text"].endswith(body))

    def test_legacy_category_and_canonical_precedence(self):
        e = make_engine()
        e.add(KnowledgeItem(id="d", title="sample", content="old", category="testcase", game="scope"))
        meta = e.collection.rows["d"]["metadata"]
        meta.pop("category")
        nested = json.loads(meta["metadata_json"])
        nested["game"] = "wrong"
        meta["metadata_json"] = json.dumps(nested)
        self.assertEqual(e.get_by_id("d")["category"], "testcase")
        self.assertEqual(e.list_parents(category="testcase", game="scope")[1], 1)
        self.assertEqual(e.list_parents(category="testcase", game="wrong")[1], 0)
        self.assertTrue(e._matches_where(meta, {"category": "testcase"}))
        self.assertFalse(e._matches_where(meta, {"game": "wrong"}))
        hit = e._hit_to_result("d", meta, "old", 0.1)
        self.assertEqual(e._postprocess_results([hit], n_results=3, game="wrong"), [])
        result = e.update("d", metadata={"category": "manual"})
        self.assertEqual(result["category"], "manual")
        self.assertEqual(e.collection.rows["d"]["metadata"]["category"], "manual")
        result = e.update("d", category="canonical", metadata={"category": "ignored"})
        self.assertEqual((result["category"], result["metadata"]["category"]), ("canonical", "canonical"))
        self.assertEqual(e.update("d", metadata={"category": ""})["category"], "")

    def test_indexed_chunk_is_a_source_slice_not_an_embedding_preview(self):
        e = make_engine()
        e._chunk_size, e._chunk_overlap = 1024, 16
        source = "  " + "x"*850 + "UNIQUE_TAIL" + " "*10 + "abcdef"*150 + "\n"
        e.add(KnowledgeItem(id="parent", title="sample", content=source))
        docs = e.collection.rows
        self.assertEqual(docs["parent_c0"]["document"], source[:1024])
        self.assertEqual(docs["parent_c1"]["document"], source[1008:])
        self.assertEqual(e.get_by_id("parent_c1")["content"], source)

    def test_chroma_open_error_does_not_unlink_store(self):
        e = make_engine()
        e._chroma_dir = Path("synthetic-storage")
        e._prepare_chroma_dir = lambda: None
        client = SimpleNamespace(PersistentClient=unittest.mock.Mock(
            side_effect=RuntimeError("unable to open database file")))
        with patch.dict(sys.modules, {"chromadb": client}), patch.object(Path, "exists", return_value=True), patch.object(Path, "unlink") as unlink:
            with self.assertRaisesRegex(RuntimeError, "unable to open"):
                e._create_chroma_client()
            client.PersistentClient.assert_called_once()
            unlink.assert_not_called()

    def test_old_chunks_keep_parent_body_without_joining_overlaps(self):
        e = make_engine()
        e.add(KnowledgeItem(id="legacy", title="old", content=self.body))
        for row in e.collection.rows.values():
            row["metadata"].pop("verbatim_body")
        self.assertGreater(len(e.collection.rows), 1)
        self.assertEqual(e.get_by_id("legacy_c1")["content"], self.body)
        self.assertEqual(e.get_all_texts()[0]["text"], self.body)
        result = e.update("legacy", category="  qa  ")
        self.assertEqual(result["metadata"]["category"], "qa")
        self.assertEqual(e.collection.rows["legacy_c1"]["metadata"]["category"], "qa")

    def test_unmarked_legacy_document_still_has_text_fallback(self):
        self.assertEqual(VectorEngine._stored_content({"content": "", "parent_content": ""}, "legacy"), "legacy")

if __name__ == "__main__":
    unittest.main(verbosity=2)
