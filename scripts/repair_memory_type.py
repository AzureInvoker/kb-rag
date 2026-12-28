"""Preview/repair memory records that old code normalized to doc (memory collection only)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import get_config
from server.engine import VectorEngine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Explicitly apply after backing up the memory collection")
    args = parser.parse_args()
    cfg = get_config()
    if Path(cfg.memory_chroma_dir).resolve() == Path(cfg.chroma_dir).resolve():
        raise SystemExit("Refusing repair: KB and memory use the same directory")
    if not Path(cfg.memory_chroma_dir).is_dir():
        print("Memory directory not found; nothing to repair.")
        return
    engine = VectorEngine(chroma_dir=cfg.memory_chroma_dir, embed_model=cfg.memory_embed_model,
                          collection_name=cfg.memory_collection_name, enable_chunking=False, enable_rerank=False)
    records = engine.collection.get(where={"doc_type": "doc"}, include=["metadatas", "documents"])
    candidates = []
    for idx, doc_id in enumerate(records["ids"]):
        metadata = records["metadatas"][idx]
        brain = engine._extract_brain_meta(metadata)
        if (not brain.get("target") or "tries" not in brain or "avg_pleasure" not in brain
                or metadata.get("is_chunk")):
            continue
        item = engine._item_from_stored(doc_id, metadata, engine._stored_content(metadata, records["documents"][idx]))
        item.doc_type = "brain_memory"
        candidates.append(item)
    print(f"Candidates: {len(candidates)}; mode: {'apply' if args.apply else 'preview'}")
    if args.apply:
        for item in candidates:
            engine.add(item)
        print(f"Repaired: {len(candidates)}")


if __name__ == "__main__":
    main()
