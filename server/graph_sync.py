"""Graph synchronization helpers shared by REST, MCP, and maintenance scripts."""
from .models import KnowledgeItem
from .taxonomy import RETIRED_STATUSES, should_index_graph


def graph_item(row):
    if not row:
        return None
    item = row if isinstance(row, KnowledgeItem) else KnowledgeItem(**{
        k: v for k, v in row.items() if k in KnowledgeItem.__dataclass_fields__
    })
    if not should_index_graph(item.doc_type) or item.governance_status in RETIRED_STATUSES:
        return None
    return item


def graph_changes(before, after):
    old_items = [item for row in before if (item := graph_item(row))]
    new_items = [item for row in after if (item := graph_item(row))]
    return [item.id for item in old_items], new_items


def sync_graph(graph, before=(), after=()):
    ids, items = graph_changes(before, after)
    if not ids and not items:
        return {"ok": True, "skipped": True}
    return graph.sync_change(ids, items)


def graph_warning(result):
    return "\n\nGraph synchronization failed: " + str(result.get("message", "")) if not result.get("ok") else ""
