"""Tests for the zero-LLM `hybrid_search` MCP tool."""
from __future__ import annotations

from pathlib import Path

from lore.db.lance_store import EMBED_DIM, LanceStore
from lore.db.sqlite import open_db
from lore.mcp import tools
from tests.mcp_fixtures import build_store_triple


def _vec(x: float) -> list[float]:
    v = [0.0] * EMBED_DIM
    v[0] = x
    return v


async def test_hybrid_search_fuses_vectors_bm25_codex_and_beats(tmp_path: Path):
    cfg = build_store_triple(
        tmp_path,
        books=[
            ("book-3", "The Dungeon Anarchist's Cookbook"),
            ("book-5", "The Butcher's Masquerade"),
        ],
    )
    txt3 = "Loita said Zev was sent to a temporary reeducation retreat."
    txt5 = "Zev smiled sadly and said her entire family was slaughtered because she refused to wear a pin."
    LanceStore(cfg.lancedb_dir).add_chunks([
        {"vector": _vec(0.0), "chunk_id": "book-3:38:1", "book_id": "book-3",
         "chapter_seq": 38, "text": txt3, "entity_ids": []},
        {"vector": _vec(50.0), "chunk_id": "book-5:34:1", "book_id": "book-5",
         "chapter_seq": 34, "text": txt5, "entity_ids": []},
    ])
    conn = open_db(cfg.sqlite_path)
    try:
        conn.execute(
            "INSERT INTO chunks (id, book_id, chapter_seq, scene_seq, seq, text) "
            "VALUES (?, ?, ?, 0, 1, ?)",
            ("book-3:38:1", "book-3", 38, txt3),
        )
        conn.execute(
            "INSERT INTO chunks (id, book_id, chapter_seq, scene_seq, seq, text) "
            "VALUES (?, ?, ?, 0, 1, ?)",
            ("book-5:34:1", "book-5", 34, txt5),
        )
        conn.execute(
            "INSERT INTO codex_summaries (entity_id, world_id, name, kind, summary, prompt_hash, evidence_hash) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("e-zev", 1, "Zev", "Character", "Borant kua-tin PR liaison for Carl and Donut.", "p", "e"),
        )
        conn.execute(
            "INSERT INTO codex_entries (id, entity_id, world_id, aspect, position, statement, quote, chunk_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("ce-1", "e-zev", 1, "history", 0,
             "Zev was sent to reeducation by Borant.",
             "temporary reeducation retreat", "book-3:38:1"),
        )
        conn.execute(
            "INSERT INTO beats (id, book_id, chapter_seq, part, chunk_id, kind, text, quote) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("b-1", "book-5", 34, 0, "book-5:34:1", "revelation",
             "Zev reveals her family was slaughtered because she refused to wear a pin.",
             "my entire family was slaughtered because I refused to wear a pin"),
        )
        conn.execute(
            "INSERT INTO beat_entities (beat_id, position, name, entity_id) VALUES (?, ?, ?, ?)",
            ("b-1", 0, "Zev", "e-zev"),
        )
        conn.commit()
    finally:
        conn.close()

    async def fake_embed(texts: list[str]) -> list[list[float]]:
        # Points purely at Book 3, so Book 5 must be surfaced by BM25 + beats.
        return [_vec(0.0) for _ in texts]

    res = await tools.hybrid_search(
        cfg, "Why did Zev go to reeducation and what happened to her family?",
        limit=10, embed=fake_embed,
    )
    assert "error" not in res
    chunk_ids = [c["chunk_id"] for c in res["chunks"]]
    assert "book-3:38:1" in chunk_ids
    assert "book-5:34:1" in chunk_ids
    assert len(res["entities"]) == 1
    assert res["entities"][0]["name"] == "Zev"
    assert res["entities"][0]["entries"][0]["aspect"] == "history"
    assert len(res["beats"]) == 1
    assert "slaughtered" in res["beats"][0]["text"]
    assert res["beats"][0]["entities"] == ["Zev"]
