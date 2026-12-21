"""Tests for the RAG ingestion pipeline.

Chunking and front-matter parsing are pure functions, so they are tested
directly without standing up Chroma or loading the embedding model. That keeps
this file fast; the one test that does touch the vector store is marked
``integration`` so it can be deselected.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src import config
from src.ingest import (
    chunk_document,
    load_all_chunks,
    parse_front_matter,
    split_into_sections,
)


class TestParseFrontMatter:
    def test_extracts_keys_and_strips_the_block(self) -> None:
        meta, body = parse_front_matter(
            "---\npolicy_id: POL-HR-001\ncategory: hr_leave\n---\n# Title\n\nBody."
        )
        assert meta["policy_id"] == "POL-HR-001"
        assert meta["category"] == "hr_leave"
        assert body.startswith("# Title")

    def test_missing_front_matter_returns_whole_document(self) -> None:
        meta, body = parse_front_matter("# Just a heading\n\nText.")
        assert meta == {}
        assert body.startswith("# Just a heading")

    def test_values_may_contain_colons(self) -> None:
        meta, _ = parse_front_matter("---\ntitle: Policy: The Sequel\n---\nbody")
        assert meta["title"] == "Policy: The Sequel"

    def test_quotes_are_stripped(self) -> None:
        meta, _ = parse_front_matter('---\ntitle: "Quoted"\n---\nbody')
        assert meta["title"] == "Quoted"


class TestSplitIntoSections:
    def test_splits_on_h2_headings(self) -> None:
        sections = split_into_sections(
            "# Doc\n\n## First\n\nAlpha.\n\n## Second\n\nBeta."
        )
        assert [heading for heading, _ in sections] == ["First", "Second"]
        assert "Alpha." in sections[0][1]

    def test_document_title_is_dropped(self) -> None:
        sections = split_into_sections("# Doc Title\n\n## Only\n\nText.")
        assert "Doc Title" not in sections[0][1]

    def test_text_before_the_first_heading_becomes_overview(self) -> None:
        sections = split_into_sections("Preamble text.\n\n## Later\n\nMore.")
        assert sections[0][0] == "Overview"

    def test_empty_sections_are_dropped(self) -> None:
        sections = split_into_sections("## Empty\n\n## Real\n\nContent.")
        assert [heading for heading, _ in sections] == ["Real"]


class TestChunkDocument:
    @pytest.fixture
    def policy_file(self, tmp_path: Path) -> Path:
        path = tmp_path / "test_policy.md"
        path.write_text(
            "---\n"
            "policy_id: POL-TEST-001\n"
            "category: hr_leave\n"
            "title: Test Leave Policy\n"
            "---\n"
            "# Test Leave Policy\n\n"
            "## Entitlement\n\nYou get 25 days.\n\n"
            "## Carryover\n\nYou may carry over 5 days.\n",
            encoding="utf-8",
        )
        return path

    def test_produces_one_chunk_per_section(self, policy_file: Path) -> None:
        chunks = chunk_document(policy_file)
        assert len(chunks) == 2
        assert {c.heading for c in chunks} == {"Entitlement", "Carryover"}

    def test_every_chunk_carries_its_source_filename(self, policy_file: Path) -> None:
        """Without this, citation is impossible -- the core grounding guarantee."""
        for chunk in chunk_document(policy_file):
            assert chunk.source == "test_policy.md"

    def test_chunk_text_is_prefixed_with_title_and_heading(
        self, policy_file: Path
    ) -> None:
        """Gives the embedder context: 'Carryover' alone is ambiguous."""
        chunk = next(c for c in chunk_document(policy_file) if c.heading == "Carryover")
        assert chunk.text.startswith("Test Leave Policy > Carryover")

    def test_chunk_ids_are_deterministic(self, policy_file: Path) -> None:
        """Stable ids are what make re-ingestion an upsert, not a duplication."""
        first = [c.chunk_id for c in chunk_document(policy_file)]
        second = [c.chunk_id for c in chunk_document(policy_file)]
        assert first == second

    def test_metadata_is_flat_strings(self, policy_file: Path) -> None:
        """Chroma rejects nested metadata values."""
        for chunk in chunk_document(policy_file):
            for key, value in chunk.metadata().items():
                assert isinstance(key, str)
                assert isinstance(value, str)

    def test_unknown_category_is_rejected_at_ingest(self, tmp_path: Path) -> None:
        """Fail loudly at ingest rather than silently mis-tagging a document."""
        path = tmp_path / "bad.md"
        path.write_text(
            "---\ncategory: not_a_real_category\n---\n## S\n\nText.", encoding="utf-8"
        )
        with pytest.raises(ValueError, match="category"):
            chunk_document(path)

    def test_oversized_section_is_split_with_overlap(self, tmp_path: Path) -> None:
        path = tmp_path / "long.md"
        body = "Sentence number one. " * 400  # well over MAX_CHUNK_CHARS
        path.write_text(
            f"---\ncategory: hr_leave\n---\n## Long\n\n{body}", encoding="utf-8"
        )
        chunks = chunk_document(path)
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk.text) <= config.MAX_CHUNK_CHARS + 200  # + prefix


class TestRealCorpus:
    """Guards on the shipped policy documents themselves."""

    def test_corpus_loads(self) -> None:
        chunks = load_all_chunks()
        assert len(chunks) > 20

    def test_all_chunk_ids_are_unique(self) -> None:
        """A collision would silently overwrite a chunk on upsert."""
        ids = [c.chunk_id for c in load_all_chunks()]
        assert len(ids) == len(set(ids))

    def test_every_known_category_is_represented(self) -> None:
        """Otherwise a category can be classified but never grounded."""
        covered = {c.category for c in load_all_chunks()}
        assert covered == set(config.KNOWN_CATEGORIES)

    def test_no_chunk_is_empty(self) -> None:
        for chunk in load_all_chunks():
            assert chunk.text.strip()
