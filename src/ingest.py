"""RAG ingestion: policy markdown -> chunks -> embeddings -> Chroma.

Pipeline
--------
``data/*.md`` -> parse front matter -> split on ``##`` headings -> (optionally
sub-split oversized sections) -> embed with all-MiniLM-L6-v2 -> upsert into a
persistent Chroma collection.

Design decisions
----------------
* **Heading-aware chunking, not a fixed character window.** A policy document
  is already written in self-contained sections ("Carryover", "Sick leave").
  Splitting on those boundaries means a retrieved chunk is a complete thought,
  which is exactly what makes a grounded citation defensible. A blind 500-char
  window would routinely cut a rule in half and strand the exception from the
  rule it modifies. Oversized sections still get a windowed sub-split with
  overlap, so the chunk size stays bounded.

* **Deterministic chunk ids.** The id is derived from source + heading +
  index, so re-running ingestion *upserts* rather than duplicating. You can
  run ``python -m src.ingest`` as often as you like.

* **Metadata carries the source filename.** This is the whole basis of
  citation: the retrieval node cannot cite what ingestion did not record.

* **Cosine distance.** The collection is configured for cosine space so that
  ``similarity = 1 - distance`` is a meaningful 0..1 number we can threshold
  against in ``config.MIN_RETRIEVAL_SIMILARITY``.
"""

from __future__ import annotations

import argparse
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.utils import embedding_functions

from src import config


# ---------------------------------------------------------------------------
# Chunk type
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PolicyChunk:
    """One embeddable unit of policy text, with everything needed to cite it."""

    chunk_id: str
    text: str
    source: str  # filename, e.g. "paid_time_off.md" -- the citation anchor
    policy_id: str  # e.g. "POL-HR-001"
    category: str  # one of config.KNOWN_CATEGORIES
    title: str  # human-readable document title
    heading: str  # the "## ..." section this chunk came from

    def metadata(self) -> dict[str, str]:
        """Chroma metadata. Flat str->str; Chroma rejects nested structures."""
        return {
            "source": self.source,
            "policy_id": self.policy_id,
            "category": self.category,
            "title": self.title,
            "heading": self.heading,
        }


# ---------------------------------------------------------------------------
# Front matter parsing
# ---------------------------------------------------------------------------
_FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)


def parse_front_matter(raw: str) -> tuple[dict[str, str], str]:
    """Split ``---`` front matter from the markdown body.

    Hand-rolled rather than pulling in PyYAML: the front matter here is a flat
    ``key: value`` block, and depending on a transitive dependency we never
    declared would be a trap for whoever installs this next.

    Returns:
        ``(metadata, body)``. Missing front matter yields ``({}, raw)``.
    """
    match = _FRONT_MATTER_RE.match(raw)
    if not match:
        return {}, raw

    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip().strip("\"'")

    return meta, raw[match.end():]


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
def _slugify(text: str) -> str:
    """Lowercase, hyphenated, filesystem/id-safe version of a heading."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "section"


def _window(text: str, size: int, overlap: int) -> Iterator[str]:
    """Yield overlapping character windows over ``text``.

    Only used for sections that exceed the chunk cap. The overlap keeps a rule
    and its immediately following exception inside at least one window.
    """
    if len(text) <= size:
        yield text
        return

    step = max(size - overlap, 1)
    for start in range(0, len(text), step):
        piece = text[start:start + size]
        if piece.strip():
            yield piece
        if start + size >= len(text):
            break


def split_into_sections(body: str) -> list[tuple[str, str]]:
    """Split a markdown body into ``(heading, section_text)`` pairs.

    The ``# Title`` line is dropped (it is already in the front matter) and
    everything is grouped under the nearest preceding ``##`` heading. Text
    appearing before the first ``##`` is grouped under "Overview".
    """
    sections: list[tuple[str, list[str]]] = []
    current_heading = "Overview"
    current_lines: list[str] = []

    for line in body.splitlines():
        if line.startswith("## "):
            # Flush the previous section before starting a new one.
            if any(ln.strip() for ln in current_lines):
                sections.append((current_heading, current_lines))
            current_heading = line[3:].strip()
            current_lines = []
        elif line.startswith("# "):
            continue  # document title; redundant with front matter
        else:
            current_lines.append(line)

    if any(ln.strip() for ln in current_lines):
        sections.append((current_heading, current_lines))

    return [(h, "\n".join(ls).strip()) for h, ls in sections]


def chunk_document(path: Path) -> list[PolicyChunk]:
    """Read one policy file and turn it into citable chunks."""
    raw = path.read_text(encoding="utf-8")
    meta, body = parse_front_matter(raw)

    source = path.name
    policy_id = meta.get("policy_id", "UNKNOWN")
    category = meta.get("category", "unknown")
    title = meta.get("title", path.stem.replace("_", " ").title())

    if category not in config.KNOWN_CATEGORIES:
        raise ValueError(
            f"{source}: front-matter category {category!r} is not one of "
            f"{config.KNOWN_CATEGORIES}"
        )

    chunks: list[PolicyChunk] = []
    for heading, section_text in split_into_sections(body):
        if not section_text:
            continue
        slug = _slugify(heading)
        for i, piece in enumerate(
            _window(section_text, config.MAX_CHUNK_CHARS, config.CHUNK_OVERLAP_CHARS)
        ):
            chunks.append(
                PolicyChunk(
                    chunk_id=f"{source}::{slug}::{i}",
                    # Prepending the title and heading gives the embedder
                    # context it would otherwise lose: "Carryover" alone is
                    # ambiguous, "Paid Time Off Policy > Carryover" is not.
                    text=f"{title} > {heading}\n\n{piece.strip()}",
                    source=source,
                    policy_id=policy_id,
                    category=category,
                    title=title,
                    heading=heading,
                )
            )

    return chunks


def load_all_chunks(data_dir: Path | None = None) -> list[PolicyChunk]:
    """Chunk every policy document in ``data_dir``."""
    directory = data_dir or config.DATA_DIR
    paths = sorted(p for p in directory.glob("*.md") if p.is_file())
    if not paths:
        raise FileNotFoundError(f"no policy documents found in {directory}")

    chunks: list[PolicyChunk] = []
    for path in paths:
        chunks.extend(chunk_document(path))
    return chunks


# ---------------------------------------------------------------------------
# Chroma
# ---------------------------------------------------------------------------
#: Chroma's folder name for the model it downloads. Mirrors
#: ``ONNXMiniLM_L6_V2.MODEL_NAME``; see ``_embedding_function`` for why we
#: need it.
_ONNX_MODEL_NAME: str = "all-MiniLM-L6-v2"


def _embedding_function() -> Any:
    """The local ONNX all-MiniLM-L6-v2 embedder.

    Runs on CPU with no API key. The model (~86MB) is downloaded once on first
    use and cached, which is why the first ingest is slower than later ones.

    When ``config.ONNX_MODEL_DIR`` is set we redirect that cache. Chroma
    computes the path from ``Path.home()`` when the class is defined and
    exposes no setting for it, so patching the class attribute is the
    available hook. It must be the *class*, not the instance:
    ``DefaultEmbeddingFunction`` is a lazy proxy that constructs its own
    ``ONNXMiniLM_L6_V2`` internally, so an instance-level override would never
    be seen.

    The attribute is verified before patching so that an upstream rename fails
    loudly here, rather than silently falling back to a read-only path and
    surfacing as an unexplained permission error on the first query.
    """
    if config.ONNX_MODEL_DIR is not None:
        from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import (
            ONNXMiniLM_L6_V2,
        )

        if not hasattr(ONNXMiniLM_L6_V2, "DOWNLOAD_PATH"):
            raise RuntimeError(
                "chromadb's ONNXMiniLM_L6_V2 no longer exposes DOWNLOAD_PATH; "
                "HELPDESK_ONNX_MODEL_DIR can no longer redirect the model cache."
            )

        target = config.ONNX_MODEL_DIR / _ONNX_MODEL_NAME

        # The directory may be pre-populated and read-only -- that is the
        # point of the serverless deployment, where the model ships inside the
        # bundle so it never has to be downloaded into a /tmp that the
        # dependencies have already filled. Only create it when it is actually
        # missing, and let a read-only filesystem pass quietly: if the model is
        # already there, Chroma writes nothing.
        if not target.exists():
            try:
                target.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass

        ONNXMiniLM_L6_V2.DOWNLOAD_PATH = str(target)

    return embedding_functions.DefaultEmbeddingFunction()


def get_collection(persist_dir: Path | None = None) -> Collection:
    """Open (or create) the persistent policy collection.

    Shared by ``ingest.py`` and the ``retrieve_policy`` graph node so both
    sides agree on the embedding function and distance metric. Getting those
    two out of sync is the classic silent RAG bug.
    """
    directory = persist_dir or config.CHROMA_DIR
    directory.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(directory))
    return client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        embedding_function=_embedding_function(),
        # Cosine space makes `similarity = 1 - distance` well defined in 0..1.
        metadata={"hnsw:space": "cosine"},
    )


def ingest(
    data_dir: Path | None = None,
    persist_dir: Path | None = None,
    reset: bool = False,
) -> int:
    """Run the full ingestion pipeline.

    Args:
        data_dir: Where the policy markdown lives.
        persist_dir: Where Chroma writes its files.
        reset: Delete the existing store first. Use when documents were
            removed or renamed, since upsert alone cannot delete stale chunks.

    Returns:
        The number of chunks written.
    """
    directory = persist_dir or config.CHROMA_DIR
    if reset and directory.exists():
        shutil.rmtree(directory)

    chunks = load_all_chunks(data_dir)
    collection = get_collection(persist_dir)

    # upsert (not add) so re-running is idempotent on stable chunk ids.
    collection.upsert(
        ids=[c.chunk_id for c in chunks],
        documents=[c.text for c in chunks],
        metadatas=[c.metadata() for c in chunks],
    )
    return len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest policy docs into Chroma.")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="delete the existing Chroma store before ingesting",
    )
    args = parser.parse_args()

    count = ingest(reset=args.reset)
    collection = get_collection()

    print(f"Ingested {count} chunks from {config.DATA_DIR}")
    print(f"Collection '{config.COLLECTION_NAME}' now holds {collection.count()} chunks")
    print(f"Persisted to {config.CHROMA_DIR}")


if __name__ == "__main__":
    main()
