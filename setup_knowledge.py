"""Knowledge base setup script for the Customer Support Resolution Agent.

Initializes a LanceDB vector database from the 18 markdown knowledge base
articles in the knowledge_base/ directory. Run this once before using the agent.

Usage:
    python setup_knowledge.py                # Load (skip if already exists)
    python setup_knowledge.py --recreate     # Force rebuild from scratch

Uses SentenceTransformerEmbedder (all-MiniLM-L6-v2) — NO API key required for embedding.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    pass  # python-dotenv not installed; rely on shell env

from agno.knowledge.knowledge import Knowledge
from agno.vectordb.lancedb import LanceDb, SearchType
from agno.knowledge.embedder.sentence_transformer import SentenceTransformerEmbedder


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

KB_DIR = Path(__file__).parent / "knowledge_base"
LANCEDB_URI = str(Path(__file__).parent / "tmp" / "lancedb")
LANCEDB_TABLE = "support_kb"


def create_knowledge_base() -> Knowledge:
    """Create and return the Knowledge instance backed by LanceDB.

    This function is also imported by agent.py to give the agent access
    to the same knowledge base.
    """
    knowledge_base = Knowledge(
        name="customer_support_kb",
        description=(
            "Knowledge base containing customer support articles covering "
            "shipping, returns, refunds, warranty, cancellations, tracking, "
            "international shipping, product care, account issues, and more."
        ),
        vector_db=LanceDb(
            uri=LANCEDB_URI,
            table_name=LANCEDB_TABLE,
            search_type=SearchType.hybrid,
            embedder=SentenceTransformerEmbedder(id="sentence-transformers/all-MiniLM-L6-v2", dimensions=384),
        ),
    )
    return knowledge_base


def load_kb_articles(knowledge_base: Knowledge, recreate: bool = False) -> None:
    """Load all markdown articles from the KB directory into the knowledge base."""
    md_files = sorted(KB_DIR.glob("*.md"))

    if not md_files:
        print("ERROR: No .md files found in knowledge_base/ directory!")
        sys.exit(1)

    print(f"Found {len(md_files)} markdown articles")

    # If recreating, drop existing table so it's rebuilt from scratch
    if recreate and knowledge_base.vector_db:
        try:
            if knowledge_base.vector_db.exists():
                knowledge_base.vector_db.drop()
                print("Dropped existing vector database table")
        except Exception as e:
            print(f"WARNING: Could not drop existing DB: {e}")

    # Ensure table is initialized/created
    if knowledge_base.vector_db:
        knowledge_base.vector_db.create()

    # Add each file using add_content with path= keyword
    # Agno auto-detects the appropriate reader from the file extension
    print(f"Indexing {len(md_files)} articles into LanceDB...")

    for i, md_file in enumerate(md_files, 1):
        print(f"  [{i}/{len(md_files)}] {md_file.name}")
        knowledge_base.add_content(
            path=str(md_file),
            name=md_file.stem,
        )

    print("Knowledge base loaded successfully!")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Initialize the knowledge base vector store."
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Drop and recreate the vector database from scratch.",
    )
    args = parser.parse_args()

    print(f"Knowledge base articles directory: {KB_DIR}")

    # Create and load
    kb = create_knowledge_base()
    load_kb_articles(kb, recreate=args.recreate)

    print(f"LanceDB stored at: {LANCEDB_URI}")
    print(f"Table: {LANCEDB_TABLE}")


if __name__ == "__main__":
    main()
