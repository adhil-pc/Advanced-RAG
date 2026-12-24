import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CHAT_MODEL, TOP_K
from llm_client import chat
from rag_utils import (
    create_faiss_store,
    display_documents,
    document_label,
    load_documents,
    print_banner,
    split_documents,
)

def alternative_queries(query: str) -> list[str]:
    """Generate a few different phrasings of the same information need."""

    prompt = f"""Generate 3 different search queries that could find evidence for the user question.
Use different wording in each query.
Return one query per line and nothing else.

User question:
{query}
"""
    import re

    queries = []
    for line in chat(prompt).splitlines():
        # Remove numbering and unnecessary characters
        cleaned = re.sub(r"^\d+[\).\s]+", "", line).strip(" -\t")
        if cleaned:
            queries.append(cleaned)
    return queries[:3]


def main() -> None:
    print_banner("Multi-query retrieval")
    print(f"Chat model: {CHAT_MODEL}")
    query = "How does a new employee get health insurance and a laptop?"
    print(f"Original query: {query}")

    generated = alternative_queries(query)
    if not generated:
        raise RuntimeError("The model did not return any alternative queries.")
    search_queries = [query] + generated

    print_banner("Queries that will be searched")
    for index, search_query in enumerate(search_queries, start=1):
        label = "original" if index == 1 else "generated"
        print(f"{index}. ({label}) {search_query}")

    store = create_faiss_store(split_documents(load_documents()))
    combined = []
    seen_content = set()
    hit_count = 0
    duplicate_count = 0

    for search_query in search_queries:
        found = store.similarity_search_with_score(search_query, k=TOP_K)
        print_banner(f"Results for: {search_query}")
        for document, score in found:
            hit_count += 1
            print(
                f"- {document_label(document)} | "
                f"distance {float(score):.4f} | "
                f"{document.metadata.get('title')}"
            )
            if document.page_content in seen_content:
                duplicate_count += 1
                continue
            seen_content.add(document.page_content)
            combined.append(document)

    print(
        f"\nHits across all queries: {hit_count}. "
        f"Duplicates removed: {duplicate_count}. "
        f"Unique passages kept: {len(combined)}."
    )
    display_documents(combined, heading="Unique passages across all queries")


if __name__ == "__main__":
    main()
