import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CANDIDATE_K, CHAT_MODEL
from llm_client import chat
from rag_utils import (
    create_faiss_store,
    display_documents,
    load_documents,
    print_banner,
    split_documents,
)


def keep_passage(question: str, passage: str) -> tuple[bool, str]:
    """Return True when the passage helps answer the question."""
    prompt = f"""Question:
{question}

Passage:
{passage}

Does this passage contain information that helps answer the question?
Reply in this exact format:
decision | reason

decision must be KEEP or DROP.
"""
    reply = chat(prompt)
    lines = [candidate.strip() for candidate in reply.splitlines() if candidate.strip()]
    if not lines:
        return False, "empty response"
    line = next(
        (
            candidate
            for candidate in lines
            if "KEEP" in candidate.upper() or "DROP" in candidate.upper()
        ),
        lines[0],
    )
    decision, _separator, reason = line.partition("|")
    normalized = decision.strip().upper()
    keep = normalized == "KEEP" or normalized.startswith("KEEP ")
    return keep, reason.strip() or line


def main() -> None:
    print_banner("Relevance filtering")
    print(f"Chat model: {CHAT_MODEL}")
    search_query = (
        "What is the monthly employee premium for health coverage, "
        "and which tasks must be finished within 30 days?"
    )
    question = "What is the employee-only monthly premium for the Northstar Health PPO?"
    print(f"Search query: {search_query}")
    print(f"Question used for filtering and the answer: {question}")
    print(
        "The search is intentionally broader than the question, so some passages "
        "about 30-day deadlines are likely distractors."
    )

    chunks = split_documents(load_documents())
    store = create_faiss_store(chunks)
    found = store.similarity_search_with_score(search_query, k=CANDIDATE_K)
    documents = [document for document, _score in found]
    display_documents(documents, heading="Candidates before filtering")

    kept = []
    dropped_tokens = 0
    print_banner("Keep or drop")
    for index, document in enumerate(documents, start=1):
        keep, reason = keep_passage(question, document.page_content)

        if keep:
            kept.append(document)
            label = "KEEP"
        else:
            dropped_tokens += max(1, len(document.page_content) // 4)
            label = "DROP"
        print(f"Passage {index}: {label} | {reason}")

    kept_text = "\n\n".join(document.page_content for document in kept)
    print_banner("Token comparison")
    print(f"Passages kept: {len(kept)} of {len(documents)}")
    print(f"Tokens removed: {dropped_tokens}")

    if not kept:
        print("Nothing was kept, so there is no answer prompt.")
        return

    answer = chat(
        "Answer the question in two or three sentences using only the evidence.\n\n"
        f"Question: {question}\n\nEvidence:\n{kept_text}"
    )
    print_banner("Answer from the kept passages")
    print(answer)


if __name__ == "__main__":
    main()
