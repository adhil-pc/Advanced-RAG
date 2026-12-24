import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CHAT_MODEL, LONG_CONTEXT_TOP_K, TOKEN_BUDGET
from llm_client import chat
from rag_utils import (
    count_tokens,
    create_faiss_store,
    document_label,
    load_documents,
    print_banner,
    split_documents,
)


def select_within_budget(documents) -> tuple[list, list]:
    """Keep best-first passages while they still fit in the token budget."""
    selected = []
    used_tokens = 0
    dropped = []
    for document in documents:
        tokens = count_tokens(document.page_content)
        if used_tokens + tokens > TOKEN_BUDGET:
            dropped.append((document, tokens))
            continue
        selected.append(document)
        used_tokens += tokens
    return selected, dropped


def main() -> None:
    print_banner("Long-context retrieval")
    print(f"Chat model: {CHAT_MODEL}")
    print(f"Token budget: {TOKEN_BUDGET}")
    question = (
        "What was Northwind Q4 2024 revenue, how many annual leave days does the "
        "2024 policy allow, and what is the domestic hotel cap?"
    )
    print(f"Question: {question}")

    chunks = split_documents(load_documents())
    corpus_tokens = sum(count_tokens(chunk.page_content) for chunk in chunks)
    store = create_faiss_store(chunks)
    found = store.similarity_search_with_score(question, k=LONG_CONTEXT_TOP_K)
    retrieved = [document for document, _score in found]

    print_banner("Retrieved passages before the budget")
    print(f"Chunks in the full knowledge base: {len(chunks)} ({corpus_tokens} tokens)")
    print(f"Chunks retrieved: {len(retrieved)}")
    for index, (document, score) in enumerate(found, start=1):
        tokens = count_tokens(document.page_content)
        print(
            f"{index}. {document_label(document)} | {tokens} tokens | "
            f"distance {float(score):.4f}"
        )

    selected, dropped = select_within_budget(retrieved)
    selected_tokens = sum(count_tokens(document.page_content) for document in selected)
    print_banner("After the token budget")
    print(f"Kept {len(selected)} passages and {selected_tokens} tokens.")
    print(f"Full corpus tokens that were not sent: {corpus_tokens - selected_tokens}")
    if dropped:
        print("Dropped because they did not fit:")
        for document, tokens in dropped:
            print(f"- {document_label(document)} ({tokens} tokens)")
    else:
        print("Every retrieved passage fit inside the budget.")

    context = "\n\n".join(
        f"[{document_label(document)}]\n{document.page_content.strip()}"
        for document in selected
    )
    answer = chat(
        "Answer the question in a few sentences using only the context. "
        "If a fact is missing, say so.\n\n"
        f"Question: {question}\n\nContext:\n{context}"
    )
    print_banner("Answer from the budgeted context")
    print(answer)


if __name__ == "__main__":
    main()