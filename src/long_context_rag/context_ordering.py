import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CHAT_MODEL, LONG_CONTEXT_TOP_K
from llm_client import chat
from rag_utils import (
    create_faiss_store,
    document_label,
    load_documents,
    print_banner,
    split_documents,
)

def order_for_long_context(documents):
    """Put the best passage first and the second best last.

    documents must already be ordered from most relevant to least relevant.
    Even positions fill the front. Odd positions fill the back, then the back
    is reversed so the second best passage lands at the end.
    """
    front = []
    back = []
    for index, document in enumerate(documents):
        if index % 2 == 0:
            front.append(document)
        else:
            back.append(document)
    back.reverse()
    return front + back

def main() -> None:
    print_banner("Context ordering")  # Display a heading for this demonstration.
    print(f"Chat model: {CHAT_MODEL}")  # Show which LLM is being used.

    # Define a question that requires information from multiple documents.
    question = (
        "What was Northwind Q4 2024 revenue, how many annual leave days does the "
        "2024 policy allow, and what is the domestic hotel cap?"
    )
    print(f"Question: {question}")
    print(
        "A long prompt can bury a useful passage in the middle. "
        "This script moves high-ranked passages to the start and the end."
    )

    chunks = split_documents(load_documents())  # Load source documents and split them into chunks.
    store = create_faiss_store(chunks)  # Create a FAISS vector store from the chunks.

    # Retrieve the most relevant chunks along with their similarity distances.
    found = store.similarity_search_with_score(question, k=LONG_CONTEXT_TOP_K)

    # Extract only the documents, keeping their original relevance order.
    relevance_order = [document for document, _score in found]

    print_banner("Relevance order from FAISS")
    print("Position 1 is the closest passage. Lower distance is closer.")

    # Display the retrieved documents in their original relevance order.
    for index, (document, score) in enumerate(found, start=1):
        print(f"{index}. {document_label(document)} | distance {float(score):.4f}")

    # Rearrange the documents so high-ranked passages are placed at the beginning and end.
    ordered = order_for_long_context(relevance_order)

    # Create a mapping of each document's identity to its original relevance rank.
    # id() helps us track the same document object after its order changes.
    original_position = {id(document): index for index, document in enumerate(relevance_order, start=1)}

    print_banner("Order sent in the prompt")
    last_position = len(ordered)

    # Display where each document will appear in the final prompt.
    for position, document in enumerate(ordered, start=1):
        # Label each position as start, middle, or end of the prompt.
        place = "start" if position == 1 else "end" if position == last_position else "middle"
        print(
            f"Prompt position {position} ({place}) <- "
            f"relevance rank {original_position[id(document)]} | "
            f"{document_label(document)}"
        )

    # Combine the reordered document chunks into a single context string.
    # Each chunk is labelled with its source so the LLM can distinguish them.
    context = "\n\n".join(
        f"[{document_label(document)}]\n{document.page_content.strip()}"
        for document in ordered
    )


    # Send the question and reordered context to the LLM.
    # Instruct it to answer only from the provided context.
    answer = chat(
        "Answer the question in a few sentences using only the context. "
        "The passages are ordered so the strongest evidence is at the start and the end.\n\n"
        f"Question: {question}\n\nContext:\n{context}"
    )

    print_banner("Answer from the reordered context")
    print(answer)  # Display the final LLM-generated answer.


if __name__ == "__main__":
    main()  # Execute main() only when this script is run directly.