import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path():
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CHAT_MODEL,TOP_K
from llm_client import chat, get_embeddings
from rag_utils import (
    create_faiss_store,
    display_documents,
    load_documents,
    print_banner,
    split_documents,
)


def hypothetical_passage(query:str) -> str:

    prompt = f"""Write a short support article passage that answer the question.
    Use the vocabulary of a technical knowledge base. Do not say that the passage 
    hypothetical. Stay under 120 words.

    Question:
    {query}
    """
    return chat(prompt)

def main() -> None:
    print_banner("HyDE Retrieval")
    print(f"Chat Model : {CHAT_MODEL}")

    query = (
        "People say they get kicked out of Atlas after a while and have to sign it again. "
        "What should the app do??"
    )
    print(f"User Query : {query}")
    hypothetical = hypothetical_passage(query)
    print_banner("Hypothetical Message")
    print(hypothetical)

    chunks = split_documents(load_documents())
    store = create_faiss_store()

    direct = store.similarity_search_with_score(query, k=TOP_K)
    display_documents(
        [document for document,_score in direct],
        [round(float(score),4) for _document, score in direct],
        scores_label="FAISS distance (lower is closer)",
        heading="Search with user query.",
    )

    embeddings = get_embeddings()
    vector = embeddings.embed_query(hypothetical)
    hyde_found = store.similarity_search_with_score_by_vector(vector, k=TOP_K)
    display_documents(
        [document for document, _score in hyde_found],
        [round(float(score),4) for _document,score in hyde_found],
        scores_label="FAISS distance (lower is closer)",
        heading="Search with user query.",
    )
if __name__=="__main__":
    main()