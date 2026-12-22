import sys
from pathlib import Path

PROJECT_ROOT=Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from config import TOP_K
from rag_utils import create_faiss_store,display_documents, load_documents,print_banner,split_documents

def main() -> None:
    print_banner("Dense Retrieval")
    query = "How can a customer get their money back if Atlas CRM is not a fit?"
    print(f"User Query : {query}")
    print(
        "The query says 'money back' and 'not a fit'."
        "The source document says 'refund' and 'reverse the invoice'."
        "Dense search can connect those different words."
    )

    chunks=split_documents(load_documents())
    store=create_faiss_store(chunks)
    found=store.similarity_search_with_score(query, TOP_K)
    documents=[document for document ,_score in found]
    distance=[round(float(score),4) for _document,score in found]
    display_documents(
        documents,
        distance,
        scores_label="FAISS SCORE (lower is closer)",
        heading="Closest packages",
    )
if __name__=="__main__":
    main()