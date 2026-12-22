import re
import sys
import warnings
from pathlib import Path

warnings.filterwarnings(
    "ignore",
    message=r"`langchain-community` is being sunset",
    category=DeprecationWarning,
)

from langchain_community.retrievers import BM25Retriever

PROJECT_ROOT=Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from config import TOP_K
from rag_utils import create_faiss_store,display_documents, load_documents,print_banner,split_documents

def tokenize(text) -> list[str]:
    """Lowercase the text and keep error codes such as AUTH-401 as one token."""
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*",text.lower())

def main() -> None:
    print_banner("Sparse retrieval with BM25")
    query="AUTH-401" #Key word used for KEYWORD based search (BM25)
    print(f"User Query : {query}")
    print(
        "AUTH-401 is a rare exact code. BM25 should rank the troubleshooting "
        "article above passage that only talk about sign in in general words."
    )
    chunks=split_documents(load_documents())
    retriever=BM25Retriever.from_documents(chunks, preprocess_func=tokenize)
    retriever.k=TOP_K
    ranked=retriever.invoke(query)

    all_scores = retriever.vectorizer.get_scores(tokenize(query))
    scores_for_documents = {
    id(document):float(score)
    for document, score in zip(retriever.docs, all_scores)
    }

    scores = [round(scores_for_documents[id(document)],4) for document in ranked]
    display_documents(
        ranked,
        scores,
        scores_label="BM25 score (Higher is Better).",
        heading="BM25 results",
    )

if __name__=="__main__":
    main()
    