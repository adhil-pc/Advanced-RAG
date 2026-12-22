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


from config import RRF_K,TOP_K
from rag_utils import create_faiss_store,display_documents, load_documents,print_banner,split_documents,document_label

LIST_SIZE=5 #List top 5 results from each retrieval method

def tokenize(text:str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:=[a-z0-9]+)*",text.lower())

def fuse_ranking(dense_document, sparse_document, constant: int= RRF_K) -> list[dict]:
    """Combine 2 ranked list. Rank 1 adds 1/(constant+1) to the score"""
    fused: dict[str,dict] = {}

    def add_list(documents, rank_name:str) -> None:
        for rank,document in enumerate(documents, start=1):
            key=document.page_content
            entry = fused.setdefault(
                key,
                {
                    "document":document,
                    "score":0.0,
                    "dense_rank":None,
                    "sparse_rank":None,
                },
            )
            entry['score'] += 1.0/(constant+rank)
            entry[rank_name]=rank

    add_list(dense_document,"dense_rank")
    add_list(sparse_document,"sparse_rank")

    return sorted(fused.values(), key=lambda entry:entry['score'], reverse=True )

def print_rank_table(entries:list[dict]) -> None:
    print_banner("Rank Comparison")
    print(f"RRF Score = 1/({RRF_K} + ranks). A missing rank adds nothing.")
    print(f"{'Passage':>42} {'Dense':>7} {'BM25':>7} {'RRF':>10}")
    for entry in entries:
        dense_rank=entry["dense_rank"] if entry['dense_rank'] is not None else "-"
        sparse_rank=entry['sparse_rank'] if entry['sparse_rank'] is not None else "-"
        label=document_label(entry["document"])[:42]
        print(f"{label:<42} {str(dense_rank):>7} {str(sparse_rank):>7} {entry['score']:10.6f}")


def main() -> None:
    print_banner("Hybrid Retrieval")
    query="AUTH-401 stale token and how a customer gets money back after cancelling"
    print(f"User Query : {query}")
    print(
        "The code AUTH-401 favour BM25. The words about getting money back after "
        "cancelling favour dense search. Fusion keeps strong result from both."
    )

    chunks=split_documents(load_documents())
    store=create_faiss_store(chunks)
    dense_found=store.similarity_search_with_score(query, k=LIST_SIZE)
    dense_document=[document for document,_score in dense_found]
    dense_distance=[round(float(score),4) for _document,score in dense_found]
    display_documents(
        dense_document,
        dense_distance,
        scores_label="FAISS distance (lower is closer)",
        heading="Dense List",
    )

    retriever = BM25Retriever.from_documents(chunks, preprocess_func=tokenize)
    retriever.k=LIST_SIZE
    sparse_document=retriever.invoke(query)
    all_score=retriever.vectorizer.get_scores(tokenize(query))

    score_for_document = {
        id(document):float(score)
        for document,score in zip(retriever.docs, all_score)
    }
    sparse_score = [
        round(score_for_document[id(document)],4) for document in sparse_document
    ]
    display_documents(
        sparse_document,
        sparse_score,
        scores_label="BM25 score (higher is better) ",
        heading="Sparse List",
    )

    fused=fuse_ranking(dense_document, sparse_document)
    print_rank_table(fused)
    display_documents(
        [entry['document'] for entry in fused[:TOP_K]],
        [round(entry['score'],6) for entry in fused[:TOP_K]],
        scores_label="RRF score (higher is better)",
        heading=f"Fused top {TOP_K}",
    ) 

if __name__=="__main__":
    main()