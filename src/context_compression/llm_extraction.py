import sys
from pathlib import Path

PROJECT_ROOT=Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CANDIDATE_K,  CHAT_MODEL
from llm_client import chat
from rag_utils import ( 
    create_faiss_store,
    display_documents,
    load_documents,
    print_banner,
    split_documents,
)

def extract_relevant_text(question:str, passage:str):
    """Copy helpful sentence or return an empty string"""
    prompt = f""" Question: 
    {question}

    passage:
    {passage}

    Copy only the sentences from the passage that helps answer the
    question. Do not add facts that are not in the passage,
    if nothing helps return the single word None.
    
    """
    extracted = chat(prompt).strip()
    if extracted.upper() == "NONE":
        return ""
    return extracted

def main() -> None:
    print_banner("LLM Context Extraction")
    print(f"Chat Model : {CHAT_MODEL}")
    question = (
        "What monthly premium does an employee pay for employee only cover"
        "on the Northstar Health PRO?"
    )
    print(f"Question : {question}")

    chunk = split_documents(load_documents())
    store=create_faiss_store(chunk)
    found=store.similarity_search_with_score(question, k=CANDIDATE_K)
    documents=[document for document, _score in found]
    distance=[round(float(score),4) for _document, score in found]
    display_documents(
        documents,
        distance,
        scores_label="FAISS distance (lower is closer)",
        heading="Passage before extraction",
    )

    original_text="\n\n".join(document.page_content for document in documents)
    extracts=[]
    print_banner("Extraction from each passage")
    for index, document in enumerate(documents, start=1):
        extracted=extract_relevant_text(question,document.page_content)
        print(extracted or "(Nothing Kept!)")
        if extracted:
            extracts.append(extracted)

    compressed = "\n\n".join(extracts)
    print_banner("Token Compression")
    print("The answer step below sees only the extracted evidence.")

    answer=chat(
        "Answer the question in 2 or 3 sentences using only the evidence.\n\n"
        f"Question : {question}\n\n Evidence : {compressed}"
    )
    print_banner("Answer from compressed context")
    print(answer)

if __name__=="__main__":
    main()