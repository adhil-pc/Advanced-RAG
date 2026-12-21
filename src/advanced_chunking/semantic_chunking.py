import sys
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
import numpy as np

PROJECT_ROOT=Path(__file__).resolve().parent[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CHUNK_OVERLAP,CHUNK_SIZE, SIMILARITY_BREAKPOINT_PERCENTILE
from llm_client import get_embeddings
from rag_utils import load_documents, print_banner

def split_sentences(text:str) -> list[str]:
    import re

    normalized=text.replace("\n"," ")
    pieces=re.split(r"(?<=[.!?])\s+", normalized)
    return [piece.strip() for piece in pieces if len(piece.strip()) >40 ]

def cosine_similarity(left:list, right:list) -> float:
    #if left=[1,2] -> array([1.0,2,0])
    left_vector=np.asarray(left, dtype=float)
    right_vector=np.asarray(right, dtype=float)

    # Calculating the magnitude of each vector using np.linalg.norm()
    #Example: [3,4] mag=5, [1,0] mag=1
    # Denominator = 5*1=5
    denominator = float(np.linalg.norm(left_vector)* np.linalg.norm(right_vector))
    if denominator == 0.0:
        return 0
    return float(np.dot(left_vector,right_vector)/denominator)

def semantic_chunks(sentences:list[str], embeddings) -> tuple[list[str],float]:
    """Group sentences into chunks based on their semantic similarity
    Returns:
        chunks: Group of sentences that are semantically related.
        threshold: The similarity score used to decide where to split.
    
    """
    #Convert each sentence into embed vectr
    vectors=embeddings.embed_documents(sentences)

    similarities = [
        cosine_similarity(vectors[index], vectors[index+1]) for index
        in range(len(vectors)-1)
    ]

    #Calculate the percentile-based threshold used to identify toipic boundaries
    threshold=float(np.percentile(similarities, SIMILARITY_BREAKPOINT_PERCENTILE))

    print_banner("Similarity between neighboring sentences.")
    print(
        f"A new chunk starts when similarity is at or below the "
        f"{SIMILARITY_BREAKPOINT_PERCENTILE}th percentile ({threshold})"
    )


    for index, similarity in enumerate(similarities):
        marker = "BREAK" if similarity <=threshold else ""
        preview=sentences[index+1][:70] #display only the first 70 characters
        print(f"{index:02d} -> {index+1:02d} {similarity:.3f}{marker} {preview}")

    #Start the first chunk with the first sentence
    groups:list[list[str]] = [[sentences[0]]]

    for index,similarity in enumerate(similarities):
        if similarity<=threshold:
            groups.append([sentences[index+1]])
        else:
            groups[-1].append(sentences[index+1])

    chunks = [" ".join(group) for group in groups]
    return chunks, threshold

def main() -> None:
    print_banner("Semantic Chunking")
    source_name="operation_brief.txt"
    print(f'Document:{source_name}. It changes the subject abruptly and has no markdown '
          'headings, so the breaks have to come from meaning rather than from headings.')
    selected = [
        document for document in load_documents()
        if document.metadata.get('file_name')==source_name
    ]
    if not selected:
        raise FileNotFoundError(
            f"{source_name} was not loaded."
        )

    sentences = split_sentences(selected[0].page_content)
    print(f"Sentences used : {len(sentences)}")
    if len(sentences) < 4:
        raise RuntimeError("Need at least 4 sentences to demonstrate semanrtic breaks.")

    chunks, threshold = semantic_chunks(sentences, get_embeddings())

    print_banner("Semantic Chunks")
    print(f"Threshold: {threshold:.3f}")
    print(f"Chunk count: {len(chunks)}")
    for index, chunk in enumerate(chunks, start=1):
        print(f"\n---Semantic chunk {index} ({len(chunk)} characters)---")
        print(chunk)

    character_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    character_chunks=character_splitter.split_text(sentences[0].page_content)
    print_banner("Same document split by character count - for comparison")
    print(
        f"Recursive character splitting produced {len(character_chunks)} chunks"
        f"of about {CHUNK_SIZE} characters. Those cut follows length, not topic."
    )
    for index,chunk in enumerate(character_chunks, start=1):
        print(f"\n--- Character chunk {index} ({len(chunk)} characters)---")
        print(chunk.strip())
if __name__=="__main__":
    main()