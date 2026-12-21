import sys
from pathlib import Path

PROJECT_ROOT=Path(__file__).resolve().parent[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_utils import load_documents,print_banner
from config import CHUNK_OVERLAP, CHUNK_SIZE


def main() -> None:
    print_banner("Recursive Character Chunking")
    print(
        "This scripts splits one policy on characters."
    )
    print(f"Chunk Size : {CHUNK_SIZE} characters")
    print(f"Chunk Overlap : {CHUNK_OVERLAP} characters")
    print("Seperators, tried in this order: blankline, newline, sentence, space.")

    source_name="hr_leave_policy.txt"
    selected=[
        document for document in load_documents()
        if document.metadata.get("file_name")==source_name
    ]

    if not selected:
        raise FileExistsError(f"{source_name} was not loaded.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n","\n",". "," ",""],
    )
    chunks=splitter.split_documents(selected)

    print_banner(f"Chunks from {source_name}")
    print(f"Source Characters: {len(selected[0].page_content)}")
    print(f"Chunk count:{len(chunks)}")

    for index, chunk in enumerate(chunks):
        text=chunk.page_content.strip()
        print(f"\n--- Chunk {index} ({len(text)} characters.)")
        print(text)
    print_banner("Where neighboring chunks overlap")
    print(
        f"The overlap setting is {CHUNK_OVERLAP} characters. LangChain copies a "
        "previous piece into the next chunk only when that piece is no longer "
        "than the overlap. A whole paragraph longer than the overlap is not copied, "
        "so some boundaries share no text."
    )
    for index in range(len(chunks) - 1):
        current = chunks[index].page_content.strip()
        following = chunks[index + 1].page_content.strip()
        shared = 0
        for size in range(1, min(len(current), len(following)) + 1):
            if current[-size:] == following[:size]:
                shared = size
        print(f"\nChunk {index} -> chunk {index + 1} | shared characters: {shared}")
        print(f"End of chunk {index}:   {current[-90:]}")
        print(f"Start of chunk {index + 1}: {following[:90]}")

    print(
        "\nNotice that a heading can land in one chunk while its first rule "
        "lands in the next. Structure-aware chunking is the lesson that repairs that."
    )


if __name__ == "__main__":
    main()
