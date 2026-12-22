import re
import sys
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

PROJECT_ROOT=Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from  config import CHUNK_SIZE,CHUNK_OVERLAP
from rag_utils import load_documents, print_banner

HEADING_PATTERN = re.compile(r"^(#{1,3})\s+(.*\S)\s*$")


def sections_from_markdown(text:str) -> list[dict]:
    """
    Split Markdown text into sections based on headings.

    Returns:
        A list of dictionaries containing each sections's title, heading path, and body.
    
    """
    sections = []
    heading_stack: list[str] = [] # Tracks headings at different levels (H1, H2, H3).
    title="Introduction" #Default title for content before the first heading.
    path="Introduction"
    buffer: list[str] = [] #Temporarily collect lines belonging to the current sections.

    def save_section() -> None:
        body = "\n".join(buffer).strip()
        if body:
            sections.append({"title":title, "path":path, "body":body})

    for line in text.splitlines(): #Prepare the markdown document one line at a time.
        match = HEADING_PATTERN.match(line)
        if match is None:
            buffer.append(line)
            continue
        save_section()

        buffer = [] #Start a fresh buffer for next section
        level = len(match.group(1)) #Determine the heading level from the number of # symbols
        title = match.group(2).strip()
        heading_stack=heading_stack[: level-1] #Remove headings from deeper/previous levels
        heading_stack.append(title)
        path=" > ".join(heading_stack)

    save_section()
    return sections

def chunk_for_section(section:dict, splitter:RecursiveCharacterTextSplitter) -> list[str]:
    """Keep the heading of every piece of a section."""
    body_pieces=splitter.split_text(section['body'])
    chunks=[]
    for piece in body_pieces:
        chunks.append(f"Section: {section['path']}\n\n{piece.strip()}")
    return chunks


def demonstrate(documents, file_name:str) -> None:
    """select only the documents whose metadata contains the requested file name"""
    selected = [
        document for document in documents
        if document.metadata.get("file_name")==file_name
    ]
    if not selected:
        raise FileNotFoundError(
            f"{file_name} was not loaded"
        )

    text = selected[0].page_content
    sections=sections_from_markdown(text)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n","\n",". "," ",""],
    )

    print_banner(file_name)
    print(f"Sections Found:{len(sections)}")
    for section in sections:
        print(f"-{section['path']} ({len(section['body'])} characters.)")

    print_banner(f"Structure-aware chunks for {file_name}")
    chunk_number = 0
    for section in sections:
        for chunk in chunk_for_section(section, splitter):
            chunk_number+=1
            print(f"\n---Chunk {chunk_number} ({len(chunk)} characters.)")
            print(chunk)
    print(f"\nTotal Structure-aware chunks: {chunk_number}")

def main() -> None:
    print_banner("Structure-Aware Chunking")
    document=load_documents()
    demonstrate(document, "hr_leave_policy.txt")
    demonstrate(document,"it_security_policy.txt")

if __name__=="__main__":
    main()