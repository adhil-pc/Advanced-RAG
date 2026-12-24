import warnings
import ollama
from config import CHAT_MODEL
warnings.filterwarnings(
    "ignore",
    message=r"'langchain-community' is being sunset",
    category=DeprecationWarning,
)

from langchain_community.document_loaders import (
    CSVLoader,
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import json
from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DOCUMENT_DIR,
    EMBEDDING_MODEL,
    FAISS_INDEX_DIR,
    METADATA_FILE,
)

def print_banner(title:str) -> None:
    line = "="*72
    print(f"\n{line}\n{title}\n{line}")

def document_label(document:Document) -> str:
    file_name=document.metadata.get("file_name","document")
    chunk_index=document.metadata.get("chunk_index")
    if chunk_index is None:
        return file_name
    return f"{file_name} #chunk-{chunk_index}"



def load_metadata_catalog() -> dict:
    if not METADATA_FILE.exists():
        raise FileNotFoundError(
            f"Meta data file not found : {METADATA_FILE}."
            "Keep data/metadata/documents.json next to the sample documents."
        )
    with METADATA_FILE.open(encoding='utf-8') as metadata_file:
        catalog=json.load(metadata_file)

    if not isinstance(catalog, dict):
        raise ValueError("documents.json must be an object keyed by file name.")
    return catalog

def load_documents() -> list[Document]:
    """Load all kind of documents"""
    if not DOCUMENT_DIR.exists():
        raise FileNotFoundError(
            f"Document folder not found : {DOCUMENT_DIR}"
        )

    catalog=load_metadata_catalog()
    documents=[]

    for path in sorted(DOCUMENT_DIR.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue

        suffix=path.suffix.lower()

        if suffix==".txt":
            loader =TextLoader(str(path), encoding='utf-8')
        elif suffix == ".pdf":
            loader= PyPDFLoader(str(path))
        elif suffix == ".docx":
            loader = Docx2txtLoader(str(path))
        elif suffix==".csv":
            loader = CSVLoader(str(path), encoding='utf-8')
        else:
            print(f"Skipping unsupported file : {path.name}")
            continue

        file_metadata=catalog.get(path.name)
        if file_metadata is None:
            raise KeyError(
                f"{path.name} has no entry in data/metadata/documents.json."
                "Add Department, document_type, year, category, source and title."
            )

        for document in loader.load():
            merged_metadata = dict(document.metadata)
            merged_metadata.update(file_metadata)
            merged_metadata['file_name']=path.name
            merged_metadata['file_path']=str(path)
            document.metadata=merged_metadata

            if document.page_content and document.page_content.strip():
                documents.append(document)

    if not documents:
        raise FileNotFoundError(f"No documents were loaded from {DOCUMENT_DIR}")
    print(f'Loaded {len(documents)} documents parts from {DOCUMENT_DIR.name}/.')
    return documents


#Chunking
def split_documents(
        documents: list[Document],
        chunk_size: int=CHUNK_SIZE,
        chunk_overlap : int=CHUNK_OVERLAP,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n","\n",". "," ",""],
    )
    chunks = splitter.split_documents(documents)

    #Assign a sequential chunk index seperately for each source document.
    next_index:dict[str, int] = {}
    for chunk in chunks:
        chunk.metadata=dict(chunk.metadata)
        file_name=chunk.metadata.get("file_name","document")
        chunk.metadata['chunk_index']=next_index.get(file_name,0)
        next_index[file_name]=chunk.metadata['chunk_index']+1

    chunks = [chunk for chunk in chunks if chunk.page_content.strip()]
    print(f"Split those documents into {len(chunks)} chunks"
          f"({chunk_size} characters, {chunk_overlap} overlap)")
    return chunks
    

def create_faiss_store(documents:list[Document]):
    from langchain_community.vectorstores import FAISS
    from llm_client import get_embeddings

    if not documents:
        raise ValueError("Cannot build a FAISS index from an empty document list.")

    print(f"Embedding {len(documents)} passages from {EMBEDDING_MODEL}...")
    store = FAISS.from_documents(documents, get_embeddings())
    print("In Memory FAISS Index is ready.")
    return store

def save_faiss_store(store, folder=None) -> None:
    """Save FAISS index to disk. The teaching scripts keeps indexes in memory."""
    folder = FAISS_INDEX_DIR if folder is None else folder
    folder.mkdir(parents=True, exist_ok=True)
    store.save_local(str(folder))
    print(f"Saved FAISS index to {folder}")

def load_faiss_store(folder=None):
    from langchain_community.vectorstores import FAISS
    from llm_client import get_embeddings

    folder=FAISS_INDEX_DIR if folder is None else folder
    if not folder.exists():
        raise FileNotFoundError(
            f"No saved FAISS index at folder {folder}. Build one with create_faiss_store() first."
        )
    return FAISS.load_local(
        str(folder),
        get_embeddings(),
        allow_dangerous_deserialization=True,
    )

def count_tokens(text:str) -> int:
    res=ollama.generate(model=CHAT_MODEL,
                        prompt=text,
                        raw=True)
    return res["prompt_eval_count"]

def display_documents(
        documents:list[Document],
        scores: list[float] | None=None,
        scores_label: str="score",
        heading: str="Retrieved Documents",
) -> None:
    """Print message, their metadata, and optional scores."""
    print_banner(heading)
    if not documents:
        print("(no documents)")
        return 

    for index, document in enumerate(documents, start=1):
        metadata=document.metadata

        print(f"\n--- Result {index}: {document_label(document)}")
        print(f"Title:        {metadata.get('title','untitled')}")
        print(f"Department:   {metadata.get('department','n/a')}")
        print(f"Type:         {metadata.get('document_type','n/a')}")
        print(f"Year:         {metadata.get('year','n/a')}")
        print(f"Category:     {metadata.get('category','n/a')}")
        print(f"Source:       {metadata.get('source','n/a')}")

        if metadata.get("page") is not None:
            print(f"Page:     {metadata.get('page')}")
        if metadata.get("row") is not None:
            print(f"Row:      {metadata.get('row')}")
        if scores is not None:
            print(f"{scores_label}:{scores[index-1]}")
        print("Content:")
        print(document.page_content.strip())
    