import warnings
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
        if not path.is_file or path.name.startswith("."):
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
    print(f'Loaded {len(document)} documents parts from {DOCUMENT_DIR.name}/.')
    return document

