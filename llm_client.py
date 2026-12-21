import os

from dotenv import load_dotenv
from langchain_ollama import ChatOllama,OllamaEmbeddings

from config import CHAT_MODEL, CHAT_REASONING_EFFORT, EMBEDDING_MODEL, PROJECT_ROOT

load_dotenv(PROJECT_ROOT/".env")

def require_ollama_base_url() -> str:
    base_url = os.getenv("OLLAMA_BASE_URL","").strip()

    if not base_url:
        raise RuntimeError(
            "OLLAMA BASE URL is not found. Check your .env file"
        )
    return base_url

def get_chat_model() -> ChatOllama:
    return ChatOllama(model=CHAT_MODEL,
                      temperature=0,
                      base_url=require_ollama_base_url(),
                      num_predict=1000, #max_token
                      reasoning=CHAT_REASONING_EFFORT)

def get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=require_ollama_base_url(),

    )

#Safely extracts plain text from any message object format consistently.
def message_text(message) -> str:
    """
    Read plain text from a LangChain Response
    """
    # Extract the message content attribute, or use the object itself if it has
    # no content attribute.
    content = getattr(message, "content", message)
    # getattr(msg, "content", "")  # returns msg.content if it exists, else ""

    if isinstance(content, str):
        return content.strip()

    pieces = []
    if isinstance(content, list):
        for block in content:
            if isinstance(block, str):
                pieces.append(block)

            elif isinstance(block, dict):
                text = block.get("text") or block.get("content") or ""
                pieces.append(str(text))
            else:
                text=getattr(block, "text", "")
                if text:
                    pieces.append(str(text))
    return "\n".join(pieces).strip()

def chat(prompt: str) -> str:
    """ Send one prompt to the chat model and retrun reply as txt"""

    response=get_chat_model().invoke(prompt)
    text=message_text(response)
    if not text:
        raise RuntimeError(
            "The model returned an empty response. Check the base URL and " 
            "run the script again"
        )
    return text