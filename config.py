from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT/"data" 
DOCUMENT_DIR = DATA_DIR/"documents"
METADATA_DIR = DATA_DIR/"metadata"
METADATA_FILE = METADATA_DIR/"documents.json"


#Optional folder used only if we call save_faiss_store / load_faiss_store
FAISS_INDEX_DIR = PROJECT_ROOT/"faiss_index"

#models
CHAT_MODEL = "mistral"
#Reasoning effort is none let us set temperature for repeatable run
CHAT_REASONING_EFFORT="none"
EMBEDDING_MODEL="nomic-embed-text"

#Reranking
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CHUNK_SIZE=800
CHUNK_OVERLAP=120

TOP_K = 4

#How many chuks enters the Reranker
CANDIDATE_K = 6

# RRF_K is the smooting constraint in Reciprocal Rank Fustion
# The formula used to merge ranked list from different retrieves (such as FAISS and BM25)
# Into one combined list without having to normalize their raw score.
RRF_K =  60

PARENT_CHUNK_SIZE = 1600
PARENT_CHUNK_OVERLAP = 150
CHILD_CHUNK_SIZE = 350
CHILD_CHUNK_OVERLAP = 40

# We embed one sentence at a time to search matches exact lines cleanly
# when sentence #10 wins you send sentence #8-#12 (the window around it), 
# instead of just sentence #10
SENTENCE_WINDOW = 1

#Long context top k pulls a large number of chunks to fill a big context window
#Token budget allow for the retrieved chunks inside the prompt so you don't hit the models comtext limit
LONG_CONTEXT_TOP_K = 8
TOKEN_BUDGET = 2200

#Cutoff that drops retrieved chunks whose similarity or reranker scores 
#fall below a chosen percentile of the candidate pool.
SIMILARITY_BREAKPOINT_PERCENTILE = 30