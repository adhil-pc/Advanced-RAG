### 1. Problem with Foundational RAG

A normal RAG prompt includes only a few short chunks. Some questions need several facts from different documents. Putting the entire knowledge base into the prompt is not the remedy. The context window is finite, extra tokens cost money, and models tend to use the start and the end of a long prompt more reliably than the middle. That middle-of-the-prompt weakness is the lost-in-the-middle problem.

Example: one question asks for Q4 2024 revenue, the 2024 annual-leave allowance, and the domestic hotel cap. Those facts live in different documents. The rest of the knowledge base is irrelevant and should not be loaded into the model.

### 2. Understanding the Advanced RAG Technique

Long-context RAG still retrieves. It then prepares a larger, ordered set of passages that fits a token budget. It does not send every document to the model.

**Selecting a larger context** (`long_context_retrieval.py`):

1. Retrieve `LONG_CONTEXT_TOP_K` passages instead of the usual 4.
2. Count tokens in the full chunked knowledge base and in the retrieved set.
3. Walk the retrieved list from most relevant to least relevant.
4. Keep a passage when adding it would stay inside `TOKEN_BUDGET`. Record the others as dropped.
5. Answer from the kept passages only.

The printed corpus token count is there to show the difference between "more context" and "all of the context."

**Ordering that context** (`context_ordering.py`):

1. Retrieve the same kind of multi-fact question.
2. Print the FAISS relevance order. Lower distance is closer.
3. Reorder the passages. The most relevant stays at the start. The second most relevant moves to the end. Weaker passages sit in the middle.
4. Print the prompt position and the original relevance rank.
5. Answer from that reordered context.

The reordering does not add facts. It changes where the strongest facts sit so they are less likely to be lost in the middle.

### 3. Practical Considerations

- Advantages: a question that needs several documents can be answered without dumping the corpus into the prompt. Ordering is free once the passages are chosen.
- Disadvantages: a budget can drop a needed fact if it was ranked too low. Ordering does not repair a missing passage.
- Trade-off: a larger budget keeps more evidence and increases cost and the chance that a weak passage distracts the model.
- Use a larger retrieved set when the question has several parts. Use end-and-start ordering when that set is long enough for the middle to matter.
- Avoid calling a full-corpus prompt "long-context RAG." Also avoid a large context for a question that one short passage answers.
- In industry, research assistants and financial-question tools select a packet of passages, trim it to a token budget, and place the key exhibits at the start and the end of the prompt.
