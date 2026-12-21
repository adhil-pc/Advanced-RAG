### 1. Problem with Foundational RAG

Foundational RAG usually splits a document into fixed-size pieces and searches those pieces. The cut depends on length, not on where a topic starts or ends.

That becomes a problem when a rule is separated from its heading, or when one chunk mixes two unrelated subjects. The retriever can return a fragment that does not contain the fact the user asked for.

Example: a leave policy is split every 800 characters. The heading "Annual Leave" lands at the end of one chunk, and the sentence "18 days of paid annual leave" starts the next chunk. A search can return the heading without the number.

### 2. Understanding the Advanced RAG Technique

Chunking is the step that turns whole documents into the passages that will be embedded and searched. Advanced chunking chooses those boundaries more carefully than a single fixed width.

Workflow:

1. Load the document.
2. Choose a boundary rule.
3. Produce chunks.
4. Keep enough context on each chunk for a later search to make sense.

This folder shows three variations.

**Recursive character chunking** (`recursive_chunking.py`) tries large separators first: a blank line, then a newline, then a sentence, then a space. A piece that is still longer than `CHUNK_SIZE` is split again. The overlap setting is `CHUNK_OVERLAP` characters, but a previous piece is copied forward only when that piece is no longer than the overlap. A paragraph longer than the overlap starts the next chunk with no shared text. The script prints the shared-character count at each boundary. The script prints the chunks from `hr_leave_policy.txt` and the overlap between them. It does not call OpenAI.

**Semantic chunking** (`semantic_chunking.py`) splits `operations_brief.txt` into sentences, embeds each sentence, and compares neighbors with cosine similarity. A new chunk starts when the similarity is at or below the 30th percentile for that document. The brief jumps from leave, to API limits, to hotels, to refunds, without markdown headings, so the breaks come from meaning. The script also prints a character split of the same file so the two boundary styles can be compared.

**Structure-aware chunking** (`structure_aware_chunking.py`) treats markdown headings as section boundaries. A short section becomes one chunk. A long section is split again, and every piece is labeled with the heading path, such as `Employee Leave Policy > Annual Leave`. The script runs on the leave policy and the security policy. It does not detect heading styles inside PDF or DOCX files. Those files need a conversion that keeps headings before this splitter is useful.

### 3. Practical Considerations

- Advantages: better chunks mean the vector search starts from passages that contain a complete thought. Overlap and heading labels reduce cut-off facts.
- Disadvantages: semantic chunking calls the embedding API before any question is asked. Structure-aware chunking only helps when the source has real structure.
- Trade-off: small chunks match a narrow fact and can lose context. Large chunks keep context and can hide the fact among other subjects.
- Use recursive splitting as the default. It is simple, cheap, and good enough for many policies and articles.
- Use semantic splitting for long notes that change topic without headings.
- Use structure-aware splitting for handbooks, policies, and specs that already have sections.
- Avoid semantic splitting for a handful of short FAQ rows. The embedding cost is not worth it, and a row is already a natural chunk.
- In industry, support centers structure-split help articles, legal teams keep clause headings attached to text, and research tools semantically split long reports before indexing.
