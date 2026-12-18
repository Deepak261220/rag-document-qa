# RAG Document Q and A

A small retrieval augmented generation (RAG) demo that answers questions
from a set of documents and cites its sources. It runs locally in pure
Python with no external APIs and no pip installs, and it shows the same
pipeline shape used in a production Azure design.

Author: Dharma Cheemakurthi

## What it does

- Loads 5 short sample documents about Azure Data Factory, Databricks
  and Delta Lake, ADLS Gen2 medallion architecture, data quality, and
  Power BI from `data/sample_docs/`.
- Chunks each document, builds a TF-IDF index over the chunks, and
  answers questions by retrieving the most relevant chunks and quoting
  the best matching sentences with source citations.

## Architecture

```text
Documents -> Chunking -> TF-IDF index -> Vector search (cosine)
                                              |
Question ----------------------------------> top-k chunks
                                              |
                                    Extractive answer + citations
```

### Chunking

Documents are split into sentence aware chunks of about 90 words, with
a 1 sentence overlap between consecutive chunks. Chunking matters
because retrieval works on passages, not whole documents: a small chunk
is more likely to be about one idea, so its vector matches a question
about that idea more precisely. Overlap protects ideas that cross a
chunk boundary. Each chunk keeps its document name, title, and a chunk
id such as `adls_medallion.txt#chunk-2`, which becomes the citation.

### Embeddings concept, and the local TF-IDF implementation

In a production RAG system, each chunk is turned into an embedding: a
dense numeric vector from a model such as Azure OpenAI
text-embedding-3, where chunks with similar meaning land near each
other even when they use different words.

This local version implements the same idea with TF-IDF, built from
scratch in `src/rag_qa.py`:

- Tokenize text, remove stopwords, and apply light stemming so
  "services" matches "service" and "triggers" matches "trigger".
- Term frequency uses sublinear scaling, `1 + log(count)`, so repeating
  a word many times does not dominate the vector.
- Inverse document frequency, `log((1 + N) / (1 + df)) + 1`, down
  weights words that appear in many chunks and up weights rare,
  specific words.
- Each chunk becomes a sparse, L2-normalized TF-IDF vector.

TF-IDF is lexical, not semantic: it matches shared words, while
embeddings also match paraphrases. The interface is the same, so the
TF-IDF index can be swapped for an embedding model without changing
the rest of the pipeline.

### Vector search

A question is vectorized the same way as the chunks, then ranked
against every chunk vector by cosine similarity. The top-k chunks
(default k = 3) are the retrieved context. In production this step runs
in a vector index such as Databricks Vector Search or Azure AI Search,
often as hybrid search that combines keyword and vector ranking.

### LLM answer layer, and the local extractive version

In production, the retrieved chunks and the question go to a large
language model, for example Azure OpenAI GPT-4o-mini, with an
instruction to answer only from the chunks and cite the chunk id after
each statement. Grounding the model in retrieved text, plus citations,
is what keeps answers checkable instead of invented.

Locally, the answer layer is extractive: it selects up to 4 sentences
from the retrieved chunks using greedy coverage of the question terms,
weighted by IDF so rare terms count most, and prints each sentence with
its chunk citation. Extractive answers cannot hallucinate wording, but
they also cannot synthesize across sentences the way a language model
can.

### Production version

`notebooks/rag_pipeline_databricks.py` sketches the same pipeline on
Azure Databricks: documents land in ADLS Gen2, a PySpark job chunks
them into a Delta table, an embedding model vectorizes the chunks into
Databricks Vector Search or Azure AI Search, and a chat model answers
with citations. Secrets come from a secret scope or managed identity,
never from code.

## How to run

Requires Python 3. No packages to install.

```bash
cd rag-document-qa
python3 src/rag_qa.py
```

Ask your own question:

```bash
python3 src/rag_qa.py --question "How do I quarantine bad records in a data quality pipeline?"
python3 src/rag_qa.py --question "What is a trigger?" --top-k 5
```

Point it at your own folder of `.txt` files:

```bash
python3 src/rag_qa.py --docs path/to/docs --question "Your question"
```

## Verified demo results

From an actual local run on 2026-12-18 (Python 3.12.3). Full output is
in `demo_output.md`.

```text
Indexed 5 documents into 19 chunks.
Vocabulary size: 434 terms.
```

| Question | Top retrieved source | Score |
| --- | --- | --- |
| What is the difference between bronze, silver, and gold layers in medallion architecture? | adls_medallion.txt#chunk-2 | 0.378 |
| How does Delta Lake provide time travel and ACID transactions? | databricks_delta_lake.txt#chunk-2 | 0.475 |
| What does a linked service and a trigger do in Azure Data Factory? | azure_data_factory.txt#chunk-1 | 0.397 |
| What data quality checks should run in a pipeline? | data_quality.txt#chunk-3 | 0.333 |
| What is the difference between import mode and DirectQuery in Power BI? | power_bi.txt#chunk-1 | 0.449 |
| How do I quarantine bad records in a data quality pipeline? | data_quality.txt#chunk-3 | 0.381 |

Example answer with citations, from the same run:

```text
Q: How does Delta Lake provide time travel and ACID transactions?
A:
  The transaction log records every commit, which gives ACID transactions, schema enforcement, and time travel. [databricks_delta_lake.txt#chunk-2]
  Time travel lets a reader query an earlier version of a table, which is useful for audits and for rolling back a bad load. [databricks_delta_lake.txt#chunk-2]
```

In all 6 questions, the top retrieved chunk came from the correct
document. Answer sentences are quoted from the source documents, so a
reader can open the cited chunk and verify every statement.

## Project structure

```text
rag-document-qa/
  README.md
  demo_output.md
  data/sample_docs/
    azure_data_factory.txt
    databricks_delta_lake.txt
    adls_medallion.txt
    data_quality.txt
    power_bi.txt
  src/rag_qa.py
  notebooks/rag_pipeline_databricks.py
```

## Limitations

- TF-IDF retrieval is lexical. A question that uses none of the
  document words, for example asking about "raw, cleaned, and curated
  zones" instead of bronze, silver, and gold, retrieves poorly.
  Embeddings fix this in the production design.
- Extractive answers quote sentences; they do not synthesize, compare,
  or reason across chunks. A language model answer layer does that,
  at the cost of needing grounding checks.
- Sentence selection is heuristic, so an occasional quoted sentence is
  only loosely related to the question. Citations make that visible.
- The index is rebuilt in memory on every run and search is a linear
  scan over chunks. That is fine for a demo and wrong for millions of
  chunks, where an approximate nearest neighbor index is needed.
- Sample documents are short, original summaries written for this
  demo. They are not a substitute for official product documentation.
- No evaluation set yet. A next step is a small set of question and
  expected source pairs to measure retrieval accuracy as chunk size,
  top-k, and the embedding model change.

## Next steps

- Swap TF-IDF for Azure OpenAI embeddings and Azure AI Search hybrid
  retrieval, keeping the same chunking and citation format.
- Add a reranker over the top-k chunks before the answer layer.
- Log questions, retrieved chunk ids, and answers to a Delta table for
  evaluation, as sketched in the Databricks notebook design.
