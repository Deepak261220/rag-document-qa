"""
rag_qa.py - Local retrieval augmented generation (RAG) demo.

Pure Python, no external APIs and no pip installs.

Pipeline:
1. Load text documents from data/sample_docs/
2. Chunk each document into overlapping, sentence aware chunks
3. Build a TF-IDF index over the chunks (implemented from scratch)
4. For a question, rank chunks by cosine similarity (vector search)
5. Build an extractive answer from the best sentences in the top chunks
   and cite the source document and chunk id for every sentence

In a production design, step 3 uses embedding vectors from a model such
as Azure OpenAI text-embedding-3, step 4 uses a vector index such as
Azure AI Search or Databricks Vector Search, and step 5 sends the
retrieved chunks plus the question to a large language model that writes
a grounded answer with citations. This local version keeps the same
shape, with TF-IDF standing in for embeddings and extractive sentence
selection standing in for the language model, so it runs anywhere.
"""

import argparse
import math
import os
import re
import sys
from collections import Counter, defaultdict

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "in", "into", "is", "it", "its", "of", "on",
    "or", "that", "the", "this", "to", "used", "use", "uses", "what",
    "when", "where", "which", "who", "why", "with", "between", "difference", "should",
}

DEMO_QUESTIONS = [
    "What is the difference between bronze, silver, and gold layers in medallion architecture?",
    "How does Delta Lake provide time travel and ACID transactions?",
    "What does a linked service and a trigger do in Azure Data Factory?",
    "What data quality checks should run in a pipeline?",
    "What is the difference between import mode and DirectQuery in Power BI?",
]


def tokenize(text):
    """Lowercase word tokens, stopwords removed, light stemming."""
    tokens = []
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        if token in STOPWORDS:
            continue
        # Light stemming so "services" matches "service" and
        # "triggers" matches "trigger".
        if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        tokens.append(token)
    return tokens


def split_sentences(text):
    """Simple sentence splitter on period, question mark, exclamation."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def chunk_document(doc_name, text, max_words=90, overlap_sentences=1):
    """
    Chunk a document into sentence aware chunks of about max_words words.
    Consecutive chunks share overlap_sentences sentences so an idea that
    crosses a chunk boundary is still retrievable.
    """
    # Skip the title line (first non-empty line) - it is kept as the title.
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    title = lines[0] if lines else doc_name
    body = " ".join(lines[1:]) if len(lines) > 1 else ""
    sentences = split_sentences(body)

    chunks = []
    current = []
    current_words = 0
    i = 0
    while i < len(sentences):
        sentence = sentences[i]
        words = len(sentence.split())
        if current and current_words + words > max_words:
            chunks.append(list(current))
            # Start next chunk with the overlap tail.
            current = current[-overlap_sentences:] if overlap_sentences else []
            current_words = sum(len(s.split()) for s in current)
            continue  # retry same sentence in the new chunk
        current.append(sentence)
        current_words += words
        i += 1
    if current:
        chunks.append(current)

    return [
        {
            "doc": doc_name,
            "title": title,
            "chunk_id": f"{doc_name}#chunk-{idx + 1}",
            "text": " ".join(sents),
            "sentences": sents,
        }
        for idx, sents in enumerate(chunks)
    ]


class TfidfIndex:
    """TF-IDF vectors plus cosine similarity search, from scratch."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.doc_freq = Counter()
        tokenized = []
        for chunk in chunks:
            tokens = tokenize(chunk["text"])
            tokenized.append(tokens)
            for term in set(tokens):
                self.doc_freq[term] += 1
        n = len(chunks)
        # Smoothed inverse document frequency.
        self.idf = {
            term: math.log((1 + n) / (1 + df)) + 1.0
            for term, df in self.doc_freq.items()
        }
        self.vectors = [self._vectorize(tokens) for tokens in tokenized]

    def _vectorize(self, tokens):
        counts = Counter(tokens)
        vec = {}
        for term, count in counts.items():
            if term in self.idf:
                # Sublinear term frequency dampens repeated words.
                vec[term] = (1.0 + math.log(count)) * self.idf[term]
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {term: v / norm for term, v in vec.items()}

    def search(self, query, top_k=3):
        """Return top_k (score, chunk) pairs by cosine similarity."""
        q_vec = self._vectorize(tokenize(query))
        scored = []
        for chunk, vec in zip(self.chunks, self.vectors):
            # Cosine similarity of two L2-normalized sparse vectors.
            if len(q_vec) < len(vec):
                score = sum(w * vec.get(term, 0.0) for term, w in q_vec.items())
            else:
                score = sum(w * q_vec.get(term, 0.0) for term, w in vec.items())
            scored.append((score, chunk))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [(s, c) for s, c in scored[:top_k] if s > 0]


def extractive_answer(question, retrieved, idf=None, max_sentences=4):
    """
    Pick the sentences from retrieved chunks that best match the question.
    This is the local stand-in for the LLM answer layer: in production the
    retrieved chunks and question go to a language model with an
    instruction to answer only from the chunks and cite sources.
    Returns a list of (sentence, chunk) pairs.
    """
    q_terms = set(tokenize(question))
    candidates = []
    seen = set()
    for rank, (score, chunk) in enumerate(retrieved):
        for sentence in chunk["sentences"]:
            if sentence in seen:
                continue
            seen.add(sentence)
            matched = q_terms & set(tokenize(sentence))
            if matched:
                candidates.append([matched, score - rank * 0.001, sentence, chunk])

    # Greedy coverage: each next sentence is scored only on question
    # terms not covered yet, weighted by IDF squared so rare, specific
    # terms count more than common ones. This avoids picking four
    # near-duplicate sentences and covers every part of the question.
    chosen = []
    uncovered = set(q_terms)
    while candidates and len(chosen) < max_sentences:
        def gain(c):
            return sum((idf or {}).get(term, 1.0) ** 2 for term in c[0] & uncovered)
        def total(c):
            return sum((idf or {}).get(term, 1.0) ** 2 for term in c[0])
        # Coverage first; once every question term is covered, fill
        # remaining slots with the strongest matching sentences.
        candidates.sort(key=lambda c: (gain(c) > 0, gain(c), total(c), c[1]), reverse=True)
        best = candidates.pop(0)
        chosen.append((best[2], best[3]))
        uncovered -= best[0]
    return chosen

def answer_question(index, question, top_k=3):
    retrieved = index.search(question, top_k=top_k)
    sentences = extractive_answer(question, retrieved, idf=index.idf)
    return retrieved, sentences


def print_answer(question, retrieved, sentences):
    print(f"Q: {question}")
    if not sentences:
        print("A: No relevant passage found in the sample documents.")
        print()
        return
    print("A:")
    for sentence, chunk in sentences:
        print(f"  {sentence} [{chunk['chunk_id']}]")
    print("Sources:")
    for score, chunk in retrieved:
        print(f"  - {chunk['chunk_id']} ({chunk['title']}) score={score:.3f}")
    print()


def load_index(docs_dir):
    if not os.path.isdir(docs_dir):
        sys.exit(f"Documents folder not found: {docs_dir}")
    chunks = []
    files = sorted(f for f in os.listdir(docs_dir) if f.endswith(".txt"))
    if not files:
        sys.exit(f"No .txt documents found in: {docs_dir}")
    for name in files:
        with open(os.path.join(docs_dir, name), encoding="utf-8") as fh:
            chunks.extend(chunk_document(name, fh.read()))
    return files, chunks, TfidfIndex(chunks)


def main():
    parser = argparse.ArgumentParser(description="Local RAG document Q and A demo")
    parser.add_argument("--question", "-q", help="Ask one question instead of running the demo")
    parser.add_argument("--top-k", type=int, default=3, help="Chunks to retrieve (default 3)")
    parser.add_argument(
        "--docs",
        default=os.path.join(os.path.dirname(__file__), "..", "data", "sample_docs"),
        help="Folder of .txt documents to index",
    )
    args = parser.parse_args()

    files, chunks, index = load_index(os.path.normpath(args.docs))
    print(f"Indexed {len(files)} documents into {len(chunks)} chunks.")
    print(f"Vocabulary size: {len(index.idf)} terms.")
    print()

    questions = [args.question] if args.question else DEMO_QUESTIONS
    for question in questions:
        retrieved, sentences = answer_question(index, question, top_k=args.top_k)
        print_answer(question, retrieved, sentences)


if __name__ == "__main__":
    main()
