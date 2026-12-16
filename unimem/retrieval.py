from pathlib import Path

import bm25s
import Stemmer

from unimem.data import chat_prompt

STEMMER = Stemmer.Stemmer("english")


def tokenize(texts, show_progress=False):
    return bm25s.tokenize(texts, stopwords="en", stemmer=STEMMER, show_progress=show_progress)


def bm25(texts, show_progress=False):
    retriever = bm25s.BM25(method="lucene", k1=1.2, b=0.75)
    retriever.index(tokenize(texts, show_progress), show_progress=show_progress)
    return retriever


class ScopedBM25:
    def __init__(self, groups, key=lambda doc: doc["text"]):
        self.groups = groups
        self.key = key
        self.indexes = {}

    def search(self, group, query, top_k, accept=None):
        docs = self.groups[group]
        if group not in self.indexes:
            self.indexes[group] = bm25([self.key(d) for d in docs])
        ids, scores = self.indexes[group].retrieve(tokenize([query]), k=len(docs), show_progress=False)
        hits = []
        for i, score in zip(ids[0], scores[0]):
            if score <= 0 or len(hits) == top_k:
                break
            if accept is None or accept(docs[int(i)]):
                hits.append(docs[int(i)])
        return hits


class CorpusBM25:
    def __init__(self, docs, index_dir):
        self.docs = docs
        index_dir = Path(index_dir)
        if (index_dir / "params.index.json").exists():
            self.index = bm25s.BM25.load(str(index_dir))
        else:
            self.index = bm25([f"{d['title']} {d['text']}" for d in docs], show_progress=True)
            self.index.save(str(index_dir))

    def search(self, queries, top_k):
        ids, scores = self.index.retrieve(tokenize(queries), k=top_k, show_progress=True)
        return [[self.docs[int(i)] for i, s in zip(row, sc) if s > 0] for row, sc in zip(ids, scores)]


def fit_contexts(contexts, fits):
    if fits(contexts):
        return contexts
    lo, hi = 0, len(contexts) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if fits(contexts[:mid]) else (lo, mid - 1)
    return contexts[:lo]


def budget(tokenizer, task, question, max_length):
    return lambda contexts: len(tokenizer(chat_prompt(tokenizer, task, question, contexts)).input_ids) <= max_length


def trim(tokenizer, task, question, contexts, max_length):
    return fit_contexts(contexts, budget(tokenizer, task, question, max_length))
