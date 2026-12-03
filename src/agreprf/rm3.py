"""RM3 with arbitrary feedback documents and per-query interpolation weight (Phase 2b+).

Follows Anserini's RM3 as ported in pyserini.search.lucene.rerank.rm3_reranker (fb_docs = 10, fb_terms = 10,
original_query_weight λ = 0.5), with two differences needed for this project:
  * feedback documents and their weights are passed in (BM25 / dense / RRF / agreement feedback), and
  * λ is an argument of every query (M4: per-query strength).
Document vectors are built by analysing the stored raw text with Anserini's default English analyzer (Porter,
stopwords), which is what Java RM3 does for indexes without stored term vectors (msmarco-v1-passage, BEIR flat).
Term filter as Anserini: 2 ≤ len ≤ 20, alphanumeric, df/N ≤ 0.1. Validated against the 2CR bm25-rm3-default runs
(scripts/phase2b_rm3.py --validate).
"""
import json
from collections import Counter

from pyserini.analysis import Analyzer, get_lucene_analyzer
from pyserini.index.lucene import LuceneIndexReader
from pyserini.pyclass import autoclass
from pyserini.search.lucene import LuceneSearcher, querybuilder

JTerm = autoclass("org.apache.lucene.index.Term")
JTermQuery = autoclass("org.apache.lucene.search.TermQuery")


def prune(vec: dict, k: int) -> dict:
    if len(vec) <= k:
        return vec
    return dict(sorted(vec.items(), key=lambda x: (-x[1], x[0]))[:k])


def l1(vec: dict) -> dict:
    t = sum(abs(v) for v in vec.values())
    return {k: v / t for k, v in vec.items()} if t else vec


class RM3:
    def __init__(self, prebuilt: str, fb_terms: int = 10, k1: float = 0.9, b: float = 0.4):
        self.searcher = LuceneSearcher.from_prebuilt_index(prebuilt)
        self.searcher.set_bm25(k1, b)
        self.reader = LuceneIndexReader.from_prebuilt_index(prebuilt)
        self.n_docs = self.reader.stats()["documents"]
        self.analyzer = Analyzer(get_lucene_analyzer(stemmer="porter", stopwords=True))
        self.fb_terms = fb_terms
        self._dv, self._df = {}, {}

    # ---- document / query vectors ----
    def _text(self, docid: str) -> str:
        d = self.searcher.doc(docid)
        raw = d.raw() if d is not None else None
        if raw is None:
            return d.contents() if d is not None else ""
        try:
            j = json.loads(raw)
        except json.JSONDecodeError:
            return raw
        if "contents" in j:
            return j["contents"]
        return " ".join(str(j.get(f, "")) for f in ("title", "text")).strip()

    def df(self, term: str) -> int:
        if term not in self._df:
            try:
                self._df[term] = self.reader.get_term_counts(term, analyzer=None)[0]
            except Exception:
                self._df[term] = 0
        return self._df[term]

    def doc_vector(self, docid: str) -> dict:
        if docid not in self._dv:
            tf = Counter(self.analyzer.analyze(self._text(docid)))
            self._dv[docid] = {t: f for t, f in tf.items()
                               if t.isalnum() and 2 <= len(t) <= 20 and 0 < self.df(t) / self.n_docs <= 0.1}
        return self._dv[docid]

    def query_vector(self, q: str) -> dict:
        return l1(dict(Counter(self.analyzer.analyze(q))))

    # ---- RM3 ----
    def feedback_model(self, docids, weights) -> dict:
        """Relevance model from feedback docs: Σ_d w_d · tf(t,d)/|d| over each doc's top-fb_terms terms; top fb_terms; L1."""
        rm = Counter()
        for d, w in zip(docids, weights):
            v = prune(self.doc_vector(d), self.fb_terms)
            n = sum(v.values())
            if n > 0.001:
                for t, f in v.items():
                    rm[t] += f / n * w
        return l1(prune(dict(rm), self.fb_terms))

    def expanded(self, q: str, model: dict, lam: float) -> dict:
        qv = self.query_vector(q)
        out = {t: lam * qv.get(t, 0.0) + (1 - lam) * model.get(t, 0.0) for t in set(qv) | set(model)}
        return {t: w for t, w in out.items() if w > 0}

    def search_weighted(self, vec: dict, k: int = 1000):
        should = querybuilder.JBooleanClauseOccur["should"].value
        bq = querybuilder.get_boolean_query_builder()
        for t, w in vec.items():
            bq.add(querybuilder.get_boost_query(JTermQuery(JTerm("contents", t)), w), should)
        return [(h.docid, h.score) for h in self.searcher.search(bq.build(), k=k)]

    def first_pass(self, q: str, k: int = 1000):
        return [(h.docid, h.score) for h in self.searcher.search(q, k=k)]
