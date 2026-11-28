"""Hybrid multimodal retriever for Assignment 2 Part A.

Shared contract between ingestion (Dolsy) and generation (Om):
    retriever = load_retriever(...)            # or HybridRetriever(...)
    chunks = retriever.retrieve(query, filters=None, k=5)   # -> list[Chunk]
"""
import json
import re
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

BGE_QUERY_PREFIX = 'Represent this sentence for searching relevant passages: '


class Chunk(BaseModel):
    chunk_id: str
    text: str                                   # chunk content (text, table markdown or image caption)
    modality: Literal['text', 'table', 'image']
    doc_id: str
    doc_title: str
    page: int                                   # page or slide number, for citations
    score: float                                # fused RRF score (higher = better)
    metadata: dict = Field(default_factory=dict)  # ontology fields: doc_type, company, year, topic, region, section, source


_TOKEN_RE = re.compile(r'[a-z0-9]+(?:\.[0-9]+)?')
_STOP = set('a an and are as at be by for from has have how in is it its of on or that the this to was were what when which who why with did does do'.split())


def tokenize(s: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(s.lower()) if t not in _STOP]


def _as_list(v):
    return list(v) if isinstance(v, (list, tuple, set)) else [v]


class HybridRetriever:
    """Dense (Chroma) + BM25, fused with reciprocal rank fusion.

    - Company named in the query -> hard metadata filter (falls back to no filter if too strict).
    - Year / FY named in the query -> soft boost (reports often discuss earlier years).
    - Modality slots: a table or image hit close to the top-k is swapped in for the
      weakest text hit, so text never crowds out tables and charts.
    - Results are cached and ties broken by chunk_id, so repeated queries return identical results.
    """

    def __init__(self, collection, chunks: list[dict], embed_fn, query_prefix: str = '',
                 rrf_k: int = 60, n_candidates: int = 30):
        self.col = collection
        self.embed = embed_fn
        self.qp = query_prefix
        self.rrf_k = rrf_k
        self.n = n_candidates
        self.chunks = {c['chunk_id']: c for c in chunks}
        self.ids = [c['chunk_id'] for c in chunks]
        self.bm25 = BM25Okapi([tokenize(c['embed_text']) for c in chunks])
        self.companies = sorted({str(c['company']) for c in chunks
                                 if c.get('company') not in (None, '', 'unknown')}, key=len, reverse=True)
        self.cache: dict = {}

    # ---- query understanding -------------------------------------------------
    def infer_filters(self, query: str):
        q = query.lower()
        company = next((c for c in self.companies
                        if re.search(r'\b' + re.escape(c.lower()) + r'\b', q)), None)
        years = {int(y) for y in re.findall(r'\b(20[0-3]\d)\b', query)}
        years |= {2000 + int(y) for y in re.findall(r'\bFY\s?(\d{2})\b', query, flags=re.I)}
        return company, years

    # ---- candidate generators ------------------------------------------------
    @staticmethod
    def _where(filters, modalities):
        conds = [{k: {'$in': _as_list(v)}} for k, v in (filters or {}).items()]
        if modalities:
            conds.append({'modality': {'$in': list(modalities)}})
        if not conds:
            return None
        return conds[0] if len(conds) == 1 else {'$and': conds}

    def _allowed(self, cid, filters, modalities):
        c = self.chunks[cid]
        for k, v in (filters or {}).items():
            if c.get(k) not in _as_list(v):
                return False
        return not modalities or c['modality'] in modalities

    def _dense(self, query, filters, modalities):
        qe = self.embed(self.qp + query)
        res = self.col.query(query_embeddings=[qe], n_results=self.n,
                             where=self._where(filters, modalities), include=['distances'])
        return res['ids'][0]

    def _sparse(self, query, filters, modalities):
        scores = self.bm25.get_scores(tokenize(query))
        out = []
        for i in np.argsort(-scores, kind='stable'):
            if scores[i] <= 0 or len(out) >= self.n:
                break
            if self._allowed(self.ids[i], filters, modalities):
                out.append(self.ids[i])
        return out

    # ---- main entry point ----------------------------------------------------
    def retrieve(self, query: str, filters: dict | None = None, k: int = 5, *,
                 use_dense: bool = True, use_bm25: bool = True, use_metadata: bool = True,
                 modalities: list[str] | None = None, modality_slots: bool = True) -> list[Chunk]:
        key = json.dumps([query.strip().lower(), filters, k, use_dense, use_bm25, use_metadata,
                          sorted(modalities or []), modality_slots], sort_keys=True, default=str)
        if key in self.cache:
            return self.cache[key]

        filters = dict(filters or {})
        years = set()
        if use_metadata:
            company, years = self.infer_filters(query)
            if company and 'company' not in filters:
                filters['company'] = company

        def candidates(f):
            lists = []
            if use_dense:
                lists.append(self._dense(query, f, modalities))
            if use_bm25:
                lists.append(self._sparse(query, f, modalities))
            return lists

        lists = candidates(filters)
        if filters and len(set().union(*map(set, lists))) < k:   # filter too strict -> retry without it
            lists = candidates({})

        scores: dict[str, float] = {}
        for ranked_ids in lists:
            for rank, cid in enumerate(ranked_ids):
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        for cid in scores:                                         # soft year boost
            if years and self.chunks[cid].get('year') in years:
                scores[cid] += 0.5 / (self.rrf_k + 1)

        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        top = [cid for cid, _ in ranked[:k]]
        if modality_slots and not modalities and len(ranked) > k:
            top = self._ensure_modalities(ranked, top, k, scores)
        out = [self._to_chunk(cid, scores[cid]) for cid in top]
        self.cache[key] = out
        return out

    def _ensure_modalities(self, ranked, top, k, scores, ratio=0.8):
        kth = scores[top[-1]]
        present = {self.chunks[c]['modality'] for c in top}
        for m in ('table', 'image'):
            if m in present:
                continue
            cand = next((c for c, s in ranked[k:] if self.chunks[c]['modality'] == m and s >= ratio * kth), None)
            if cand is None:
                continue
            for i in range(len(top) - 1, -1, -1):
                if self.chunks[top[i]]['modality'] == 'text':
                    top[i] = cand
                    present.add(m)
                    break
        return sorted(top, key=lambda c: (-scores[c], c))

    def _to_chunk(self, cid, score):
        c = self.chunks[cid]
        meta = {f: c.get(f) for f in ('doc_type', 'company', 'year', 'topic', 'region', 'section', 'source', 'n_tokens')}
        return Chunk(chunk_id=cid, text=c['text'], modality=c['modality'], doc_id=c['doc_id'],
                     doc_title=c['doc_title'], page=int(c['page']), score=round(float(score), 6), metadata=meta)


def load_retriever(config_path: str) -> HybridRetriever:
    """Load the finished index. config_path = retrieval_config.json written by notebook 02."""
    import chromadb
    import pandas as pd
    from sentence_transformers import SentenceTransformer

    import os
    cfg = json.load(open(config_path))
    root = os.path.dirname(os.path.abspath(config_path))      # paths in the config are relative to its folder
    resolve = lambda p: p if os.path.isabs(p) and os.path.exists(p) else os.path.join(root, p)
    model = SentenceTransformer(cfg['embed_model'])
    embed = lambda q: model.encode(q, normalize_embeddings=True).tolist()
    col = chromadb.PersistentClient(path=resolve(cfg['index_dir'])).get_collection(cfg['collection'])
    chunks = pd.read_parquet(resolve(cfg['chunks_path'])).to_dict('records')
    prefix = BGE_QUERY_PREFIX if 'bge' in cfg['embed_model'].lower() else ''
    return HybridRetriever(col, chunks, embed, prefix)
