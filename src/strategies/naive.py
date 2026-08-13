"""
Naive RAG (Baseline) — Lewis et al. [1]
=======================================
En temel RAG: tek sorgu → dense (semantic) retrieval → top-k chunk → üret.
Sorgu genişletme, hibrit arama, reranking veya düzeltme YOK.
Diğer yaklaşımların kıyaslandığı baseline'dır.
"""

import logging
from src.strategies.base import RAGStrategy

logger = logging.getLogger(__name__)


class NaiveRAG(RAGStrategy):
    name = "naive"
    label = "Naive RAG"

    def answer(self, question: str) -> dict:
        self._reset_tokens()
        top_k = self.config.retrieval.rerank_top_k  # generator'a giden chunk sayısı

        # Saf dense retrieval (tek sorgu, hibrit/RRF/related yok)
        hits = self._semantic(question, k=top_k)
        logger.info(f"[NAIVE] {len(hits)} chunk (dense, top-{top_k})")

        if not hits:
            return self._empty_result({"retrieved": 0})

        response = self._generate(question, hits)
        return self._result(
            response["answer"], response["sources"], response["confidence"],
            meta={"retrieved": len(hits), "retrieval": "dense-only"},
        )
