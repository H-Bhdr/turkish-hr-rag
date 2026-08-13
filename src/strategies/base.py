"""
RAG Strateji Temeli
===================
Makalede karşılaştırılan 5 RAG yaklaşımı için ortak arayüz.

Her strateji `answer(question) -> dict` uygular. Pahalı bileşenler
(ChromaDB bağlantısı, BM25 index, embedder) `SharedComponents` içinde
tek sefer kurulur ve tüm stratejiler arasında paylaşılır.
"""

import json
import logging
from abc import ABC, abstractmethod

from src.config import Config
from src.retriever import HybridRetriever
from src.generator import ResponseGenerator
from src.llm_client import LLMClient

logger = logging.getLogger(__name__)


class SharedComponents:
    """Stratejiler arası paylaşılan, bir kez kurulan bileşenler."""

    def __init__(self, config: Config):
        self.config = config
        self.retriever = HybridRetriever(config)      # ChromaDB + BM25 + embedder
        self.generator = ResponseGenerator(config)     # cevap üretimi (kendi LLM client'ı)
        self.llm = LLMClient(config)                    # genel amaçlı: sınıflandırma/değerlendirme/yansıma

    @classmethod
    def from_components(cls, config: Config, retriever, generator):
        """Mevcut retriever/generator'ı yeniden kullanarak kur (çift ChromaDB açmadan)."""
        self = cls.__new__(cls)
        self.config = config
        self.retriever = retriever
        self.generator = generator
        self.llm = LLMClient(config)
        return self

    @property
    def embedder(self):
        return self.retriever.embedder

    @property
    def collection(self):
        return self.retriever.collection


def parse_json(text: str):
    """LLM çıktısından JSON ayıkla (```json çitlerini temizleyerek)."""
    if not text:
        return None
    text = text.strip()
    if text.startswith("```"):
        parts = text.split("```")
        if len(parts) >= 2:
            text = parts[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Metin içine gömülü ilk { veya [ ile son } veya ] arasını dene
        for open_c, close_c in (("[", "]"), ("{", "}")):
            i, j = text.find(open_c), text.rfind(close_c)
            if 0 <= i < j:
                try:
                    return json.loads(text[i:j + 1])
                except json.JSONDecodeError:
                    pass
    return None


class RAGStrategy(ABC):
    """Tüm RAG stratejilerinin temel sınıfı."""

    name = "base"
    label = "Base"

    def __init__(self, shared: SharedComponents):
        self.shared = shared
        self.config = shared.config
        # Token sayımı için izlenecek LLM client'lar
        self._clients = [shared.generator.llm, shared.llm]

    @abstractmethod
    def answer(self, question: str) -> dict:
        """Soruyu yanıtla ve standart sonuç sözlüğü döndür."""
        raise NotImplementedError

    # ─────────────── Ortak yardımcılar ───────────────

    def _semantic(self, query: str, k: int = None) -> list[dict]:
        """Saf dense (semantic) arama. Generator ile uyumlu düz formata çevrilir."""
        k = k or self.config.retrieval.top_k
        return [self._flatten(h) for h in self.shared.retriever._semantic_search(query, k)]

    def _hybrid(self, query: str) -> list[dict]:
        """Hibrit arama (semantic + BM25 + RRF + related). Zaten düz format."""
        return self.shared.retriever.search(query)

    @staticmethod
    def _flatten(h: dict) -> dict:
        """Nested 'metadata' içeren hit'i generator'ın beklediği düz formata çevir."""
        md = h.get("metadata", {}) or {}
        return {
            "chunk_id": h.get("chunk_id"),
            "content": h.get("content", ""),
            "score": h.get("score", 0),
            "document_title": h.get("document_title", md.get("document_title", "")),
            "section_title": h.get("section_title", md.get("section_title", "")),
            "keywords": h.get("keywords", md.get("keywords", "")),
            "metadata": md,
        }

    def _number(self, hits: list[dict], limit: int = 300) -> str:
        """LLM değerlendirme prompt'ları için pasajları numaralandır."""
        return "".join(
            f"\n[{i}] {h.get('section_title') or h.get('metadata', {}).get('section_title', '')}\n"
            f"{h.get('content', '')[:limit]}\n"
            for i, h in enumerate(hits)
        )

    def _generate(self, question: str, chunks: list[dict]) -> dict:
        """Bağlam + soru → cevap (grounding + kaynak + güven)."""
        return self.shared.generator.generate(question, chunks)

    def _llm(self, prompt: str) -> str:
        """Genel amaçlı LLM çağrısı (sınıflandırma/değerlendirme/yansıma)."""
        return self.shared.llm.generate(prompt)

    def _reset_tokens(self):
        for c in self._clients:
            c.reset_token_count()

    def _collect_tokens(self) -> dict:
        ti = sum(c.total_input_tokens for c in self._clients)
        to = sum(c.total_output_tokens for c in self._clients)
        tt = sum(c.total_thinking_tokens for c in self._clients)
        tc = sum(c.call_count for c in self._clients)
        return {
            "input_tokens": ti,
            "output_tokens": to,
            "thinking_tokens": tt,
            "total_tokens": ti + to + tt,
            "call_count": tc,
        }

    def _result(self, answer: str, sources: list[str], confidence: str,
                meta: dict = None) -> dict:
        """Standart sonuç sözlüğü."""
        return {
            "answer": answer,
            "sources": sources or [],
            "confidence": confidence,
            "strategy": self.name,
            "token_usage": self._collect_tokens(),
            "meta": meta or {},
        }

    def _empty_result(self, meta: dict = None) -> dict:
        """Doküman dışı / bilgi yok durumu (abstain)."""
        return self._result(
            "Bu soruyla ilgili yönetmeliklerde bilgi bulunamadı. Lütfen İK departmanına danışın.",
            [], "yok", meta,
        )

    @staticmethod
    def _dedup(hits: list[dict]) -> list[dict]:
        """chunk_id bazlı tekilleştirme (sırayı korur)."""
        seen, out = set(), []
        for h in hits:
            cid = h.get("chunk_id")
            if cid not in seen:
                seen.add(cid)
                out.append(h)
        return out
