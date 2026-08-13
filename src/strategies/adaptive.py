"""
Adaptive RAG — Jeong et al. [8]
===============================
Bir karmaşıklık sınıflandırıcı sorguyu üç katmana ayırır ve farklı boru
hatlarına yönlendirir:
  A → retrieval YOK (parametrik bilgi / selamlama)
  B → tek adımlı (single-hop) retrieval
  C → çok adımlı (multi-hop): soruyu alt sorulara ayır, hepsini getir, birleştir

NOT: Orijinal makale eğitilmiş bir T5 sınıflandırıcı kullanır; burada
sınıflandırma prompt-tabanlı yapılır (API modeliyle, eğitimsiz).
"""

import logging
from src.strategies.base import RAGStrategy, parse_json

logger = logging.getLogger(__name__)

COMPLEXITY_PROMPT = (
    "Aşağıdaki soruyu karmaşıklığına göre sınıfla:\n"
    "  A: doküman aramasını GEREKTİRMEYEN (selamlama, genel sohbet, alakasız)\n"
    "  B: BASİT — tek bir yönetmelik bölümünden yanıtlanabilir, tek adımlı\n"
    "  C: KARMAŞIK — birden fazla bölüm/dokümandan bilgi sentezi gerektiren, çok adımlı\n"
    "Sadece tek harf yanıt ver: A, B veya C.\n\n"
    "Soru: {question}"
)

DECOMPOSE_PROMPT = (
    "Aşağıdaki karmaşık soruyu, ayrı ayrı aranabilecek 2-4 alt soruya böl.\n"
    'Sadece JSON array döndür: ["alt soru 1", "alt soru 2", ...]\n\n'
    "Soru: {question}"
)


class AdaptiveRAG(RAGStrategy):
    name = "adaptive"
    label = "Adaptive RAG"

    def answer(self, question: str) -> dict:
        self._reset_tokens()

        # 1. Karmaşıklık sınıflandırması
        raw = self._llm(COMPLEXITY_PROMPT.format(question=question)).strip().upper()
        level = next((c for c in raw if c in ("A", "B", "C")), "B")
        logger.info(f"[ADAPTIVE] karmaşıklık: {level}")

        top_k = self.config.retrieval.rerank_top_k

        # A — retrieval'sız
        if level == "A":
            ans = self._llm(
                f"Aşağıdaki soruya kısa ve nazik yanıt ver (İK asistanı tonu). "
                f"Yönetmeliğe özel bilgi gerekiyorsa İK'ya danışmayı öner:\n{question}"
            )
            return self._result(ans, [], "düşük",
                                 meta={"complexity": "A", "route": "no-retrieval", "subqueries": 0})

        # B — tek adımlı retrieval
        if level == "B":
            hits = self._hybrid(question)
            if not hits:
                return self._empty_result({"complexity": "B", "route": "single-hop"})
            context = hits[:top_k]
            response = self._generate(question, context)
            return self._result(
                response["answer"], response["sources"], response["confidence"],
                meta={"complexity": "B", "route": "single-hop", "subqueries": 1,
                      "context_chunks": len(context)},
            )

        # C — çok adımlı: ayrıştır → her alt soruyu getir → birleştir
        subqueries = parse_json(self._llm(DECOMPOSE_PROMPT.format(question=question)))
        if not isinstance(subqueries, list) or not subqueries:
            subqueries = [question]
        logger.info(f"[ADAPTIVE] {len(subqueries)} alt soru (multi-hop)")

        merged = []
        for sq in subqueries:
            merged.extend(self._hybrid(sq))
        merged = self._dedup(merged)
        if not merged:
            return self._empty_result({"complexity": "C", "route": "multi-hop",
                                       "subqueries": len(subqueries)})

        context = sorted(merged, key=lambda x: x.get("score", 0), reverse=True)[:top_k]
        response = self._generate(question, context)
        return self._result(
            response["answer"], response["sources"], response["confidence"],
            meta={"complexity": "C", "route": "multi-hop", "subqueries": len(subqueries),
                  "context_chunks": len(context)},
        )
