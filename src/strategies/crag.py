"""
Corrective RAG (CRAG) — Yan et al. [7]
======================================
Hafif bir "retrieval evaluator" getirilen pasajları Correct / Ambiguous /
Incorrect olarak sınıflar ve buna göre düzeltici aksiyon alır:
  - Correct   → pasajları kullan (decompose-then-recompose: alakalı chunk'ları süz)
  - Incorrect → düzeltici re-query (sorguyu yeniden yaz) + tekrar getir
  - Ambiguous → ikisini birleştir

NOT: Orijinal CRAG, yetersiz retrieval'da WEB ARAMASI tetikler. Bu kapalı
kurumsal korpus senaryosunda web araması devre dışıdır; düzeltme yalnızca
**iç** mekanizmalarla (re-query + gevşetilmiş retrieval + filtre) yapılır.
"""

import logging
from src.strategies.base import RAGStrategy, parse_json

logger = logging.getLogger(__name__)

EVAL_PROMPT = (
    "Aşağıdaki pasajlar, soruyu DOĞRU ve YETERLİ yanıtlamak için uygun mu?\n"
    "  correct   : pasajlar soruyu net biçimde yanıtlıyor\n"
    "  incorrect : pasajlar alakasız veya yetersiz\n"
    "  ambiguous : kısmen alakalı, emin değilim\n"
    'Sadece JSON döndür: {{"label": "correct", "reason": "kısa gerekçe"}}\n\n'
    "Soru: {question}\n\nPasajlar:{passages}"
)

REQUERY_PROMPT = (
    "Aşağıdaki soru, doküman aramasında iyi sonuç vermedi. Daha iyi eşleşme için "
    "soruyu yeniden yaz; anahtar terimleri netleştir ve eş anlamlıları ekle. "
    "Sadece yeni arama sorgusunu yaz, başka bir şey yazma.\n\n"
    "Soru: {question}"
)


class CorrectiveRAG(RAGStrategy):
    name = "crag"
    label = "CRAG"

    def answer(self, question: str) -> dict:
        self._reset_tokens()

        # 1. İlk retrieval
        hits = self._hybrid(question)
        if not hits:
            # Hiç sonuç yok → doğrudan düzeltici re-query dene
            hits = self._corrective_requery(question)
            if not hits:
                return self._empty_result({"label": "incorrect", "corrected": True})

        top = hits[:8]

        # 2. Retrieval evaluator
        verdict = parse_json(self._llm(
            EVAL_PROMPT.format(question=question, passages=self._number(top))
        )) or {}
        label = (verdict.get("label") or "ambiguous").lower()
        logger.info(f"[CRAG] retrieval değerlendirmesi: {label} — {verdict.get('reason','')[:80]}")

        # 3. Düzeltici aksiyon
        corrected = False
        context = top
        if label == "incorrect":
            new_hits = self._corrective_requery(question)
            corrected = True
            context = new_hits or top
        elif label == "ambiguous":
            new_hits = self._corrective_requery(question)
            corrected = bool(new_hits)
            context = self._dedup(top + (new_hits or []))
        # label == "correct" → mevcut pasajları kullan

        context = context[: self.config.retrieval.rerank_top_k]
        if not context:
            return self._empty_result({"label": label, "corrected": corrected})

        # 4. Üret
        response = self._generate(question, context)
        confidence = response["confidence"]
        if label == "incorrect" and not corrected:
            confidence = "düşük"

        return self._result(
            response["answer"], response["sources"], confidence,
            meta={"label": label, "corrected": corrected, "context_chunks": len(context)},
        )

    def _corrective_requery(self, question: str) -> list[dict]:
        """İç düzeltme: sorguyu yeniden yaz, gevşetilmiş retrieval ile tekrar getir."""
        rewritten = self._llm(REQUERY_PROMPT.format(question=question)).strip()
        if not rewritten or len(rewritten) < 3:
            rewritten = question
        logger.info(f"[CRAG] düzeltici re-query: '{question[:40]}' → '{rewritten[:40]}'")
        # Gevşetilmiş retrieval: daha geniş semantic + hibrit birleşimi
        wide = self._semantic(rewritten, k=self.config.retrieval.top_k)
        wide = self._dedup(wide + self._hybrid(rewritten))
        return wide
