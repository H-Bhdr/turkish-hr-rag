"""
Self-RAG — Asai et al. [6]
==========================
Modelin (a) retrieval gerekip gerekmediğine karar vermesi, (b) getirilen
pasajların alaka (ISREL) ve cevabın destek (ISSUP) / yarar (ISUSE) durumunu
"yansıma (reflection)" ile öz-değerlendirmesi fikrine dayanır.

NOT: Orijinal Self-RAG, reflection token'larıyla fine-tune edilmiş bir model
kullanır. Burada API tabanlı bir model olduğundan, bu davranış **prompt-tabanlı
yaklaşık** ile gerçeklenmiştir (paper'a sadık ama eğitimsiz).
"""

import logging
from src.strategies.base import RAGStrategy, parse_json

logger = logging.getLogger(__name__)

RETRIEVE_DECISION_PROMPT = (
    "Bir kullanıcı şirket İK chatbot'una soru sordu. Bu soruyu yanıtlamak için İK "
    "yönetmelik/prosedür dokümanlarından bilgi getirmek (retrieval) gerekli mi?\n"
    "- İzin, servis, kıyafet, araç, maaş, çalışma, eğitim, prosedür, kural vb. HER "
    "konudaki soruda → EVET\n"
    "- SADECE selamlama/teşekkür/sohbet (örn. 'merhaba', 'nasılsın', 'teşekkürler') → HAYIR\n"
    "Emin değilsen EVET de. Sadece tek kelime yanıt ver: EVET veya HAYIR.\n\n"
    "Soru: {question}"
)

ISREL_PROMPT = (
    "Soru ile aşağıdaki pasajların her birinin ALAKALI olup olmadığını değerlendir.\n"
    'Sadece JSON döndür: [{{"index": 0, "relevant": true}}, ...]\n\n'
    "Soru: {question}\n\nPasajlar:{passages}"
)

REFLECT_PROMPT = (
    "Bir cevabı, dayandığı pasajlara göre değerlendir.\n"
    "supported: cevap pasajlarca ne kadar destekleniyor? ('tam' | 'kismi' | 'yok')\n"
    "utility: cevabın soruya faydası (1-5 tam sayı)\n"
    'Sadece JSON döndür: {{"supported": "tam", "utility": 5}}\n\n'
    "Soru: {question}\n\nCevap: {answer}\n\nPasajlar:{passages}"
)


class SelfRAG(RAGStrategy):
    name = "self_rag"
    label = "Self-RAG"

    def answer(self, question: str) -> dict:
        self._reset_tokens()

        # 1. Retrieve-on-demand kararı
        decision = self._llm(RETRIEVE_DECISION_PROMPT.format(question=question)).strip().upper()
        need_retrieval = "HAYIR" not in decision
        logger.info(f"[SELF-RAG] retrieval kararı: {'EVET' if need_retrieval else 'HAYIR'}")

        if not need_retrieval:
            # Parametrik (retrieval'sız) kısa cevap
            ans = self._llm(
                f"Aşağıdaki soruya kısa ve nazik yanıt ver (İK asistanı tonu):\n{question}"
            )
            return self._result(ans, [], "düşük",
                                 meta={"retrieve_decision": "HAYIR", "relevant": 0})

        # 2. Aday pasajları getir
        hits = self._hybrid(question)
        if not hits:
            return self._empty_result({"retrieve_decision": "EVET", "relevant": 0})

        # En fazla 8 aday üzerinden değerlendir (maliyet/limit)
        candidates = hits[:8]

        # 3. ISREL — alaka yansıması (tek çağrı, batch)
        judged = parse_json(self._llm(
            ISREL_PROMPT.format(question=question, passages=self._number(candidates))
        ))
        relevant = candidates
        if isinstance(judged, list) and judged:
            keep = {item.get("index") for item in judged if item.get("relevant")}
            filtered = [candidates[i] for i in range(len(candidates)) if i in keep]
            if filtered:
                relevant = filtered
        logger.info(f"[SELF-RAG] {len(relevant)}/{len(candidates)} pasaj alakalı (ISREL)")

        top = relevant[: self.config.retrieval.rerank_top_k]

        # 4. Üret
        response = self._generate(question, top)
        confidence = response["confidence"]

        # 5. ISSUP + ISUSE — destek/yarar yansıması
        reflection = parse_json(self._llm(REFLECT_PROMPT.format(
            question=question, answer=response["answer"], passages=self._number(top)
        ))) or {}
        supported = reflection.get("supported", "kismi")
        utility = reflection.get("utility", 3)

        # Yansımaya göre güveni ayarla
        if supported == "yok" or (isinstance(utility, int) and utility <= 2):
            confidence = "düşük"
        elif supported == "tam" and confidence != "yüksek":
            confidence = "orta"

        return self._result(
            response["answer"], response["sources"], confidence,
            meta={
                "retrieve_decision": "EVET",
                "relevant": len(relevant),
                "supported": supported,
                "utility": utility,
            },
        )
