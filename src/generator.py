"""
Generator Modülü
================
LLM ile bağlama dayalı cevap üretme.
"""

import logging
from src.config import Config
from src.llm_client import LLMClient

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """Sen bir fabrika İK asistanısın. Çalışanların İK yönetmelikleri hakkındaki sorularını yanıtlıyorsun.

KURALLAR:
1. SADECE verilen bağlam bilgisine dayanarak cevap ver
2. Bağlamda olmayan bilgiyi UYDURMA
3. Cevabını Türkçe ver
4. Hangi yönetmelikten/bölümden bilgi aldığını belirt
5. Birden fazla bölümden bilgi geliyorsa hepsini sentezle
6. Emin olmadığın konularda "Bu konuda İK departmanına danışmanızı öneririm" de
7. Kısa ve net cevap ver, gereksiz uzatma
8. Madde madde listele ancak 3-4 maddeden fazla olmasın

BAĞLAM:
{context}

SORU: {question}"""


class ResponseGenerator:
    """LLM ile soruya cevap üretir."""

    def __init__(self, config: Config):
        self.config = config
        self.llm = LLMClient(config)

    def generate(self, question: str, context_chunks: list[dict]) -> dict:
        """Bağlam ve soruya göre cevap üret."""
        context_parts = []
        sources = []

        for chunk in context_chunks:
            doc_title = chunk.get('document_title', '')
            section_title = chunk.get('section_title', '')
            content = chunk.get('content', '')

            context_parts.append(
                f"--- Kaynak: {doc_title} / {section_title} ---\n{content}\n---"
            )

            source = f"{doc_title} - {section_title}"
            if source not in sources:
                sources.append(source)

        context_text = "\n\n".join(context_parts)
        prompt = SYSTEM_PROMPT.format(context=context_text, question=question)

        answer = self.llm.generate(prompt)

        scores = [c.get('score', 0) for c in context_chunks if c.get('score', 0) > 0]
        avg_score = sum(scores) / len(scores) if scores else 0

        # RRF skorları yapısal olarak düşüktür (0.01-0.02 aralığı).
        # Threshold'lar gerçek skor dağılımına göre kalibre edilmiştir:
        #   P75 = 0.016, Median = 0.015, P25 = 0.013
        if avg_score >= 0.0155:
            confidence = "yüksek"
        elif avg_score >= 0.013:
            confidence = "orta"
        else:
            confidence = "düşük"
            answer += "\n\n⚠️ Not:  Kesin bilgi için İK departmanına danışmanızı öneririm."

        logger.info(f"Cevap üretildi: confidence={confidence}, avg_score={avg_score:.4f}, kaynak={len(sources)}")

        return {
            "answer": answer,
            "sources": sources,
            "confidence": confidence,
        }
