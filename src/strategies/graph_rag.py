"""
GraphRAG — Edge et al. [9]
==========================
Korpustan çıkarılan bilgi grafiği (entity-ilişki) üzerinden retrieval. Sorgudaki
varlıklar grafa eşlenir, 1-hop komşular eklenir ve bu varlıklara bağlı chunk'lar
bağlam olarak getirilir (yerel/local arama).

Graf çevrimdışı kurulur: `python scripts/build_graph.py` → data/graph/graph.json
Graf yoksa strateji semantic retrieval'a düşer (meta'da belirtilir).

NOT: Orijinal GraphRAG ayrıca topluluk (community) özetleriyle global arama yapar;
burada sadeleştirilmiş yerel (entity-temelli) arama uygulanmıştır.
"""

import json
import logging
from collections import Counter

from src.config import PROJECT_ROOT
from src.strategies.base import RAGStrategy, parse_json

logger = logging.getLogger(__name__)

GRAPH_PATH = PROJECT_ROOT / "data" / "graph" / "graph.json"

QUERY_ENTITIES_PROMPT = (
    "Aşağıdaki sorudaki anahtar varlıkları (rol, departman, kavram, kural, nesne, süre) çıkar.\n"
    'Sadece JSON array döndür: ["varlık1", "varlık2"]\n\n'
    "Soru: {question}"
)


def _normalize(name: str) -> str:
    # Türkçe büyük 'İ' → lower → 'i̇' (birleşik nokta U+0307). Eşleşme için kaldır.
    return " ".join((name or "").lower().replace("̇", "").strip().split())


class GraphRAG(RAGStrategy):
    name = "graph_rag"
    label = "GraphRAG"

    def __init__(self, shared):
        super().__init__(shared)
        self.graph = None
        if GRAPH_PATH.exists():
            try:
                self.graph = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))
                logger.info(f"[GRAPH] graf yüklendi: {len(self.graph['entities'])} varlık, "
                            f"{len(self.graph['edges'])} ilişki")
            except Exception as e:
                logger.warning(f"[GRAPH] graf yüklenemedi: {e}")
        else:
            logger.warning(f"[GRAPH] graf bulunamadı: {GRAPH_PATH} — semantic fallback kullanılacak")

    def answer(self, question: str) -> dict:
        self._reset_tokens()
        top_k = self.config.retrieval.rerank_top_k

        # Graf yoksa → semantic fallback
        if not self.graph:
            return self._semantic_fallback(question, top_k, reason="graph_missing")

        # 1. Sorgu varlıklarını çıkar
        q_entities = parse_json(self._llm(QUERY_ENTITIES_PROMPT.format(question=question)))
        if not isinstance(q_entities, list):
            q_entities = []
        q_norms = [_normalize(e) for e in q_entities if len(_normalize(e)) >= 3]

        # 2. Grafta eşleştir — güçlü (tam/öbek) önce, zayıf (token) fallback
        strong, weak = set(), set()
        for ge in self.graph["entities"]:
            gec = _normalize(ge)
            gtok = set(gec.split())
            is_strong = False
            for qn in q_norms:
                if qn == gec or (" " in qn and qn in gec) or (" " in gec and gec in qn):
                    strong.add(ge)
                    is_strong = True
                    break
            if not is_strong:
                for qn in q_norms:
                    if len(qn) >= 4 and qn in gtok:  # tek-kelime token örtüşmesi
                        weak.add(ge)
                        break
        matched = strong if strong else weak
        # Çok genel düğümleri ele (çok fazla chunk'a bağlı = ayırt edici değil)
        specific = {m for m in matched if len(self.graph["entities"][m]["chunks"]) <= 12}
        matched = specific or matched
        logger.info(f"[GRAPH] sorgu varlıkları={q_norms} → {len(matched)} eşleşme "
                    f"(strong={len(strong)}, weak={len(weak)})")

        if not matched:
            return self._semantic_fallback(question, top_k, reason="no_entity_match")

        # 3. 1-hop komşular
        neighbors = set()
        for e in self.graph["edges"]:
            if e["source"] in matched:
                neighbors.add(e["target"])
            if e["target"] in matched:
                neighbors.add(e["source"])
        neighbors -= matched

        # 4. Chunk'ları topla ve skorla (eşleşen varlık=2, komşu=1)
        score = Counter()
        for ent in matched:
            for cid in self.graph["entities"].get(ent, {}).get("chunks", []):
                score[cid] += 2
        for ent in neighbors:
            for cid in self.graph["entities"].get(ent, {}).get("chunks", []):
                score[cid] += 1

        if not score:
            return self._semantic_fallback(question, top_k, reason="no_chunks")

        top_cids = [cid for cid, _ in score.most_common(top_k)]
        context = []
        for cid in top_cids:
            cs = self.graph["chunks"].get(cid)
            if not cs:
                continue
            context.append({
                "chunk_id": cid,
                "content": cs["content"],
                "document_title": cs["document_title"],
                "section_title": cs["section_title"],
                "score": score[cid],
            })

        if not context:
            return self._semantic_fallback(question, top_k, reason="no_context")

        response = self._generate(question, context)
        return self._result(
            response["answer"], response["sources"], response["confidence"],
            meta={"entities_matched": len(matched), "neighbors": len(neighbors),
                  "context_chunks": len(context), "route": "graph"},
        )

    def _semantic_fallback(self, question: str, top_k: int, reason: str) -> dict:
        hits = self._semantic(question, k=top_k)
        if not hits:
            return self._empty_result({"route": "fallback", "reason": reason})
        response = self._generate(question, hits)
        return self._result(
            response["answer"], response["sources"], response["confidence"],
            meta={"route": "fallback", "reason": reason, "context_chunks": len(hits)},
        )
