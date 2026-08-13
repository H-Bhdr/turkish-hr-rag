"""
Bilgi Grafiği İnşa Scripti (GraphRAG için)
==========================================
Her chunk'tan LLM ile (kaynak_varlık, ilişki, hedef_varlık) üçlülerini çıkarır
ve hafif bir bilgi grafiği kurar. GraphRAG stratejisi (src/strategies/graph_rag.py)
bu grafı sorgu zamanında kullanır.

Çıktı: data/graph/graph.json
  {
    "entities": { "<norm_ad>": {"name": "Görünen Ad", "chunks": [chunk_id, ...]} },
    "edges":    [ {"source": "<norm>", "target": "<norm>", "relation": "...", "chunk_id": "..."} ],
    "chunks":   { "<chunk_id>": {"content","document_title","section_title","keywords"} }
  }

Kullanım:
  python scripts/build_graph.py            # tüm chunk'lar
  python scripts/build_graph.py --limit 10 # test için ilk 10 chunk
"""

import sys
import json
import argparse
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import get_config
from src.chunker import DocumentChunker
from src.llm_client import LLMClient
from src.strategies.base import parse_json

EXTRACT_PROMPT = (
    "Aşağıdaki İK yönetmelik metninden önemli VARLIKLARI (rol, departman, kavram, "
    "kural, belge, nesne, süre) ve aralarındaki İLİŞKİLERİ çıkar.\n"
    "Sadece JSON array döndür, en fazla 8 ilişki:\n"
    '[{{"source": "varlık1", "relation": "ilişki", "target": "varlık2"}}]\n\n'
    "Bölüm: {section}\nMetin:\n{text}"
)


def normalize(name: str) -> str:
    return " ".join((name or "").lower().strip().split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="İşlenecek chunk sayısı (0=hepsi)")
    args = ap.parse_args()

    config = get_config()
    config.validate()
    llm = LLMClient(config)

    print("📄 Dokümanlar parse ediliyor...")
    chunks = DocumentChunker(config.paths.documents).parse_all()
    if args.limit:
        chunks = chunks[: args.limit]
    print(f"   → {len(chunks)} chunk işlenecek\n")

    entities: dict = {}
    edges: list = []
    chunk_store: dict = {}

    def add_entity(name: str, chunk_id: str):
        norm = normalize(name)
        if not norm:
            return None
        if norm not in entities:
            entities[norm] = {"name": name.strip(), "chunks": []}
        if chunk_id not in entities[norm]["chunks"]:
            entities[norm]["chunks"].append(chunk_id)
        return norm

    print("🧠 Üçlü (triple) çıkarımı başlıyor...")
    for i, c in enumerate(chunks):
        chunk_store[c.chunk_id] = {
            "content": c.content,
            "document_title": c.document_title,
            "section_title": c.section_title,
            "keywords": ", ".join(c.keywords),
        }
        text = f"{c.context}\n\n{c.content}"[:1500]
        try:
            triples = parse_json(llm.generate(
                EXTRACT_PROMPT.format(section=c.section_title, text=text)
            ))
        except Exception as e:
            print(f"   ! {c.chunk_id} çıkarım hatası: {e}")
            triples = None

        n_added = 0
        if isinstance(triples, list):
            for t in triples:
                s = add_entity(t.get("source", ""), c.chunk_id)
                d = add_entity(t.get("target", ""), c.chunk_id)
                rel = (t.get("relation") or "").strip()
                if s and d and s != d:
                    edges.append({"source": s, "target": d, "relation": rel, "chunk_id": c.chunk_id})
                    n_added += 1
        print(f"   [{i+1}/{len(chunks)}] {c.chunk_id}: {n_added} ilişki")

    graph = {"entities": entities, "edges": edges, "chunks": chunk_store}

    out_dir = project_root / "data" / "graph"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "graph.json"
    out_path.write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n📊 Graf istatistikleri:")
    print(f"   Varlık (node) : {len(entities)}")
    print(f"   İlişki (edge) : {len(edges)}")
    print(f"   Chunk         : {len(chunk_store)}")
    print(f"   Token         : {llm.total_tokens}")
    print(f"\n✅ Graf kaydedildi: {out_path}")


if __name__ == "__main__":
    main()
