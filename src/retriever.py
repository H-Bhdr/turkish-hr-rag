"""
Retriever Modülü (Hybrid Search)
================================
Semantic search + BM25 keyword search ile hibrit arama.
"""

import logging
import chromadb
from rank_bm25 import BM25Okapi
from src.config import Config
from src.embedder import Embedder

logger = logging.getLogger(__name__)

# Türkçe stop words - BM25 kalitesini artırır
TURKISH_STOP_WORDS = {
    # Bağlaçlar
    "ve", "veya", "ile", "ama", "ancak", "fakat", "hem", "ya", "ki", "ne",
    "ise", "dahi", "bile", "hatta", "ya da", "ne ... ne",
    # Zamirler
    "ben", "sen", "biz", "siz", "bu", "şu", "o", "bunlar", "şunlar", "onlar",
    "kendi", "hep", "herkes", "hiç", "hiçbiri", "biri", "birisi",
    # Belirteçler / Sıfatlar
    "bir", "her", "bazı", "tüm", "bütün", "çok", "az", "daha", "en",
    "diğer", "aynı", "böyle", "şöyle", "öyle",
    # Edatlar / Eklentiler
    "için", "gibi", "kadar", "sonra", "önce", "karşı", "göre",
    "rağmen", "dair", "dolayı", "üzere", "arasında", "tarafından",
    "hakkında", "doğru", "boyunca", "itibaren", "vasitasiyla",
    # Soru ekleri
    "mi", "mı", "mu", "mü", "nasıl", "neden", "niçin", "nere",
    # Yardımcı fiiller / ek fiiller
    "da", "de", "dir", "dır", "tir", "tır",
    "olan", "olarak", "olur", "olup", "oldu", "olmuş",
    "eder", "edilir", "etmek", "edilmek",
    "yapılır", "yapmak", "yapılmak", "olunur",
    "var", "yok", "değil",
    # Zaman / Yer belirteçleri
    "zaman", "şimdi", "burada", "orada", "şurada",
    "bugün", "dün", "yarın", "henüz", "hala", "artık",
    # Sık geçen genel kelimeler
    "durumda", "durum", "şekilde", "nedeniyle", "konuda",
    "ilgili", "belirtilen", "söz", "konusu", "gereği",
    "ait", "sahip", "mümkün", "gerekli", "ilk", "son",
}


class HybridRetriever:
    """Semantic + BM25 hibrit arama."""

    def __init__(self, config: Config):
        self.config = config
        self.embedder = Embedder(config)

        # ChromaDB bağlantısı
        client = chromadb.PersistentClient(path=str(config.paths.chroma_db))
        try:
            self.collection = client.get_collection(config.chroma_collection_name)
        except Exception:
            raise RuntimeError(
                f"ChromaDB collection '{config.chroma_collection_name}' bulunamadı. "
                f"Önce indexleme yapın: python scripts/index_documents.py"
            )
        self._dim_checked = False

        # BM25 index'i oluştur
        self._build_bm25_index()

    @staticmethod
    def _tokenize_turkish(text: str) -> list[str]:
        """Türkçe metin tokenization (stop words filtreli)."""
        tokens = text.lower().split()
        return [t for t in tokens if t not in TURKISH_STOP_WORDS and len(t) > 1]

    def _build_bm25_index(self):
        """Tüm chunk'ları BM25 için indexle."""
        all_data = self.collection.get(include=["documents", "metadatas"])
        self.bm25_ids = all_data['ids']
        self.bm25_docs = all_data['documents']
        self.bm25_metadatas = all_data['metadatas']

        tokenized = [self._tokenize_turkish(doc) for doc in self.bm25_docs]
        self.bm25 = BM25Okapi(tokenized)
        logger.info(f"BM25 index oluşturuldu: {len(self.bm25_docs)} doküman")

    def _semantic_search(self, query: str, top_k: int) -> list[dict]:
        """ChromaDB'de semantic arama."""
        query_embedding = self.embedder.embed_query(query)

        # Embedding boyut kontrolü (sadece ilk sorguda)
        if not self._dim_checked:
            try:
                sample = self.collection.peek(limit=1)
                if sample and sample.get('embeddings') is not None and len(sample['embeddings']) > 0:
                    db_dim = len(sample['embeddings'][0])
                    query_dim = len(query_embedding)
                    if db_dim != query_dim:
                        raise ValueError(
                            f"Embedding boyut uyuşmazlığı! DB: {db_dim}, Sorgu: {query_dim}. "
                            f"ChromaDB'yi yeniden indexleyin: rm -rf data/chroma_db && python scripts/index_documents.py"
                        )
            except ValueError:
                raise
            except Exception as e:
                logger.debug(f"Boyut kontrolü atlandı: {e}")
            self._dim_checked = True

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        hits = []
        for i in range(len(results['ids'][0])):
            hits.append({
                'chunk_id': results['ids'][0][i],
                'content': results['documents'][0][i],
                'metadata': results['metadatas'][0][i],
                'score': 1 - results['distances'][0][i],  # cosine distance → similarity
            })
        return hits

    def _bm25_search(self, query: str, top_k: int) -> list[dict]:
        """BM25 keyword arama."""
        tokenized_query = self._tokenize_turkish(query)
        scores = self.bm25.get_scores(tokenized_query)

        # Score'a göre sırala
        scored_indices = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]

        hits = []
        for idx, score in scored_indices:
            if score > 0:
                hits.append({
                    'chunk_id': self.bm25_ids[idx],
                    'content': self.bm25_docs[idx],
                    'metadata': self.bm25_metadatas[idx],
                    'score': score,
                })
        return hits

    def _reciprocal_rank_fusion(self, semantic_hits: list[dict], bm25_hits: list[dict], k: int = 60) -> list[dict]:
        """RRF ile sonuçları birleştir."""
        rrf_scores = {}
        chunk_data = {}

        # Semantic sonuçlar
        for rank, hit in enumerate(semantic_hits):
            cid = hit['chunk_id']
            rrf_scores[cid] = rrf_scores.get(cid, 0) + self.config.retrieval.semantic_weight / (k + rank + 1)
            chunk_data[cid] = hit

        # BM25 sonuçlar
        for rank, hit in enumerate(bm25_hits):
            cid = hit['chunk_id']
            rrf_scores[cid] = rrf_scores.get(cid, 0) + self.config.retrieval.bm25_weight / (k + rank + 1)
            if cid not in chunk_data:
                chunk_data[cid] = hit

        # Sırala
        sorted_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)

        results = []
        for cid in sorted_ids:
            hit = chunk_data[cid]
            hit['score'] = rrf_scores[cid]
            results.append(hit)

        return results

    def _get_related_sections(self, hits: list[dict]) -> list[dict]:
        """İlişkili bölümleri de getir."""
        existing_ids = {h['chunk_id'] for h in hits}
        related_hits = []

        for hit in hits:
            related_str = hit['metadata'].get('related_sections', '')
            if not related_str:
                continue

            related_ids = [r.strip() for r in related_str.split(',') if r.strip()]
            doc_id = hit['metadata'].get('document_id', '')

            for rel_id in related_ids:
                full_id = f"{doc_id}__{rel_id}"
                if full_id in existing_ids:
                    continue
                existing_ids.add(full_id)

                try:
                    result = self.collection.get(ids=[full_id], include=["documents", "metadatas"])
                    if result['ids']:
                        related_hits.append({
                            'chunk_id': full_id,
                            'content': result['documents'][0],
                            'metadata': result['metadatas'][0],
                            'score': 0.0,  # Related section, skor yok
                        })
                except Exception as e:
                    logger.debug(f"İlişkili bölüm bulunamadı: {full_id} - {e}")

        return related_hits

    def search(self, query: str) -> list[dict]:
        """Ana arama fonksiyonu."""
        top_k = self.config.retrieval.top_k

        # Hibrit arama
        semantic_hits = self._semantic_search(query, top_k)
        bm25_hits = self._bm25_search(query, top_k)
        fused = self._reciprocal_rank_fusion(semantic_hits, bm25_hits)[:top_k]

        # İlişkili bölümleri ekle
        related = self._get_related_sections(fused)
        fused.extend(related)

        # Sonuçları formatla
        results = []
        for hit in fused:
            results.append({
                'chunk_id': hit['chunk_id'],
                'content': hit['content'],
                'score': hit['score'],
                'document_title': hit['metadata'].get('document_title', ''),
                'section_title': hit['metadata'].get('section_title', ''),
                'keywords': hit['metadata'].get('keywords', ''),
            })

        return results
