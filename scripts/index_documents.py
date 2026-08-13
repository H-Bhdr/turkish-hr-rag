"""
ChromaDB Indexleme Script
=========================
Dokümanları parse edip ChromaDB'ye indexler.

Kullanım:
  python scripts/index_documents.py
"""

import sys
from pathlib import Path

# Proje kökünü path'e ekle
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import chromadb
from src.config import get_config
from src.chunker import DocumentChunker
from src.embedder import Embedder


def main():
    config = get_config()
    config.validate()

    print("🔄 Doküman indexleme başlıyor...\n")

    # 1. Dokümanları parse et
    print("📄 Dokümanlar parse ediliyor...")
    chunker = DocumentChunker(config.paths.documents)
    chunks = chunker.parse_all()
    print(f"   → {len(chunks)} chunk oluşturuldu\n")

    # 2. Embedding oluştur
    print("🧠 Embedding'ler oluşturuluyor...")
    embedder = Embedder(config)
    texts = [f"{c.context}\n\n{c.content}" for c in chunks]
    embeddings = embedder.embed_texts(texts)
    print(f"   → {len(embeddings)} embedding oluşturuldu\n")

    # 3. ChromaDB'ye yükle
    print("💾 ChromaDB'ye yükleniyor...")
    config.paths.chroma_db.parent.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(config.paths.chroma_db))

    # Mevcut collection'ı sil ve yeniden oluştur
    try:
        client.delete_collection(config.chroma_collection_name)
        print("   → Eski collection silindi")
    except Exception:
        pass

    collection = client.create_collection(
        name=config.chroma_collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    # Embedding boyut kontrolü
    if embeddings:
        embed_dim = len(embeddings[0])
        print(f"   → Embedding boyutu: {embed_dim} ({config.llm_provider})")
        provider_info = f"provider={config.llm_provider}, model={config.active_provider.embedding_model}, dim={embed_dim}"
    else:
        provider_info = "N/A"

    # Chunk'ları ekle
    ids = []
    documents = []
    metadatas = []

    for chunk in chunks:
        ids.append(chunk.chunk_id)
        documents.append(f"{chunk.context}\n\n{chunk.content}")
        metadatas.append({
            "document_id": chunk.document_id,
            "document_title": chunk.document_title,
            "section_id": chunk.section_id,
            "section_title": chunk.section_title,
            "keywords": ", ".join(chunk.keywords),
            "related_sections": ", ".join(chunk.related_sections),
            "category": chunk.category,
            "is_important": chunk.is_important,
        })

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )

    print(f"   → {collection.count()} chunk ChromaDB'ye yüklendi\n")

    # İstatistikler
    doc_counts = {}
    for c in chunks:
        doc_counts[c.document_id] = doc_counts.get(c.document_id, 0) + 1

    print("📊 İstatistikler:")
    print(f"   Toplam doküman: {len(doc_counts)}")
    print(f"   Toplam chunk: {len(chunks)}")
    print(f"   Toplam embedding: {len(embeddings)}")
    for doc_id, count in doc_counts.items():
        print(f"   - {doc_id}: {count} chunk")

    print("\n✅ Indexleme tamamlandı!")


if __name__ == '__main__':
    main()
