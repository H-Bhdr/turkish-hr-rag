"""
HR Document Parser & Chunker
=============================
Bu script, yapılandırılmış Markdown dokümanlarını RAG sistemi için
optimize edilmiş chunk'lara dönüştürür.

Kullanım:
  python parse_documents.py                    # Tüm dokümanları parse et
  python parse_documents.py servis_talimati    # Tek doküman parse et

Güncelleme:
  1. documents/ klasöründeki .md dosyasını düzenle
  2. python parse_documents.py <dosya_adı> komutunu çalıştır
  3. Sistem otomatik olarak eski chunk'ları siler ve yenilerini oluşturur
"""

import re
import json
import yaml
import hashlib
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional
import sys


@dataclass
class Chunk:
    """Bir RAG chunk'ını temsil eder."""
    chunk_id: str
    document_id: str
    document_title: str
    section_id: str
    section_title: str
    content: str
    context: str  # Bu chunk'ın hangi bağlamda olduğunu açıklayan cümle
    keywords: list[str] = field(default_factory=list)
    related_sections: list[str] = field(default_factory=list)
    category: str = ""
    applies_to: str = ""
    responsible_department: str = ""
    parent_section: Optional[str] = None
    is_important: bool = False  # Bölünmemesi gereken kritik bölüm
    char_count: int = 0
    hash: str = ""  # İçerik hash'i - değişiklik tespiti için


def parse_frontmatter(content: str) -> tuple[dict, str]:
    """YAML frontmatter'ı parse eder."""
    if content.startswith('---'):
        parts = content.split('---', 2)
        if len(parts) >= 3:
            try:
                metadata = yaml.safe_load(parts[1])
                body = parts[2].strip()
                return metadata or {}, body
            except yaml.YAMLError:
                pass
    return {}, content


def extract_html_comments(text: str) -> dict:
    """HTML yorumlarından metadata çıkarır (keywords, related, important)."""
    metadata = {
        'keywords': [],
        'related': [],
        'important': False,
        'important_note': ''
    }

    # Keywords
    kw_match = re.search(r'<!--\s*keywords:\s*(.+?)\s*-->', text)
    if kw_match:
        metadata['keywords'] = [k.strip() for k in kw_match.group(1).split(',')]

    # Related sections
    rel_match = re.search(r'<!--\s*related:\s*(.+?)\s*-->', text)
    if rel_match:
        metadata['related'] = [r.strip() for r in rel_match.group(1).split(',')]

    # Important flag
    imp_match = re.search(r'<!--\s*important:\s*(.+?)\s*-->', text)
    if imp_match:
        metadata['important'] = True
        metadata['important_note'] = imp_match.group(1).strip()

    return metadata


def clean_content(text: str) -> str:
    """HTML yorumlarını ve gereksiz boşlukları temizler."""
    # HTML yorumlarını kaldır
    text = re.sub(r'<!--.*?-->', '', text, flags=re.DOTALL)
    # Birden fazla boş satırı teke indir
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def parse_sections(body: str) -> list[dict]:
    """Markdown dokümanını bölümlere ayırır (## başlıklar)."""
    sections = []
    current_section = None

    lines = body.split('\n')
    buffer = []

    for line in lines:
        # Ana bölüm başlığı (## ile başlayan)
        h2_match = re.match(r'^##\s+(.+)$', line)
        # Alt bölüm başlığı (### ile başlayan)
        h3_match = re.match(r'^###\s+(.+)$', line)

        if h2_match:
            # Önceki bölümü kaydet
            if current_section:
                current_section['raw_content'] = '\n'.join(buffer)
                sections.append(current_section)

            title = h2_match.group(1).strip()
            # Bölüm numarasını çıkar
            num_match = re.match(r'^([\d.]+)\s+(.+)$', title)
            if num_match:
                section_id = num_match.group(1).rstrip('.')
                section_title = num_match.group(2)
            else:
                section_id = title.lower().replace(' ', '_')[:30]
                section_title = title

            current_section = {
                'section_id': section_id,
                'section_title': section_title,
                'full_title': title,
                'subsections': [],
                'raw_content': ''
            }
            buffer = []

        elif h3_match and current_section:
            # Alt bölüm başlığını buffer'a ekle (içeriğin parçası olarak)
            buffer.append(line)

        else:
            buffer.append(line)

    # Son bölümü kaydet
    if current_section:
        current_section['raw_content'] = '\n'.join(buffer)
        sections.append(current_section)

    return sections


def generate_context(doc_metadata: dict, section: dict) -> str:
    """Her chunk için bağlam cümlesi oluşturur.
    
    Bu, Anthropic'in "Contextual Retrieval" yaklaşımıdır.
    Her chunk'ın başına eklenerek retrieval doğruluğunu artırır.
    """
    doc_title = doc_metadata.get('title', 'Bilinmeyen Doküman')
    category = doc_metadata.get('category', '')
    applies_to = doc_metadata.get('applies_to', '')
    section_title = section.get('section_title', '')

    context_parts = [
        f"Bu bilgi '{doc_title}' dokümanının '{section_title}' bölümünden alınmıştır."
    ]

    if category:
        context_parts.append(f"Kategori: {category}.")

    if applies_to:
        context_parts.append(f"Kapsam: {applies_to}.")

    return ' '.join(context_parts)


def create_chunks(doc_metadata: dict, sections: list[dict]) -> list[Chunk]:
    """Bölümlerden chunk'lar oluşturur."""
    chunks = []
    doc_id = doc_metadata.get('document_id', 'unknown')
    doc_title = doc_metadata.get('title', 'Bilinmeyen')
    global_keywords = doc_metadata.get('keywords_global', [])

    for section in sections:
        raw = section['raw_content']
        section_meta = extract_html_comments(raw)
        content = clean_content(raw)

        if not content.strip():
            continue

        # Bağlam cümlesi oluştur
        context = generate_context(doc_metadata, section)

        # Content hash oluştur (değişiklik tespiti için)
        content_hash = hashlib.md5(content.encode()).hexdigest()[:12]

        # Chunk ID oluştur
        chunk_id = f"{doc_id}__{section['section_id']}"

        # Tüm keyword'leri birleştir
        all_keywords = list(set(
            global_keywords +
            section_meta.get('keywords', []) +
            [section['section_title'].lower()]
        ))

        chunk = Chunk(
            chunk_id=chunk_id,
            document_id=doc_id,
            document_title=doc_title,
            section_id=section['section_id'],
            section_title=section['section_title'],
            content=content,
            context=context,
            keywords=all_keywords,
            related_sections=section_meta.get('related', []),
            category=doc_metadata.get('category', ''),
            applies_to=doc_metadata.get('applies_to', ''),
            responsible_department=doc_metadata.get('responsible_department', ''),
            is_important=section_meta.get('important', False),
            char_count=len(content),
            hash=content_hash
        )

        chunks.append(chunk)

    return chunks


def parse_document(filepath: Path) -> list[Chunk]:
    """Tek bir Markdown dokümanını parse eder ve chunk listesi döndürür."""
    content = filepath.read_text(encoding='utf-8')

    # Frontmatter ve body'yi ayır
    metadata, body = parse_frontmatter(content)

    # Bölümlere ayır
    sections = parse_sections(body)

    # Chunk'ları oluştur
    chunks = create_chunks(metadata, sections)

    return chunks


def save_chunks(chunks: list[Chunk], output_dir: Path):
    """Chunk'ları JSON olarak kaydeder."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Doküman bazlı gruplama
    doc_chunks = {}
    for chunk in chunks:
        doc_id = chunk.document_id
        if doc_id not in doc_chunks:
            doc_chunks[doc_id] = []
        doc_chunks[doc_id].append(asdict(chunk))

    # Her doküman için ayrı JSON
    for doc_id, chunk_list in doc_chunks.items():
        output_file = output_dir / f"{doc_id}_chunks.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(chunk_list, f, ensure_ascii=False, indent=2)
        print(f"  ✓ {output_file.name}: {len(chunk_list)} chunk kaydedildi")

    # Tüm chunk'ları tek dosyada da kaydet (embedding için)
    all_chunks_file = output_dir / "all_chunks.json"
    all_data = [asdict(c) for c in chunks]
    with open(all_chunks_file, 'w', encoding='utf-8') as f:
        json.dump(all_data, f, ensure_ascii=False, indent=2)
    print(f"  ✓ all_chunks.json: toplam {len(all_data)} chunk")

    # Embedding için hazır format (context + content birleşik)
    embedding_file = output_dir / "for_embedding.json"
    embedding_data = []
    for chunk in chunks:
        embedding_data.append({
            "id": chunk.chunk_id,
            "text_for_embedding": f"{chunk.context}\n\n{chunk.content}",
            "metadata": {
                "document_id": chunk.document_id,
                "document_title": chunk.document_title,
                "section_id": chunk.section_id,
                "section_title": chunk.section_title,
                "keywords": chunk.keywords,
                "related_sections": chunk.related_sections,
                "category": chunk.category,
            }
        })
    with open(embedding_file, 'w', encoding='utf-8') as f:
        json.dump(embedding_data, f, ensure_ascii=False, indent=2)
    print(f"  ✓ for_embedding.json: embedding'e hazır format")


def print_stats(chunks: list[Chunk]):
    """Chunk istatistiklerini yazdırır."""
    print("\n📊 Chunk İstatistikleri:")
    print(f"  Toplam chunk sayısı: {len(chunks)}")

    # Doküman bazlı
    docs = {}
    for c in chunks:
        docs.setdefault(c.document_id, []).append(c)

    for doc_id, doc_chunks in docs.items():
        avg_len = sum(c.char_count for c in doc_chunks) // len(doc_chunks)
        important = sum(1 for c in doc_chunks if c.is_important)
        print(f"\n  📄 {doc_id}:")
        print(f"     Chunk sayısı: {len(doc_chunks)}")
        print(f"     Ortalama uzunluk: {avg_len} karakter")
        print(f"     Kritik bölümler: {important}")

        # En uzun ve en kısa chunk
        longest = max(doc_chunks, key=lambda c: c.char_count)
        shortest = min(doc_chunks, key=lambda c: c.char_count)
        print(f"     En uzun: {longest.section_title} ({longest.char_count} kar)")
        print(f"     En kısa: {shortest.section_title} ({shortest.char_count} kar)")


def main():
    project_root = Path(__file__).parent.parent
    docs_dir = project_root / 'documents'
    chunks_dir = project_root / 'data' / 'chunks'

    # Belirli bir doküman mı yoksa hepsi mi?
    if len(sys.argv) > 1:
        target = sys.argv[1]
        files = list(docs_dir.glob(f"{target}*.md"))
        if not files:
            print(f"❌ '{target}' ile eşleşen doküman bulunamadı.")
            return
    else:
        files = sorted(docs_dir.glob("*.md"))

    if not files:
        print("❌ documents/ klasöründe .md dosyası bulunamadı.")
        return

    print("🔄 Doküman parsing başlıyor...\n")

    all_chunks = []
    for filepath in files:
        print(f"📄 {filepath.name} parse ediliyor...")
        chunks = parse_document(filepath)
        all_chunks.extend(chunks)
        print(f"   → {len(chunks)} chunk oluşturuldu")

    # Kaydet
    print(f"\n💾 Chunk'lar kaydediliyor...")
    save_chunks(all_chunks, chunks_dir)

    # İstatistikler
    print_stats(all_chunks)

    print("\n✅ Tamamlandı!")
    print(f"\n📌 Güncelleme yapmak için:")
    print(f"   1. documents/ içindeki .md dosyasını düzenle")
    print(f"   2. python parse_documents.py <dosya_adı> komutunu çalıştır")


if __name__ == '__main__':
    main()
