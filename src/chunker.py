"""
Document Chunker Modülü
=======================
Yapılandırılmış Markdown dokümanlarını RAG sistemi için
optimize edilmiş chunk'lara dönüştürür.
"""

import re
import hashlib
import yaml
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class Chunk:
    """Bir RAG chunk'ını temsil eder."""
    chunk_id: str
    document_id: str
    document_title: str
    section_id: str
    section_title: str
    content: str
    context: str
    keywords: list[str] = field(default_factory=list)
    related_sections: list[str] = field(default_factory=list)
    category: str = ""
    is_important: bool = False
    char_count: int = 0
    hash: str = ""


class DocumentChunker:
    """Markdown dokümanlarını chunk'lara dönüştürür."""

    def __init__(self, documents_path: Path):
        self.documents_path = documents_path

    def parse_all(self) -> list[Chunk]:
        """Tüm dokümanları parse edip Chunk listesi döndürür."""
        files = sorted(self.documents_path.glob("*.md"))
        if not files:
            raise FileNotFoundError(f"Doküman bulunamadı: {self.documents_path}")

        all_chunks = []
        for filepath in files:
            chunks = self.parse_single(filepath.stem)
            all_chunks.extend(chunks)
        return all_chunks

    def parse_single(self, filename: str) -> list[Chunk]:
        """Tek doküman parse eder."""
        filepath = self.documents_path / f"{filename}.md"
        if not filepath.exists():
            filepath = self.documents_path / filename
            if not filepath.exists():
                raise FileNotFoundError(f"Doküman bulunamadı: {filepath}")

        content = filepath.read_text(encoding='utf-8')
        metadata, body = self._parse_frontmatter(content)
        sections = self._parse_sections(body)
        return self._create_chunks(metadata, sections)

    def _parse_frontmatter(self, content: str) -> tuple[dict, str]:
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

    def _extract_html_comments(self, text: str) -> dict:
        """HTML yorumlarından metadata çıkarır."""
        metadata = {
            'keywords': [],
            'related': [],
            'important': False,
        }

        kw_match = re.search(r'<!--\s*keywords:\s*(.+?)\s*-->', text)
        if kw_match:
            metadata['keywords'] = [k.strip() for k in kw_match.group(1).split(',')]

        rel_match = re.search(r'<!--\s*related:\s*(.+?)\s*-->', text)
        if rel_match:
            metadata['related'] = [r.strip() for r in rel_match.group(1).split(',')]

        imp_match = re.search(r'<!--\s*important:\s*(.+?)\s*-->', text)
        if imp_match:
            metadata['important'] = True

        return metadata

    def _clean_content(self, text: str) -> str:
        """HTML yorumlarını ve gereksiz boşlukları temizler."""
        text = re.sub(r'<!--.*?-->', '', text, flags=re.DOTALL)
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()

    def _parse_sections(self, body: str) -> list[dict]:
        """Markdown dokümanını bölümlere ayırır."""
        sections = []
        current_section = None
        buffer = []

        for line in body.split('\n'):
            h2_match = re.match(r'^##\s+(.+)$', line)

            if h2_match:
                if current_section:
                    current_section['raw_content'] = '\n'.join(buffer)
                    sections.append(current_section)

                title = h2_match.group(1).strip()
                num_match = re.match(r'^([\d.]+)\s+(.+)$', title)
                if num_match:
                    section_id = num_match.group(1).rstrip('.')
                    section_title = num_match.group(2)
                else:
                    section_id = re.sub(r'[^a-z0-9_ğüşıöç]', '', title.lower().replace(' ', '_'))[:60]
                    section_title = title

                current_section = {
                    'section_id': section_id,
                    'section_title': section_title,
                    'full_title': title,
                    'raw_content': ''
                }
                buffer = []
            else:
                buffer.append(line)

        if current_section:
            current_section['raw_content'] = '\n'.join(buffer)
            sections.append(current_section)

        return sections

    def _generate_context(self, doc_metadata: dict, section: dict) -> str:
        """Her chunk için bağlam cümlesi oluşturur (Contextual Retrieval)."""
        doc_title = doc_metadata.get('title', 'Bilinmeyen Doküman')
        category = doc_metadata.get('category', '')
        section_title = section.get('section_title', '')

        context_parts = [
            f"Bu bilgi '{doc_title}' dokümanının '{section_title}' bölümünden alınmıştır."
        ]
        if category:
            context_parts.append(f"Kategori: {category}.")

        return ' '.join(context_parts)

    def _create_chunks(self, doc_metadata: dict, sections: list[dict]) -> list[Chunk]:
        """Bölümlerden chunk'lar oluşturur."""
        chunks = []
        doc_id = doc_metadata.get('document_id', 'unknown')
        doc_title = doc_metadata.get('title', 'Bilinmeyen')
        global_keywords = doc_metadata.get('keywords_global', [])

        seen_ids = set()
        for section in sections:
            raw = section['raw_content']
            section_meta = self._extract_html_comments(raw)
            content = self._clean_content(raw)

            if not content.strip():
                continue

            context = self._generate_context(doc_metadata, section)
            content_hash = hashlib.md5(content.encode()).hexdigest()[:12]
            chunk_id = f"{doc_id}__{section['section_id']}"

            # Duplicate ID kontrolü
            if chunk_id in seen_ids:
                counter = 2
                while f"{chunk_id}_{counter}" in seen_ids:
                    counter += 1
                chunk_id = f"{chunk_id}_{counter}"
            seen_ids.add(chunk_id)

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
                is_important=section_meta.get('important', False),
                char_count=len(content),
                hash=content_hash,
            )
            chunks.append(chunk)

        return chunks

    def chunks_to_dicts(self, chunks: list[Chunk]) -> list[dict]:
        """Chunk listesini dict listesine çevirir."""
        return [asdict(c) for c in chunks]
