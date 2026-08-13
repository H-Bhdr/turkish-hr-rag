# Kurumsal Doküman Asistanı — 5 RAG Yaklaşımının Karşılaştırması

Türkçe İK yönetmelikleri üzerinde çalışan, **referanslı ve halüsinasyonu düşük**
bir soru‑cevap asistanı. Makalede karşılaştırılan **5 modern RAG yaklaşımını**
aynı korpus ve altyapı üzerinde uygular ve kıyaslar:

**Naive RAG · Self‑RAG · CRAG · Adaptive RAG · GraphRAG**

Web arayüzündeki strateji seçici ile aynı soruyu farklı yaklaşımlarla sorup
cevabı, kaynağını, gecikmesini ve token kullanımını karşılaştırabilirsiniz.

> Kurulum/değerlendirme metodolojisi: [`IMPLEMENTASYON_METODOLOJI.md`](IMPLEMENTASYON_METODOLOJI.md)
> · Sunum: [`SUNUM.md`](SUNUM.md)

---

## 1. Mimari (özet)

```
Soru → [Retrieval]  ChromaDB (cosine) + BM25 → RRF füzyon
     → [Augment]    ilgili pasajlar + soru = bağlam
     → [Generation] LLM bağlama dayalı, kaynaklı cevap + güven skoru
```

5 yaklaşım, ortak bileşenleri (`SharedComponents`: ChromaDB vektör DB, BM25 index,
embedding modeli, generator) paylaşan seçilebilir **strateji** sınıflarıdır
(`src/strategies/`). Böylece ölçülen fark yalnızca yaklaşımın kendisinden gelir.

| Strateji | Ana fikir | Modül |
|---|---|---|
| Naive RAG | Dense retrieval + üret (baseline) | `src/strategies/naive.py` |
| Self‑RAG | Retrieval kararı + alaka/destek öz‑değerlendirme | `src/strategies/self_rag.py` |
| CRAG | Retrieval'ı değerlendir, zayıfsa iç düzeltici re‑query | `src/strategies/crag.py` |
| Adaptive RAG | Soru karmaşıklığına göre yönlendir (A/B/C) | `src/strategies/adaptive.py` |
| GraphRAG | Bilgi grafiği (entity‑ilişki) üzerinden getir | `src/strategies/graph_rag.py` |

> Not: Self‑RAG / CRAG / Adaptive, API tabanlı modelle **prompt‑tabanlı yaklaşık**
> olarak gerçeklenmiştir (eğitimli reflection‑token / T5 yok). GraphRAG yerel
> (entity‑temelli) aramadır. Ayrıntı: `IMPLEMENTASYON_METODOLOJI.md`.

---

## 2. Gereksinimler

- **Python 3.11+**
- Bir LLM/embedding sağlayıcısı için API anahtarı: **OpenAI** veya **Google Gemini**

---

## 3. Kurulum

```bash
# 1) Sanal ortam
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2) Bağımlılıklar
pip install -r requirements.txt

# 3) Ortam değişkenleri
cp .env.example .env
#   .env içine API anahtarınızı girin ve LLM_PROVIDER'ı seçin (openai | gemini)
#   Tarayıcıdan erişim için CHATBOT_API_KEY belirleyin (örn. openssl rand -hex 32)
```

`.env` içindeki başlıca ayarlar:

| Değişken | Açıklama |
|---|---|
| `LLM_PROVIDER` | `openai` veya `gemini` |
| `OPENAI_API_KEY` / `GEMINI_API_KEY` | Seçilen sağlayıcının anahtarı |
| `CHATBOT_API_KEY` | Web arayüzü/API için `X-API-Key`. Boşsa auth kapalı (sadece local). |
| `STRATEGY` | Varsayılan strateji (`naive`, `crag`, …) |
| `PORT` | API portu (varsayılan 8080) |

---

## 4. Veriyi hazırla (ilk çalıştırmada bir kez)

```bash
# Markdown dokümanları parse edip chunk'la → data/chunks/
python scripts/parse_documents.py

# Chunk'ları embed edip ChromaDB'ye yükle → data/chroma_db/
python scripts/index_documents.py

# (GraphRAG için) bilgi grafiğini kur → data/graph/graph.json
python scripts/build_graph.py
```

> `data/` klasörü `.gitignore`'dadır (yeniden üretilebilir). GraphRAG grafı yoksa
> ilgili strateji otomatik olarak semantic aramaya düşer; diğer 4 yaklaşım grafa
> ihtiyaç duymaz. `index_documents.py` web sunucusu ilk açılışta index yoksa
> otomatik de çağrılır.

---

## 5. Çalıştırma

### Web arayüzü (önerilen)

```bash
python main_api.py
# → http://localhost:8080  (arayüz)
# → http://localhost:8080/docs  (Swagger API)
```

Tarayıcıda **⚙ Ayarlar** → `CHATBOT_API_KEY` değerini girin (auth açıksa).
Sağ üstteki **RAG yaklaşımı** seçicisiyle stratejiyi değiştirip aynı soruyu
karşılaştırın.

### Terminal

```bash
python main_cli.py --strategy crag
# Çalışırken: 'strateji naive' ile değiştir, 'q' ile çık.
```

---

## 6. Karşılaştırmalı değerlendirme

55 soruluk `test_q.csv` üzerinde 5 stratejiyi LLM‑as‑judge + objektif metriklerle
(gecikme, token, LLM çağrısı, güven dağılımı) kıyaslar:

```bash
python scripts/compare_strategies.py             # ilk 15 soru (hızlı)
python scripts/compare_strategies.py --limit 0   # tüm 55 soru
python scripts/compare_strategies.py --strategies naive,crag
python scripts/compare_strategies.py --no-judge  # sadece objektif metrikler
```

Çıktı: `comparison_results/comparison_<ts>.csv` + `summary_<ts>.md`.
Örnek sonuçlar `comparison_results/` ve `IMPLEMENTASYON_METODOLOJI.md` §4'tedir.

---

## 7. REST API uçları

| Yöntem | Uç | Auth | Açıklama |
|---|---|---|---|
| GET | `/health` | hayır | Sağlık + provider/model + index durumu |
| GET | `/strategies` | hayır | 5 stratejinin listesi + varsayılan |
| POST | `/chat` | evet* | `{ "question": "...", "strategy": "crag" }` |

\* `CHATBOT_API_KEY` tanımlıysa `X-API-Key` başlığı zorunludur.

---

## 8. Proje yapısı

```
hr-rag-project/
├── main_api.py              # FastAPI sunucusu (5 strateji + web arayüzü)
├── main_cli.py              # Terminal arayüzü
├── static/index.html        # Web arayüzü (strateji seçici)
├── documents/               # 10 Türkçe İK dokümanı (Markdown)
├── test_q.csv               # 55 değerlendirme sorusu + referans cevaplar
├── scripts/
│   ├── parse_documents.py   # Markdown → chunk
│   ├── index_documents.py   # chunk → embedding → ChromaDB
│   ├── build_graph.py       # bilgi grafiği (GraphRAG)
│   └── compare_strategies.py# karşılaştırma harness'i (LLM‑judge)
├── src/
│   ├── config.py            # konfigürasyon (.env)
│   ├── embedder.py          # embedding (OpenAI/Gemini)
│   ├── retriever.py         # hibrit arama (semantic + BM25 + RRF)
│   ├── generator.py         # cevap üretimi + güven skoru
│   ├── llm_client.py        # provider‑agnostik LLM client
│   ├── chunker.py           # doküman parse/chunk
│   └── strategies/          # 5 RAG yaklaşımı + ortak temel
└── data/                    # (gitignore) chroma_db, chunks, graph
```
