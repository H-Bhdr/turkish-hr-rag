# İmplementasyon ve Değerlendirme Metodolojisi

Bu belge, makalede tanımlanan 5 RAG yaklaşımının Python implementasyonunu ve
karşılaştırmalı değerlendirme kurulumunu özetler. (Makalenin "implementation
phase" bölümüne temel oluşturur.)

## 1. Genel Mimari

5 yaklaşım, ortak bileşenleri paylaşan seçilebilir **strateji** sınıfları olarak
gerçeklenmiştir (`src/strategies/`). Pahalı kaynaklar (ChromaDB vektör veritabanı,
BM25 indeksi, embedding modeli) `SharedComponents` içinde bir kez kurulur.

- **Vektör DB:** ChromaDB (kalıcı, cosine uzaklık)
- **Embedding:** `text-embedding-3-small` (OpenAI) — sağlayıcı değiştirilebilir
- **Üretim/akıl yürütme LLM'i:** `gpt-4o-mini` (OpenAI)
- **Korpus:** 10 İK dokümanı → 154 chunk (bölüm-temelli + bağlamsal embedding)

Her strateji `answer(question) -> {answer, sources, confidence, token_usage, meta}`
arayüzünü uygular.

## 2. Beş Yaklaşımın İmplementasyonu

### 2.1 Naive RAG (baseline) — [1]
Tek sorgu → saf dense (semantic) retrieval (top-k) → üretim. Sorgu genişletme,
hibrit arama, reranking veya düzeltme **yoktur**. Diğer yaklaşımların ölçüldüğü
referans hattıdır. (`src/strategies/naive.py`)

### 2.2 Self-RAG — [6]
İki aşamalı yansıma (reflection):
1. **Retrieve-on-demand:** LLM, sorunun retrieval gerektirip gerektirmediğine karar verir.
2. **ISREL:** getirilen pasajların alaka değerlendirmesi (alakasızlar elenir).
3. Üretim, ardından **ISSUP/ISUSE:** cevabın pasajlarca desteklenme ve yarar
   öz-değerlendirmesi; güven skoru buna göre ayarlanır.

> **Yaklaşıklık notu:** Orijinal Self-RAG, reflection token'larıyla *fine-tune*
> edilmiş bir model kullanır. API tabanlı model kullanıldığından bu davranış
> **prompt-tabanlı** olarak gerçeklenmiştir (eğitimsiz). (`src/strategies/self_rag.py`)

### 2.3 Corrective RAG (CRAG) — [7]
Hafif bir **retrieval evaluator** getirilen pasajları *Correct / Ambiguous /
Incorrect* olarak sınıflar:
- **Correct** → pasajları kullan
- **Incorrect** → düzeltici **re-query** (sorguyu yeniden yaz + gevşetilmiş retrieval)
- **Ambiguous** → ikisini birleştir

> **Sapma notu:** Orijinal CRAG, yetersiz retrieval'da **web araması** tetikler.
> Kapalı kurumsal korpus senaryosunda web araması devre dışıdır; düzeltme yalnızca
> **iç** mekanizmalarla yapılır. (`src/strategies/crag.py`)

### 2.4 Adaptive RAG — [8]
**Karmaşıklık sınıflandırıcı** sorguyu üç katmana ayırır ve yönlendirir:
- **A** → retrieval yok (parametrik/selamlama)
- **B** → tek adımlı (single-hop) retrieval
- **C** → çok adımlı (multi-hop): soruyu alt sorulara ayır, hepsini getir, birleştir

> **Yaklaşıklık notu:** Orijinal makale eğitilmiş bir T5 sınıflandırıcı kullanır;
> burada sınıflandırma prompt-tabanlıdır. (`src/strategies/adaptive.py`)

### 2.5 GraphRAG — [9]
Korpustan **bilgi grafiği** çıkarılır (LLM ile entity-ilişki üçlüleri →
`data/graph/graph.json`, 1143 varlık / 1173 ilişki). Sorgu zamanında sorgu
varlıkları grafa eşlenir, 1-hop komşular eklenir ve bu varlıklara bağlı chunk'lar
bağlam olarak getirilir (yerel/local arama). Graf yoksa semantic retrieval'a düşülür.

> **Sadeleştirme notu:** Orijinal GraphRAG ayrıca topluluk (community) özetleriyle
> global arama yapar; burada yerel (entity-temelli) arama uygulanmıştır. Graf,
> `scripts/build_graph.py` ile çevrimdışı kurulur. (`src/strategies/graph_rag.py`)

## 3. Değerlendirme Kurulumu

- **Veri kümesi:** `test_q.csv` — 55 soru, 6 kategori (servis, kıyafet, şirket aracı,
  izin/çalışma, sosyal komite, **doküman dışı**). Her sorunun referans cevabı
  (`beklenen_cevap`) mevcuttur.
- **Metrikler:**
  - **Doğruluk** (LLM-as-judge): sistem cevabı, referans cevaba göre 0/1/2 puanlanır
    (0 yanlış, 1 kısmi, 2 doğru) → ortalama ve "tam doğru %".
  - **Gecikme** (sn), **token kullanımı**, **LLM çağrı sayısı** (verimlilik).
  - **Güven (confidence) dağılımı**.
  - **Abstain** davranışı: doküman dışı sorularda İK'ya yönlendirme.
- **Judge modeli:** `gpt-4o-mini` (cevap üretiminden ayrı LLM örneği).
- **Çalıştırma:** `python scripts/compare_strategies.py --limit 0`
- **Çıktı:** `comparison_results/comparison_<ts>.csv` + `summary_<ts>.md`

## 4. Sonuçlar

Tam veri kümesi (55 soru, `gpt-4o-mini`, LLM-judge):

| Strateji | Doğruluk (avg/2) | Tam doğru % | Gecikme (sn) | Token (avg) | LLM çağrı (avg) |
|---|---|---|---|---|---|
| Naive RAG     | 1.88 (94%) | 88% | **2.23** | 1529 | **1.0** |
| Self-RAG      | 1.86 (93%) | 86% | 6.32 | 2314 | 4.0 |
| **CRAG**      | **1.93 (96%)** | **93%** | 4.28 | 2518 | 2.5 |
| Adaptive RAG  | 1.84 (92%) | 86% | 3.39 | 1448 | 2.2 |
| GraphRAG      | 1.88 (94%) | 88% | 2.73 | **1126** | 2.0 |

**Confidence dağılımı (yüksek / orta / düşük):**
Naive 56/0/0 · Self-RAG 32/19/5 · CRAG 42/7/7 · Adaptive 21/11/24 · GraphRAG 56/0/0

**Bulgular:**
- **CRAG en yüksek doğruluğu** verdi (%96); düzeltici re-query, zayıf eşleşmelerde
  bağlamı toparlayarak özellikle daha zor sorularda katkı sağladı.
- **Naive RAG** güçlü ve **en hızlı/en az çağrılı** baseline'dır — küçük ve iyi
  yapılandırılmış korpusta ileri yöntemlere kıyasla rekabetçidir.
- **GraphRAG en token-verimli** (~1126), Naive ile aynı doğrulukta.
- **Self-RAG** en pahalı (4 çağrı, en yüksek gecikme) ancak doğrulukta öne geçmedi —
  prompt-tabanlı yansımanın eğitimli Self-RAG'e kıyasla sınırı.
- **Adaptive RAG**, doküman-dışı soruları "A" rotasına yönlendirdiği için en yüksek
  "düşük güven/abstain" oranına sahip (24) — bu, istenen ihtiyatlı davranıştır.
- Naive ve GraphRAG'in tüm cevapları "yüksek" güven göstermesi, bu stratejilerin
  skor ölçeğinin RRF'e göre kalibre edilen eşikle örtüşmesindendir (kalibrasyon farkı).

## 5. Geçerlilik Tehditleri (Threats to Validity)

- **Yaklaşıklıklar:** Self-RAG, CRAG ve Adaptive RAG eğitimli model yerine
  prompt-tabanlı gerçeklenmiştir; orijinal makalelerin tam performansını yansıtmaz.
- **Korpus ölçeği:** 154 chunk'lık küçük korpus, ileri yöntemlerin (multi-hop,
  düzeltme) avantajını sınırlar; kurumsal ölçekte fark daha belirgin olabilir.
- **LLM-as-judge yanlılığı:** Otomatik puanlama, insan değerlendirmesine kıyasla
  sistematik sapma taşıyabilir.
- **Türkçe morfoloji:** Tokenizasyon yalnızca küçük-harf + stop-word filtresidir;
  kök/gövde (stemming) analizi içermez.
