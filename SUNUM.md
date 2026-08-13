---
marp: true
theme: default
paginate: true
size: 16:9
---

<!--
  Proje sunumu — slayt planı (Marp uyumlu).
  Render: `marp SUNUM.md --pdf`  veya VS Code "Marp for VS Code" eklentisi.
  Her slaytın altındaki <!-- Konuşma notu --> bloğu sunum modunda konuşmacıya görünür.
  Hedef süre: ~12-14 dk + demo. 4 kişi → her bölümü bir kişi anlatabilir.
-->

# Kurumsal Doküman Asistanı
## RAG Mimarisiyle Modern Yaklaşımların Karşılaştırmalı Çalışması

Kocaeli Üniversitesi — Yazılım Mühendisliği

<!-- Konuşma notu: Kendinizi ve projeyi tek cümleyle tanıtın: "Türkçe kurumsal dokümanlar üzerinde 5 farklı modern RAG yaklaşımını uygulayıp karşılaştırdık." -->

---

# Problem & Motivasyon

- Kurumsal dokümanlar (yönetmelik, prosedür, rapor) **milyonlarca sayfa** → çalışan bilgiye ulaşamıyor
- Klasik **anahtar kelime** araması anlamı yakalayamaz; tek başına **LLM halüsinasyon** üretir
- **Türkçe** ek zorluk: eklemeli (agglutinative) morfoloji, sınırlı NLP kaynağı
- Bilgi çalışanı **haftada ~1 gün**ünü bilgi ararken harcıyor (McKinsey 2024: kurumların %71'i GenAI kullanıyor)

<!-- Konuşma notu: Asıl ağrı noktası: yüksek riskli ortamda (uyum, finans) halüsinasyon ciddi sonuç doğurur. RAG bunu çözmeye aday. -->

---

# Amaç & Katkı

- **Türkçe** İK dokümanları için **referanslı, halüsinasyonu düşük** soru-cevap asistanı
- Son 2 yılın **5 modern RAG yaklaşımını** Python'da **uygula + karşılaştır**:
  Naive · Self-RAG · CRAG · Adaptive RAG · GraphRAG
- Katkılar: problem tanımı · matematiksel formülasyon · 20 kaynaklık literatür · **implementasyon + deney + sonuçlar**

<!-- Konuşma notu: Vurgu: bu sadece bir chatbot değil; 5 yaklaşımı aynı korpus üzerinde adil koşulda kıyaslayan bir çalışma. -->

---

# RAG Nedir?

```
Soru → [Retrieval]  vektör DB'den ilgili pasajlar
     → [Augment]    pasajlar + soru = bağlam
     → [Generation] LLM bağlama dayalı cevap + kaynak
```

- **Grounding:** LLM sadece getirilen bağlama dayanır → halüsinasyon ↓
- 3 aşama: **Indexing** (chunk→embedding→DB) · **Retrieval** (cosine benzerlik) · **Generation**

<!-- Konuşma notu: Makaledeki Eq.1 (cosine) ve Eq.3 (generation) buraya denk gelir. Kaynak gösterimi şeffaflık sağlar. -->

---

# Beş Yaklaşım — Genel Bakış

| Yaklaşım | Ana fikir |
|---|---|
| **Naive RAG** | Temel: dense retrieval + üret (baseline) |
| **Self-RAG** | Yansıma: retrieval kararı + alaka/destek öz-değerlendirme |
| **CRAG** | Düzeltici: retrieval'ı değerlendir, zayıfsa düzelt |
| **Adaptive RAG** | Uyarlanır: soru karmaşıklığına göre yönlendir |
| **GraphRAG** | Bilgi grafiği: entity-ilişki üzerinden getir |

<!-- Konuşma notu: Her birini bir cümleyle geç; detayları sonraki slaytlarda. Naive = referans hattı. -->

---

# Sistem Mimarisi

- **Ortak bileşen katmanı** → 5 strateji aynı altyapıyı paylaşır (adil kıyas)
- **ChromaDB** vektör DB (cosine) · **contextual embedding** (chunk'a bağlam cümlesi)
- **Hybrid retrieval:** dense (%70) + BM25 (%30) → **RRF** füzyon (k=60)
- **Generator:** grounding kuralları + kaynak gösterimi + güven skoru

> `score(d) = Σ wᵢ / (k + rankᵢ(d))`

<!-- Konuşma notu: "Tek değişen retrieval/düzeltme mantığı; korpus, index ve generator sabit" → ölçülen fark stratejiden gelir. -->

---

# Veri / Korpus

- **10** yapılandırılmış Türkçe İK dokümanı → **154 chunk** (bölüm-temelli)
- Konular: izin, servis, kıyafet, şirket aracı, eğitim, sosyal komite…
- Markdown + metadata (keywords, related sections, important)
- GraphRAG için çıkarılan graf: **1143 varlık · 1173 ilişki**

<!-- Konuşma notu: Küçük ama gerçek, yapılandırılmış kurumsal korpus. Proof-of-concept ölçeği. -->

---

# Yaklaşımların Detayı (1/2)

- **Self-RAG:** retrieve-on-demand kararı → ISREL (alaka filtresi) → üret → ISSUP/ISUSE (destek/yarar yansıması)
- **CRAG:** evaluator pasajları *Correct/Ambiguous/Incorrect* etiketler → zayıfsa **iç düzeltici re-query** (sorgu yeniden yazma + gevşetilmiş retrieval)

<!-- Konuşma notu: Dürüstlük notu burada söylenmeli (sonraki slaytta da var): bunlar prompt-tabanlı yaklaşık implementasyonlar. -->

---

# Yaklaşımların Detayı (2/2)

- **Adaptive RAG:** karmaşıklık sınıflandırıcı → **A** (retrieval yok) / **B** (tek-adım) / **C** (çok-adım ayrıştırma)
- **GraphRAG:** sorgu varlıkları → grafta eşleştir → 1-hop komşu → bağlı chunk'lar (yerel arama), eşleşme yoksa semantic fallback

> ⚠️ **Dürüstlük:** Self-RAG/CRAG/Adaptive **prompt-tabanlı yaklaşık** (eğitimli reflection-token/T5 yok); CRAG web araması yok (kapalı korpus); GraphRAG yerel arama.

<!-- Konuşma notu: Bu uyarıyı net söyleyin — hakem/jüri dürüstlüğü artı puan olarak görür. -->

---

# Deney Kurulumu

- **56 soru / 6 kategori** (servis, izin, kıyafet, araç, sosyal komite, **doküman-dışı**) — her sorunun **referans cevabı** var
- **Metrikler:** LLM-as-judge doğruluk (0/1/2) · gecikme · token · LLM çağrı · güven · **abstain** (doküman-dışı)
- Üretim + judge: `gpt-4o-mini`; embedding: `text-embedding-3-small`

<!-- Konuşma notu: Doküman-dışı 6 soru = halüsinasyon testi: sistem "bilmiyorum, İK'ya danışın" demeli. -->

---

# Sonuçlar — Genel

| Strateji | Doğruluk | Gecikme | Token | Çağrı |
|---|---|---|---|---|
| Naive RAG | 94% | **2.23s** | 1529 | **1.0** |
| Self-RAG | 93% | 6.32s | 2314 | 4.0 |
| **CRAG** | **96%** | 4.28s | 2518 | 2.5 |
| Adaptive RAG | 92% | 3.39s | 1448 | 2.2 |
| GraphRAG | 94% | 2.73s | **1126** | 2.0 |

<!-- Konuşma notu: CRAG en doğru; Naive en hızlı/ucuz baseline; GraphRAG en token-verimli. Doğruluk-maliyet dengesi anlatın. -->

---

# Sonuçlar — Kategori & Halüsinasyon

**Kategori bazlı (öne çıkanlar):** CRAG izin/çalışma kategorisinde **%96** (en zor, çok-bölümlü konu) — diğerleri %86-89

**Doküman-dışı (abstain / halüsinasyon önleme):**
- Naive · CRAG · Adaptive · GraphRAG → **6/6** doğru abstain
- Self-RAG → 5/6

<!-- Konuşma notu: Bu slayt makalenin ana temasını (halüsinasyon) kanıtlar: korpusta olmayan bilgide sistem uydurmuyor. -->

---

# Bulgular

- **CRAG** en yüksek doğruluk → düzeltici re-query zayıf retrieval'ı toparlıyor
- **Naive** küçük/düzenli korpusta güçlü ve **en ucuz** baseline
- **GraphRAG** aynı doğrulukta **en az token**
- **Self-RAG** en pahalı (4 çağrı) ama doğrulukta öne geçmedi → prompt-yaklaşığın sınırı
- **Adaptive** en ihtiyatlı (çok "düşük güven") → doküman-dışında güvenli

<!-- Konuşma notu: Ana mesaj: "tek kazanan yok; doğruluk-maliyet-ihtiyat dengesi göreve göre seçilmeli." -->

---

# Canlı Demo

- Web arayüzü: `http://localhost:8080`
- **Strateji seçici** ile aynı soru → 5 yaklaşımın cevabı, kaynağı, token/süresi
- Örnek: *"Evlenme izni kaç gün?"* → CRAG vs Naive vs GraphRAG

<!-- Konuşma notu: DEMO YEDEĞİ: ekran kaydı/screenshot hazır bulundurun (internet/API sorunu olursa). Önceden 1-2 soruyu cache'leyin ki hızlı dönsün. -->

---

# Kısıtlar

- **Yaklaşıklıklar:** Self-RAG/CRAG/Adaptive prompt-tabanlı (eğitimli değil)
- **Ölçek:** 154 chunk — proof-of-concept; kurumsal ölçekte fark büyüyebilir
- **LLM-judge** yanlılığı (insan değerlendirmesi değil)
- **Türkçe morfoloji:** sadece küçük-harf + stop-word (stemming yok)

<!-- Konuşma notu: Kısıtları açıkça söylemek bilimsel olgunluk göstergesi; gelecek iş slaytına bağlayın. -->

---

# Sonuç & Gelecek İş

**Sonuç:** 5 modern RAG yaklaşımını Türkçe kurumsal korpusta uygulayıp kıyasladık → **CRAG %96** ile en doğru; hepsi doküman-dışında güvenle abstain etti (halüsinasyon ↓)

**Gelecek iş:** Türkçe morfoloji ön-işleme + ablation · korpusu ölçekleme · prompt-yaklaşık yerine fine-tuned bileşen · faithfulness + insan değerlendirme

<!-- Konuşma notu: Tek cümlelik kapanış: "RAG mimarisi, Türkçe kurumsal bilgiye güvenilir ve şeffaf erişim için uygulanabilir bir çözüm." -->

---

# Teşekkürler — Sorular?

**Anahtar referanslar:** Self-RAG [6] · CRAG [7] · Adaptive RAG [8] · GraphRAG [9] · RAG Survey [2]

<!-- Konuşma notu: Olası sorular: "Neden prompt-tabanlı?" (API modeli, fine-tune kaynağı yok) · "Naive neden bu kadar iyi?" (küçük/düzenli korpus, tek-adım sorular) · "GraphRAG global arama?" (yerel uyguladık, gelecek iş). -->

---

<!--
  ── SUNUM İPUÇLARI (slayt değil, hazırlık notu) ────────────────────────────
  • Süre: ~12-14 dk. Slayt başına ~45-60 sn. Sonuç slaytlarında yavaşlayın.
  • Görsel ekleyin: (1) mimari diyagramı (slayt "Sistem Mimarisi"),
    (2) Tablo II/III bar grafiği, (3) demo ekran görüntüsü.
  • Rol dağılımı (4 kişi): Problem+Amaç → kişi 1; Yaklaşımlar+Mimari → kişi 2;
    Deney+Sonuçlar → kişi 3; Demo+Sonuç → kişi 4.
  • Demo yedeği: ekran kaydı + 1-2 soruyu önceden cache'leyin.
  • Marp ile PDF: `marp SUNUM.md --pdf --allow-local-files`
-->
