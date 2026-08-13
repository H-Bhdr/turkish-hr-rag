"""
RAG Stratejileri Karşılaştırma Harness'i
========================================
Makalede tanımlanan 5 yaklaşımı (Naive / Self-RAG / CRAG / Adaptive / GraphRAG)
test_q.csv üzerinde çalıştırır ve karşılaştırmalı metrikler üretir:

  • Doğruluk (LLM-as-judge: cevap vs beklenen_cevap, 0/1/2 → %)
  • Gecikme (sn), token kullanımı, LLM çağrı sayısı
  • Güven (confidence) dağılımı

Çıktı: comparison_results/comparison_<ts>.csv + summary_<ts>.md

Kullanım:
  python scripts/compare_strategies.py                 # ilk 15 soru, tüm stratejiler, LLM-judge açık
  python scripts/compare_strategies.py --limit 0       # tüm 55 soru
  python scripts/compare_strategies.py --strategies naive,crag
  python scripts/compare_strategies.py --no-judge      # sadece objektif metrikler
"""

import sys
import csv
import json
import time
import argparse
from pathlib import Path
from datetime import datetime
from collections import defaultdict

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config import get_config
from src.llm_client import LLMClient
from src.strategies import SharedComponents, get_strategy, STRATEGY_ORDER, STRATEGY_LABELS
from src.strategies.base import parse_json

JUDGE_PROMPT = (
    "Bir soruya verilen SİSTEM cevabını, BEKLENEN (referans) cevaba göre değerlendir.\n"
    "Puan: 2 = doğru ve yeterli, 1 = kısmen doğru/eksik, 0 = yanlış veya alakasız.\n"
    "Doküman dışı sorularda beklenen cevap 'İK'ya danışın' türündeyse, sistem de "
    "buna yönlendiriyorsa 2 ver.\n"
    'Sadece JSON döndür: {{"score": 2, "reason": "kısa gerekçe"}}\n\n'
    "SORU: {question}\n\nBEKLENEN: {expected}\n\nSİSTEM: {actual}"
)


def judge(judge_llm, question, expected, actual) -> dict:
    try:
        verdict = parse_json(judge_llm.generate(
            JUDGE_PROMPT.format(question=question, expected=expected, actual=actual)
        )) or {}
        score = verdict.get("score")
        score = int(score) if score in (0, 1, 2, "0", "1", "2") else None
        return {"score": score, "reason": verdict.get("reason", "")}
    except Exception as e:
        return {"score": None, "reason": f"judge hatası: {e}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=15, help="Soru sayısı (0=tümü)")
    ap.add_argument("--strategies", type=str, default="", help="virgülle: naive,crag,...")
    ap.add_argument("--no-judge", action="store_true", help="LLM-judge'ı kapat")
    args = ap.parse_args()

    config = get_config()
    config.validate()

    selected = [s.strip() for s in args.strategies.split(",") if s.strip()] or STRATEGY_ORDER
    use_judge = not args.no_judge

    print(f"🔧 Bileşenler kuruluyor (provider={config.llm_provider}, model={config.active_provider.llm_model})...")
    shared = SharedComponents(config)
    strategies = {name: get_strategy(name, shared) for name in selected}
    judge_llm = LLMClient(config) if use_judge else None

    # Test sorularını yükle
    rows = list(csv.DictReader(open(project_root / "test_q.csv", encoding="utf-8")))
    if args.limit:
        rows = rows[: args.limit]
    print(f"📋 {len(rows)} soru × {len(selected)} strateji = {len(rows)*len(selected)} çalıştırma"
          f"{' + LLM-judge' if use_judge else ''}\n")

    detailed = []
    agg = {name: defaultdict(float) for name in selected}
    conf_dist = {name: defaultdict(int) for name in selected}

    for ri, row in enumerate(rows):
        q = row["soru"]
        expected = row.get("beklenen_cevap", "")
        print(f"[{ri+1}/{len(rows)}] {q[:60]}")
        for name in selected:
            t0 = time.time()
            try:
                res = strategies[name].answer(q)
                err = None
            except Exception as e:
                res = {"answer": f"(HATA: {e})", "sources": [], "confidence": "yok",
                       "token_usage": {}, "meta": {"error": str(e)}}
                err = str(e)
            latency = time.time() - t0

            tu = res.get("token_usage", {})
            jr = judge(judge_llm, q, expected, res["answer"]) if (use_judge and not err) else {"score": None, "reason": ""}

            detailed.append({
                "id": row.get("id", ri + 1),
                "kategori": row.get("kategori", ""),
                "soru": q,
                "beklenen_cevap": expected,
                "strateji": name,
                "cevap": res["answer"],
                "kaynaklar": " | ".join(res.get("sources", [])),
                "confidence": res.get("confidence", ""),
                "judge_score": jr["score"],
                "judge_reason": jr["reason"],
                "latency_sn": round(latency, 2),
                "total_tokens": tu.get("total_tokens", 0),
                "call_count": tu.get("call_count", 0),
                "meta": json.dumps(res.get("meta", {}), ensure_ascii=False),
            })

            a = agg[name]
            a["n"] += 1
            a["latency"] += latency
            a["tokens"] += tu.get("total_tokens", 0)
            a["calls"] += tu.get("call_count", 0)
            if jr["score"] is not None:
                a["judged"] += 1
                a["score_sum"] += jr["score"]
                if jr["score"] == 2:
                    a["correct"] += 1
            conf_dist[name][res.get("confidence", "yok")] += 1
            sc = jr["score"] if jr["score"] is not None else "-"
            print(f"    {STRATEGY_LABELS[name]:14} judge={sc} conf={res.get('confidence',''):7} "
                  f"{latency:.1f}sn {tu.get('total_tokens',0)}tok")

    # Çıktı dosyaları
    out_dir = project_root / "comparison_results"
    out_dir.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    csv_path = out_dir / f"comparison_{ts}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(detailed[0].keys()))
        w.writeheader()
        w.writerows(detailed)

    # Özet markdown tablosu
    lines = [
        f"# RAG Stratejileri Karşılaştırması",
        f"\n**Tarih:** {ts} · **Soru:** {len(rows)} · **Provider:** {config.llm_provider}"
        f" ({config.active_provider.llm_model}) · **LLM-judge:** {'açık' if use_judge else 'kapalı'}\n",
        "| Strateji | Doğruluk (avg/2) | Tam doğru % | Gecikme (sn) | Token (avg) | LLM çağrı (avg) |",
        "|---|---|---|---|---|---|",
    ]
    for name in selected:
        a = agg[name]
        n = a["n"] or 1
        judged = a["judged"] or 1
        acc_avg = (a["score_sum"] / judged / 2 * 100) if use_judge else 0
        full = (a["correct"] / judged * 100) if use_judge else 0
        lines.append(
            f"| {STRATEGY_LABELS[name]} | "
            f"{(a['score_sum']/judged):.2f} ({acc_avg:.0f}%) | "
            f"{full:.0f}% | {a['latency']/n:.2f} | {a['tokens']/n:.0f} | {a['calls']/n:.1f} |"
        )
    lines.append("\n## Güven (confidence) dağılımı\n")
    lines.append("| Strateji | yüksek | orta | düşük | yok |")
    lines.append("|---|---|---|---|---|")
    for name in selected:
        c = conf_dist[name]
        lines.append(f"| {STRATEGY_LABELS[name]} | {c['yüksek']} | {c['orta']} | {c['düşük']} | {c['yok']} |")
    summary = "\n".join(lines)
    md_path = out_dir / f"summary_{ts}.md"
    md_path.write_text(summary + "\n", encoding="utf-8")

    print("\n" + "=" * 70)
    print(summary)
    print("=" * 70)
    print(f"\n✅ Detay : {csv_path}")
    print(f"✅ Özet  : {md_path}")


if __name__ == "__main__":
    main()
