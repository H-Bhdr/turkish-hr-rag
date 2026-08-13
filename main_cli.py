"""
İK RAG Chatbot - Terminal Arayüzü (5 RAG Stratejisi)
====================================================
Terminalde çalışan, strateji seçilebilen interaktif chatbot.

Kullanım:
  python main_cli.py                 # varsayılan strateji (config.strategy)
  python main_cli.py --strategy crag # belirli bir strateji ile başlat

Çalışırken komutlar:
  q / quit            → çıkış
  strateji <ad>       → stratejiyi değiştir (naive | self_rag | crag | adaptive | graph_rag)
  stratejiler         → mevcut stratejileri listele
"""

import sys
import argparse
from pathlib import Path

# Proje kökü
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.config import get_config


def check_index_exists(config) -> bool:
    """ChromaDB index'inin var olup olmadığını kontrol et."""
    db_path = config.paths.chroma_db
    return db_path.exists() and any(db_path.iterdir()) if db_path.exists() else False


def run_indexing():
    """Dokümanları indexle."""
    print("📦 Dokümanlar indexleniyor, lütfen bekleyin...\n")
    import subprocess
    script = project_root / "scripts" / "index_documents.py"
    result = subprocess.run([sys.executable, str(script)])
    if result.returncode != 0:
        print("❌ Indexleme başarısız!")
        sys.exit(1)
    print()


def main():
    from src.strategies import SharedComponents, get_strategy, STRATEGY_ORDER, STRATEGY_LABELS

    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default=None, help="Başlangıç stratejisi: " + " | ".join(STRATEGY_ORDER))
    args = ap.parse_args()

    config = get_config()
    try:
        config.validate()
    except ValueError as e:
        print(f"❌ {e}")
        sys.exit(1)

    if not check_index_exists(config):
        print("⚠️  ChromaDB index'i bulunamadı. İlk indexleme yapılıyor...\n")
        run_indexing()

    current = args.strategy or config.strategy
    if current not in STRATEGY_ORDER:
        current = STRATEGY_ORDER[0]

    print("🔄 Bileşenler ve stratejiler yükleniyor...")
    try:
        shared = SharedComponents(config)
        strategies = {name: get_strategy(name, shared) for name in STRATEGY_ORDER}
    except Exception as e:
        print(f"❌ Yükleme başarısız: {e}")
        sys.exit(1)

    print()
    print("=" * 60)
    print("🤖 İK Chatbot — 5 RAG Yaklaşımı")
    print(f"   Aktif strateji: {STRATEGY_LABELS[current]}")
    print("   Komutlar: 'q' çıkış · 'strateji <ad>' değiştir · 'stratejiler' listele")
    print("=" * 60)
    print()

    while True:
        try:
            question = input(f"[{current}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n👋 Görüşmek üzere!")
            break

        if not question:
            continue
        if question.lower() in ("q", "quit", "exit", "çık"):
            print("\n👋 Görüşmek üzere!")
            break
        if question.lower() in ("stratejiler", "strategies"):
            for n in STRATEGY_ORDER:
                mark = "→" if n == current else " "
                print(f"  {mark} {n:10} — {STRATEGY_LABELS[n]}")
            print()
            continue
        if question.lower().startswith("strateji "):
            name = question.split(maxsplit=1)[1].strip().lower()
            if name in strategies:
                current = name
                print(f"✅ Strateji değişti: {STRATEGY_LABELS[current]}\n")
            else:
                print(f"⚠️  Bilinmeyen strateji. Geçerli: {', '.join(STRATEGY_ORDER)}\n")
            continue

        try:
            result = strategies[current].answer(question)
            print(f"\n📋 Cevap [{STRATEGY_LABELS[current]}]:")
            print(result["answer"])
            print()
            if result.get("sources"):
                print(f"📌 Kaynaklar: {' | '.join(result['sources'])}")
            print(f"🎯 Güven: {result.get('confidence', '-')}")
            t = result.get("token_usage", {})
            if t:
                print(f"🔢 Token: {t.get('total_tokens', 0)} "
                      f"(giriş: {t.get('input_tokens', 0)}, çıkış: {t.get('output_tokens', 0)}, "
                      f"çağrı: {t.get('call_count', 0)})")
            print()
        except Exception as e:
            print(f"\n❌ Hata oluştu: {e}\n")


if __name__ == "__main__":
    main()
