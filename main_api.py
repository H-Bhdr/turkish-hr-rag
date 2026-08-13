"""
İK RAG Chatbot - FastAPI Sunucusu (5 RAG Stratejisi)
====================================================
Makalede karşılaştırılan 5 RAG yaklaşımını (Naive · Self-RAG · CRAG ·
Adaptive · GraphRAG) tek bir web arayüzü/REST API üzerinden sunar.
Kullanıcı strateji seçici ile aynı soruyu farklı yaklaşımlarla deneyebilir.

Kullanım:
  python main_api.py
  veya
  uvicorn main_api:app --host 0.0.0.0 --port 8080
"""

import os
import sys
import time
import logging
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security.api_key import APIKeyHeader
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

# Proje kökü
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.config import get_config, setup_logging

# Logging
setup_logging()
logger = logging.getLogger(__name__)

# Karşılaştırılan 5 RAG stratejisi (isim → strateji örneği)
strategies = {}


# ──────────────────────────── API Key Auth ────────────────────────────

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def require_api_key(api_key: str = Security(_api_key_header)):
    """
    X-API-Key header doğrulaması.
    CHATBOT_API_KEY env değişkeni tanımlıysa zorunlu tutulur.
    Tanımlı değilse (geliştirme modu) geçilir.
    """
    expected = os.getenv("CHATBOT_API_KEY", "")
    if not expected:
        return  # Dev modu: key tanımlı değil, geç
    if api_key != expected:
        raise HTTPException(status_code=401, detail="Geçersiz API anahtarı.")


# ──────────────────────────── Uygulama Başlatma ────────────────────────────

def init_strategies():
    """ChromaDB index'ini hazırla ve 5 RAG stratejisini kur."""
    global strategies
    config = get_config()
    config.validate()

    # Index kontrolü — yoksa dokümanları indexle
    db_path = config.paths.chroma_db
    if not db_path.exists() or not any(db_path.iterdir()):
        logger.info("ChromaDB index bulunamadı, indexleme başlatılıyor...")
        import subprocess
        script = project_root / "scripts" / "index_documents.py"
        result = subprocess.run([sys.executable, str(script)])
        if result.returncode != 0:
            raise RuntimeError("Indexleme başarısız!")

    from src.strategies import SharedComponents, get_strategy, STRATEGY_ORDER
    shared = SharedComponents(config)  # ChromaDB + BM25 + embedder + generator + LLM
    strategies = {name: get_strategy(name, shared) for name in STRATEGY_ORDER}
    logger.info(
        f"RAG stratejileri hazır ({config.llm_provider}/{config.active_provider.llm_model}): "
        f"{', '.join(STRATEGY_ORDER)}"
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Uygulama başlangıç/kapanış lifecycle."""
    init_strategies()
    yield
    logger.info("API sunucusu kapatılıyor")


app = FastAPI(
    title="İK RAG Chatbot API — 5 Strateji",
    description="Fabrika İK yönetmelikleri üzerinde 5 RAG yaklaşımını "
                "(Naive · Self-RAG · CRAG · Adaptive · GraphRAG) karşılaştırmalı sunan API.",
    version="2.0.0",
    lifespan=lifespan,
)

# CORS — ALLOWED_ORIGINS env'den alınır (virgülle ayrılmış liste)
_raw_origins = os.getenv("ALLOWED_ORIGINS", "")
_allowed_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()] if _raw_origins else []

if _allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_allowed_origins,
        allow_credentials=False,
        allow_methods=["POST", "GET"],
        allow_headers=["X-API-Key", "Content-Type"],
    )
    logger.info(f"CORS aktif: {_allowed_origins}")
else:
    logger.info("CORS devre dışı (ALLOWED_ORIGINS tanımlı değil)")


# ──────────────────────────── Request/Response Modelleri ────────────────────────────

class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Kullanıcının sorusu (Türkçe)",
        examples=["Servis gecikti ne yapmalıyım?"],
    )
    strategy: str | None = Field(
        default=None,
        description="RAG stratejisi: naive | self_rag | crag | adaptive | graph_rag. "
                    "Boş/None ise varsayılan strateji (config.strategy) kullanılır.",
        examples=["crag"],
    )
    user_id: str | None = Field(
        default=None,
        max_length=100,
        description="İsteğe bağlı kullanıcı ID'si (sadece istemci tarafı; sunucuda kullanılmaz).",
    )


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    total_tokens: int = 0
    call_count: int = 0


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    confidence: str
    strategy: str
    token_usage: TokenUsage
    response_time_sec: float
    meta: dict = {}


class HealthResponse(BaseModel):
    status: str
    provider: str
    model: str
    index_ready: bool
    strategies_ready: bool


# ──────────────────────────── Endpoint'ler ────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Sistem"])
async def health_check():
    """Sistem sağlık kontrolü. Auth gerektirmez (load balancer / uptime monitor için)."""
    config = get_config()
    db_path = config.paths.chroma_db
    index_ready = db_path.exists() and any(db_path.iterdir()) if db_path.exists() else False

    return HealthResponse(
        status="ok" if strategies else "initializing",
        provider=config.llm_provider,
        model=config.active_provider.llm_model,
        index_ready=index_ready,
        strategies_ready=bool(strategies),
    )


@app.get("/strategies", tags=["Sistem"])
async def list_strategies():
    """Mevcut 5 RAG stratejisini listele (UI strateji seçici için). Auth gerektirmez."""
    from src.strategies import STRATEGY_ORDER, STRATEGY_LABELS
    config = get_config()
    return {
        "strategies": [{"name": n, "label": STRATEGY_LABELS[n]} for n in STRATEGY_ORDER],
        "default": config.strategy if config.strategy in STRATEGY_ORDER else STRATEGY_ORDER[0],
        "ready": bool(strategies),
    }


@app.post("/chat", response_model=ChatResponse, tags=["Chatbot"],
          dependencies=[Security(require_api_key)])
async def chat(request: ChatRequest):
    """
    Seçilen RAG stratejisiyle İK chatbot'a soru sor.

    Soru Türkçe olmalıdır. Sistem ilgili yönetmelik bölümlerini bulur ve
    doğal dilde, kaynak referanslı bir cevap üretir. Strateji belirtilmezse
    varsayılan strateji (config.strategy) kullanılır.
    """
    if not strategies:
        raise HTTPException(status_code=503, detail="Stratejiler henüz hazır değil, lütfen bekleyin.")

    config = get_config()
    name = request.strategy or config.strategy
    if name not in strategies:
        raise HTTPException(
            status_code=400,
            detail=f"Bilinmeyen strateji: '{name}'. Geçerli: {', '.join(strategies)}",
        )

    start_time = time.time()
    try:
        r = strategies[name].answer(request.question)
    except Exception as e:
        logger.error(f"Strateji '{name}' hatası: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Cevap üretilirken bir hata oluştu.")

    return ChatResponse(
        answer=r["answer"],
        sources=r["sources"],
        confidence=r["confidence"],
        strategy=name,
        token_usage=TokenUsage(**r.get("token_usage", {})),
        response_time_sec=round(time.time() - start_time, 2),
        meta=r.get("meta", {}),
    )


# ──────────────────────────── Web Arayüzü (Static UI) ────────────────────────────

_static_dir = project_root / "static"
if _static_dir.exists():
    @app.get("/", include_in_schema=False)
    async def root():
        """Kök URL'i web arayüzüne yönlendir."""
        return RedirectResponse(url="/ui/")

    # Aynı origin'den servis edilir → tarayıcı CORS sorunu olmaz.
    app.mount("/ui", StaticFiles(directory=str(_static_dir), html=True), name="ui")
    logger.info(f"Web arayüzü aktif: /ui/ ({_static_dir})")


# ──────────────────────────── Ana Giriş Noktası ────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main_api:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8080")),
        reload=False,
        log_level=os.getenv("LOG_LEVEL", "info").lower(),
    )
