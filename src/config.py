"""
Konfigürasyon Modülü
====================
Tüm proje ayarlarını merkezi olarak yönetir.
"""

import os
import logging
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

# Proje kök dizini
PROJECT_ROOT = Path(__file__).parent.parent

# .env dosyasını proje kökünden yükle
load_dotenv(PROJECT_ROOT / ".env")


def setup_logging():
    """Proje genelinde logging ayarla."""
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)

    # Root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level, logging.INFO))

    formatter = logging.Formatter(
        "%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # File handler — 10 MB * 5 dosya rotation
    from logging.handlers import RotatingFileHandler
    file_handler = RotatingFileHandler(
        log_dir / "chatbot.log",
        maxBytes=10 * 1024 * 1024,  # 10 MB
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)


setup_logging()


@dataclass
class GeminiConfig:
    """Gemini API ayarları."""
    api_key: str = ""
    embedding_model: str = "gemini-embedding-001"
    llm_model: str = "gemini-2.5-flash"
    embedding_batch_size: int = 100
    embedding_delay: float = 1.0


@dataclass
class OpenAIConfig:
    """OpenAI (ChatGPT) API ayarları."""
    api_key: str = ""
    embedding_model: str = "text-embedding-3-small"
    llm_model: str = "gpt-4o-mini"
    embedding_batch_size: int = 100
    embedding_delay: float = 0.5


@dataclass
class RetrievalConfig:
    """Retrieval ayarları."""
    top_k: int = 10
    rerank_top_k: int = 5
    bm25_weight: float = 0.3
    semantic_weight: float = 0.7
    use_reranker: bool = True


@dataclass
class PathConfig:
    """Dosya yolu ayarları."""
    chroma_db: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "chroma_db")
    documents: Path = field(default_factory=lambda: PROJECT_ROOT / "documents")
    chunks: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "chunks")


@dataclass
class Config:
    """Ana konfigürasyon sınıfı."""
    llm_provider: str = "openai"  # "gemini" veya "openai"
    gemini: GeminiConfig = field(default_factory=GeminiConfig)
    openai: OpenAIConfig = field(default_factory=OpenAIConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    paths: PathConfig = field(default_factory=PathConfig)
    chroma_collection_name: str = "hr_documents"
    # Karşılaştırılan RAG stratejisi: naive | self_rag | crag | adaptive | graph_rag
    strategy: str = "naive"

    def __post_init__(self):
        """Ortam değişkenlerinden ayarları yükle."""
        # Provider seçimi
        self.llm_provider = os.getenv("LLM_PROVIDER", "gemini").lower()

        # Strateji seçimi (karşılaştırmalı çalışma için)
        self.strategy = os.getenv("STRATEGY", self.strategy).lower()

        # Gemini ayarları
        self.gemini.api_key = os.getenv("GEMINI_API_KEY", "")
        if os.getenv("GEMINI_LLM_MODEL"):
            self.gemini.llm_model = os.getenv("GEMINI_LLM_MODEL")
        if os.getenv("GEMINI_EMBEDDING_MODEL"):
            self.gemini.embedding_model = os.getenv("GEMINI_EMBEDDING_MODEL")

        # OpenAI ayarları
        self.openai.api_key = os.getenv("OPENAI_API_KEY", "")
        if os.getenv("OPENAI_LLM_MODEL"):
            self.openai.llm_model = os.getenv("OPENAI_LLM_MODEL")
        if os.getenv("OPENAI_EMBEDDING_MODEL"):
            self.openai.embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL")

        # Path override — göreceli yollar PROJECT_ROOT'a göre çözümlenir
        def resolve_path(raw: str) -> Path:
            p = Path(raw)
            return p if p.is_absolute() else PROJECT_ROOT / p

        if os.getenv("CHROMA_DB_PATH"):
            self.paths.chroma_db = resolve_path(os.getenv("CHROMA_DB_PATH"))
        if os.getenv("DOCUMENTS_PATH"):
            self.paths.documents = resolve_path(os.getenv("DOCUMENTS_PATH"))
        if os.getenv("CHUNKS_PATH"):
            self.paths.chunks = resolve_path(os.getenv("CHUNKS_PATH"))

        # Retrieval override
        reranker_env = os.getenv("USE_RERANKER", "true").lower()
        self.retrieval.use_reranker = reranker_env in ("true", "1", "yes")
        if os.getenv("RETRIEVAL_TOP_K"):
            self.retrieval.top_k = int(os.getenv("RETRIEVAL_TOP_K"))
        if os.getenv("RETRIEVAL_RERANK_TOP_K"):
            self.retrieval.rerank_top_k = int(os.getenv("RETRIEVAL_RERANK_TOP_K"))

    @property
    def active_provider(self):
        """Aktif provider config'ini döndürür."""
        if self.llm_provider == "openai":
            return self.openai
        return self.gemini

    def validate(self):
        """Konfigürasyonu doğrula."""
        if self.llm_provider == "openai":
            if not self.openai.api_key:
                raise ValueError("OPENAI_API_KEY ayarlanmamış. .env dosyasını kontrol edin.")
        else:
            if not self.gemini.api_key:
                raise ValueError("GEMINI_API_KEY ayarlanmamış. .env dosyasını kontrol edin.")
        if not self.paths.documents.exists():
            raise FileNotFoundError(f"Doküman dizini bulunamadı: {self.paths.documents}")


_config_instance: Config | None = None


def get_config() -> Config:
    """Singleton config döndürür."""
    global _config_instance
    if _config_instance is None:
        _config_instance = Config()
    return _config_instance
