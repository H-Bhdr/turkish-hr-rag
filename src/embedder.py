"""
Embedder Modülü
===============
Provider-agnostic embedding fonksiyonları (Gemini / OpenAI).
"""

import time
import logging
from src.config import Config
from src.rate_limiter import retry_on_rate_limit

logger = logging.getLogger(__name__)


class Embedder:
    """Provider-agnostic metin embedding."""

    def __init__(self, config: Config):
        self.config = config
        self.provider = config.llm_provider

        if self.provider == "openai":
            from openai import OpenAI
            self.client = OpenAI(api_key=config.openai.api_key, timeout=30.0)
            self.model = config.openai.embedding_model
            self.batch_size = config.openai.embedding_batch_size
            self.delay = config.openai.embedding_delay
        else:
            from google import genai
            self.client = genai.Client(
                api_key=config.gemini.api_key,
                http_options={'timeout': 30_000}
            )
            self.model = config.gemini.embedding_model
            self.batch_size = config.gemini.embedding_batch_size
            self.delay = config.gemini.embedding_delay

        logger.info(f"Embedder başlatıldı: provider={self.provider}, model={self.model}")

    @retry_on_rate_limit(max_retries=3, base_delay=10.0)
    def embed_text(self, text: str) -> list[float]:
        """Tek metin embedding."""
        if self.provider == "openai":
            response = self.client.embeddings.create(
                model=self.model,
                input=text,
            )
            return response.data[0].embedding
        else:
            result = self.client.models.embed_content(
                model=self.model,
                contents=text,
            )
            return list(result.embeddings[0].values)

    @retry_on_rate_limit(max_retries=3, base_delay=10.0)
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Batch embedding (rate limit'e dikkat)."""
        all_embeddings = []
        batch_size = min(self.batch_size, 20) if self.provider == "gemini" else self.batch_size

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]

            if self.provider == "openai":
                response = self.client.embeddings.create(
                    model=self.model,
                    input=batch,
                )
                all_embeddings.extend([d.embedding for d in response.data])
            else:
                result = self.client.models.embed_content(
                    model=self.model,
                    contents=batch,
                )
                all_embeddings.extend([list(e.values) for e in result.embeddings])

            if i + batch_size < len(texts):
                time.sleep(self.delay)

        return all_embeddings

    def embed_query(self, query: str) -> list[float]:
        """Sorgu embedding."""
        return self.embed_text(query)

    def embed_chunk(self, chunk: dict) -> list[float]:
        """Chunk embedding (context + content birleşik)."""
        text = f"{chunk.get('context', '')}\n\n{chunk.get('content', '')}"
        return self.embed_text(text)


# Geriye uyumluluk aliası
GeminiEmbedder = Embedder
