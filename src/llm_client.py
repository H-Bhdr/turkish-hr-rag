"""
LLM Client Abstraction
======================
Gemini ve OpenAI arasında geçiş yapabilen LLM client.
"""

import logging
from src.config import Config
from src.rate_limiter import retry_on_rate_limit

logger = logging.getLogger(__name__)


class LLMClient:
    """Provider-agnostic LLM client."""

    def __init__(self, config: Config):
        self.config = config
        self.provider = config.llm_provider
        # Token kullanım sayacı
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_thinking_tokens = 0
        self.call_count = 0

        if self.provider == "openai":
            from openai import OpenAI
            self.client = OpenAI(api_key=config.openai.api_key, timeout=30.0)
            self.model_name = config.openai.llm_model
        else:
            from google import genai
            self.client = genai.Client(
                api_key=config.gemini.api_key,
                http_options={'timeout': 30_000}
            )
            self.model_name = config.gemini.llm_model

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens + self.total_thinking_tokens

    def reset_token_count(self):
        """Token sayacını sıfırla."""
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_thinking_tokens = 0
        self.call_count = 0

    def _extract_token_usage(self, response) -> dict:
        """Response'dan token kullanımını çıkar (her iki provider için)."""
        usage = {"input": 0, "output": 0, "thinking": 0, "total": 0}

        try:
            if self.provider == "openai":
                if response.usage:
                    usage["input"] = response.usage.prompt_tokens or 0
                    usage["output"] = response.usage.completion_tokens or 0
                    # OpenAI reasoning token (o1, o3 modeller için)
                    if hasattr(response.usage, 'completion_tokens_details') and response.usage.completion_tokens_details:
                        usage["thinking"] = getattr(response.usage.completion_tokens_details, 'reasoning_tokens', 0) or 0
                    usage["total"] = response.usage.total_tokens or 0
            else:
                meta = getattr(response, 'usage_metadata', None)
                if meta:
                    usage["input"] = getattr(meta, 'prompt_token_count', 0) or 0
                    usage["output"] = getattr(meta, 'candidates_token_count', 0) or 0
                    usage["thinking"] = getattr(meta, 'thoughts_token_count', 0) or 0
                    usage["total"] = getattr(meta, 'total_token_count', 0) or 0
        except Exception as e:
            logger.debug(f"Token kullanımı okunamadı: {e}")

        # total hesaplanmadıysa manual topla
        if usage["total"] == 0:
            usage["total"] = usage["input"] + usage["output"] + usage["thinking"]

        return usage

    @retry_on_rate_limit(max_retries=3, base_delay=10.0)
    def generate(self, prompt: str) -> str:
        """Metin üret ve string döndür."""
        if self.provider == "openai":
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
            )
            usage = self._extract_token_usage(response)
            self.total_input_tokens += usage["input"]
            self.total_output_tokens += usage["output"]
            self.total_thinking_tokens += usage["thinking"]
            self.call_count += 1

            logger.info(
                f"LLM [{self.provider}/{self.model_name}] "
                f"input={usage['input']}, output={usage['output']}, "
                f"thinking={usage['thinking']}, toplam={usage['total']}"
            )
            return response.choices[0].message.content.strip()
        else:
            response = self.client.models.generate_content(
                model=self.model_name, contents=prompt
            )
            usage = self._extract_token_usage(response)
            self.total_input_tokens += usage["input"]
            self.total_output_tokens += usage["output"]
            self.total_thinking_tokens += usage["thinking"]
            self.call_count += 1

            logger.info(
                f"LLM [{self.provider}/{self.model_name}] "
                f"input={usage['input']}, output={usage['output']}, "
                f"thinking={usage['thinking']}, toplam={usage['total']}"
            )
            return response.text.strip()
