"""
Rate Limit Helper
=================
Gemini API rate limit yönetimi.
"""

import time
import functools


def retry_on_rate_limit(max_retries: int = 3, base_delay: float = 10.0):
    """Rate limit hatası durumunda otomatik bekleyip tekrar dener."""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    error_str = str(e)
                    if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                        if attempt < max_retries:
                            # Hata mesajından bekleme süresini çıkarmaya çalış
                            import re
                            match = re.search(r'retry in (\d+)', error_str)
                            if match:
                                wait = int(match.group(1)) + 2
                            else:
                                wait = base_delay * (attempt + 1)
                            print(f"⏳ Rate limit aşıldı. {wait:.0f} saniye bekleniyor... (deneme {attempt + 1}/{max_retries})")
                            time.sleep(wait)
                        else:
                            raise
                    else:
                        raise
        return wrapper
    return decorator
