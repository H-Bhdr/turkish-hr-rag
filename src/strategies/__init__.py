"""
RAG Stratejileri — Makalede karşılaştırılan 5 yaklaşım
=====================================================
Naive RAG · Self-RAG · CRAG · Adaptive RAG · GraphRAG

Kullanım:
    from src.strategies import SharedComponents, get_strategy, STRATEGY_ORDER
    shared = SharedComponents(config)
    strat = get_strategy("crag", shared)
    result = strat.answer("Servis gecikti ne yapmalıyım?")
"""

from src.strategies.base import RAGStrategy, SharedComponents
from src.strategies.naive import NaiveRAG
from src.strategies.self_rag import SelfRAG
from src.strategies.crag import CorrectiveRAG
from src.strategies.adaptive import AdaptiveRAG
from src.strategies.graph_rag import GraphRAG

# Makaledeki sıra (Naive baseline → ileri yöntemler)
STRATEGY_CLASSES = [NaiveRAG, SelfRAG, CorrectiveRAG, AdaptiveRAG, GraphRAG]
STRATEGIES = {cls.name: cls for cls in STRATEGY_CLASSES}
STRATEGY_ORDER = [cls.name for cls in STRATEGY_CLASSES]
STRATEGY_LABELS = {cls.name: cls.label for cls in STRATEGY_CLASSES}


def get_strategy(name: str, shared: SharedComponents) -> RAGStrategy:
    """İsimden strateji örneği döndür."""
    cls = STRATEGIES.get(name)
    if cls is None:
        raise ValueError(
            f"Bilinmeyen strateji: '{name}'. Geçerli: {', '.join(STRATEGY_ORDER)}"
        )
    return cls(shared)


__all__ = [
    "RAGStrategy", "SharedComponents", "get_strategy",
    "STRATEGIES", "STRATEGY_ORDER", "STRATEGY_LABELS", "STRATEGY_CLASSES",
    "NaiveRAG", "SelfRAG", "CorrectiveRAG", "AdaptiveRAG", "GraphRAG",
]
