"""
Beta (experimental) load-balancing strategies.

Modules here are NOT registered in the strategies facade and cannot be
selected through ``LLM_ROUTER_BALANCE_STRATEGY`` — they exist for offline
work and unit tests only.  Shipping an import here is a deliberate choice
so ``find_packages()`` includes the sub-package (namespace directories are
skipped) and the code actually lands in built distributions.
"""

from llm_router_api.core.lb.strategies.beta.adaptive import AdaptiveStrategy

__all__ = ["AdaptiveStrategy"]
