from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from searchbrain.models import ProviderResult, SearchRequest
from searchbrain.providers.base import SearchProvider, search_with_retry
from searchbrain.providers.glm import GLMProvider


class _TimeoutProvider(SearchProvider):
    name = "timeout"

    def __init__(self, retry_safe: bool):
        self.retry_safe = retry_safe
        # 熔断器按 provider 名共享；测试之间使用独立名称避免上一次失败污染。
        self.name = f"timeout-{'safe' if retry_safe else 'unsafe'}"
        self.calls = 0

    def search(self, request: SearchRequest) -> ProviderResult:
        self.calls += 1
        return ProviderResult(
            provider=self.name, query=request.query,
            raw_metadata={"error": "timed out"},
        )


class CostSafetyTests(unittest.TestCase):
    def test_non_idempotent_provider_is_not_retried(self) -> None:
        provider = _TimeoutProvider(retry_safe=False)
        search_with_retry(provider, SearchRequest(query="fixture"), retries=2)
        self.assertEqual(provider.calls, 1)

    def test_explicitly_retry_safe_provider_keeps_retry_behavior(self) -> None:
        provider = _TimeoutProvider(retry_safe=True)
        search_with_retry(provider, SearchRequest(query="fixture"), retries=2)
        self.assertEqual(provider.calls, 3)

    def test_glm_defaults_to_standard_engine(self) -> None:
        self.assertEqual(GLMProvider()._engine, "search_std")


if __name__ == "__main__":
    unittest.main()
