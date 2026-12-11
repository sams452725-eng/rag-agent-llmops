from __future__ import annotations

from pathlib import Path

import pytest

from rag_agent.prompts import PromptRegistry

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def prompts() -> PromptRegistry:
    return PromptRegistry(ROOT / "src" / "rag_agent" / "prompts" / "templates")
