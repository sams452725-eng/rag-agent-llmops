"""Versioned prompt registry backed by YAML files.

File layout (one file per prompt)::

    name: rag_answer
    default: v2
    versions:
      v1:
        description: baseline
        template: |
          ... {context} ... {question}
      v2:
        ...

Prompts are code: they are reviewed in PRs, versioned, and selectable per request
(A/B tests, rollbacks) without redeploying the service.
"""

from __future__ import annotations

import string
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class PromptNotFoundError(KeyError):
    pass


@dataclass(frozen=True)
class PromptSpec:
    name: str
    version: str
    template: str
    description: str = ""
    input_variables: frozenset[str] = field(default_factory=frozenset)

    def render(self, **kwargs: Any) -> str:
        missing = self.input_variables - kwargs.keys()
        if missing:
            raise ValueError(f"prompt {self.name}@{self.version} missing variables: {sorted(missing)}")
        return self.template.format(**{k: kwargs[k] for k in self.input_variables})

    def to_langchain(self) -> Any:
        from langchain_core.prompts import PromptTemplate

        return PromptTemplate.from_template(self.template)


def _extract_variables(template: str) -> frozenset[str]:
    return frozenset(field_name for _, field_name, _, _ in string.Formatter().parse(template) if field_name)


class PromptRegistry:
    def __init__(self, prompt_dir: str | Path) -> None:
        self.prompt_dir = Path(prompt_dir)
        self._prompts: dict[str, dict[str, PromptSpec]] = {}
        self._defaults: dict[str, str] = {}
        self.reload()

    def reload(self) -> None:
        self._prompts.clear()
        self._defaults.clear()
        for path in sorted(self.prompt_dir.glob("*.y*ml")):
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            name = data.get("name") or path.stem
            versions = data.get("versions") or {}
            if not versions:
                raise ValueError(f"{path}: no versions defined")
            specs = {
                str(ver): PromptSpec(
                    name=name,
                    version=str(ver),
                    template=body["template"],
                    description=body.get("description", ""),
                    input_variables=_extract_variables(body["template"]),
                )
                for ver, body in versions.items()
            }
            default = str(data.get("default") or sorted(specs)[-1])
            if default not in specs:
                raise ValueError(f"{path}: default version {default!r} not found")
            self._prompts[name] = specs
            self._defaults[name] = default

    def get(self, name: str, version: str | None = None) -> PromptSpec:
        if name not in self._prompts:
            raise PromptNotFoundError(name)
        ver = version or self._defaults[name]
        try:
            return self._prompts[name][ver]
        except KeyError as exc:
            raise PromptNotFoundError(f"{name}@{ver}") from exc

    def versions(self, name: str) -> list[str]:
        if name not in self._prompts:
            raise PromptNotFoundError(name)
        return sorted(self._prompts[name])

    def default_version(self, name: str) -> str:
        return self._defaults[name]

    def list(self) -> dict[str, list[str]]:
        return {name: sorted(v) for name, v in self._prompts.items()}
