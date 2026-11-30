"""Model catalog: what models exist, what they cost, and what they can do."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "config" / "models.yaml"


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    api_key_env: str

    @property
    def api_key(self) -> str | None:
        return os.environ.get(self.api_key_env)


@dataclass(frozen=True)
class ModelSpec:
    id: str
    provider: str
    tier: int
    price_in: float  # USD per 1M input tokens
    price_out: float  # USD per 1M output tokens
    context_window: int = 128_000
    supports_tools: bool = True
    # Extra fields merged into every request to this model (provider-specific knobs).
    params: dict = field(default_factory=dict, hash=False, compare=False)

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.price_in + output_tokens * self.price_out) / 1_000_000


@dataclass(frozen=True)
class RoutingPolicy:
    expected_output_tokens: int = 400
    max_cost_per_request_usd: float = 0.25
    daily_budget_usd: float = 20.0
    breaker_failures: int = 3
    breaker_cooldown_s: float = 60.0


@dataclass
class Catalog:
    providers: dict[str, Provider]
    models: list[ModelSpec]
    policy: RoutingPolicy = field(default_factory=RoutingPolicy)

    def get(self, model_id: str) -> ModelSpec | None:
        return next((m for m in self.models if m.id == model_id), None)

    @classmethod
    def load(cls, path: str | Path | None = None) -> Catalog:
        path = Path(path or os.environ.get("COSTWISE_MODELS", DEFAULT_CONFIG))
        raw = yaml.safe_load(path.read_text())
        providers = {name: Provider(name=name, **cfg) for name, cfg in (raw.get("providers") or {}).items()}
        models = [ModelSpec(**m) for m in raw["models"]]
        for m in models:
            if m.provider not in providers:
                raise ValueError(f"model {m.id!r} references unknown provider {m.provider!r}")
        policy = RoutingPolicy(**(raw.get("routing") or {}))
        return cls(providers=providers, models=models, policy=policy)
