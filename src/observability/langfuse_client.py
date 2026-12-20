"""Langfuse cloud tracer wrapper with guaranteed silent no-op degradation."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from src.config import Settings

logger = logging.getLogger(__name__)


class _NoOpSpan:
    """Fallback span when Langfuse is disabled, unconfigured, or unreachable."""

    def update(self, **kwargs: Any) -> None:
        return None


class ObservabilityTracer:
    """Best-effort Langfuse tracer that never breaks online RAG requests."""

    def __init__(self, settings: Settings) -> None:
        self.enabled = False
        self._client: Any = None

        pub = settings.langfuse_public_key.get_secret_value().strip()
        sec = settings.langfuse_secret_key.get_secret_value().strip()
        if not (settings.langfuse_enabled and pub and sec):
            return

        try:
            from langfuse import Langfuse

            self._client = Langfuse(
                public_key=pub,
                secret_key=sec,
                host=settings.langfuse_host,
            )
            self.enabled = True
        except Exception as exc:
            logger.warning("Langfuse initialization failed; silently degraded to no-op: %s", exc)
            self._client = None
            self.enabled = False

    @contextmanager
    def trace_span(self, name: str, metadata: dict[str, Any] | None = None) -> Iterator[Any]:
        """Wrap an operation in a Langfuse span if enabled, else yield a no-op handle."""
        if not self.enabled or self._client is None:
            yield _NoOpSpan()
            return

        span_cm = None
        try:
            if hasattr(self._client, "start_as_current_span"):
                span_cm = self._client.start_as_current_span(name=name, metadata=metadata or {})
                span = span_cm.__enter__()
            elif hasattr(self._client, "trace"):
                span = self._client.trace(name=name, metadata=metadata or {})
            else:
                span = _NoOpSpan()
        except Exception as exc:
            logger.debug("Langfuse span start ignored (%s): %s", name, exc)
            yield _NoOpSpan()
            return

        try:
            yield span
        finally:
            try:
                if span_cm is not None:
                    span_cm.__exit__(None, None, None)
            except Exception as exc:
                logger.debug("Langfuse span exit ignored (%s): %s", name, exc)

    def flush(self) -> None:
        if self.enabled and self._client is not None and hasattr(self._client, "flush"):
            try:
                self._client.flush()
            except Exception as exc:
                logger.debug("Langfuse flush ignored: %s", exc)
