"""Deterministic task router for mapping prompts to configured models."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Pattern, Tuple

from sovereign_workbench.models.config import ModelsConfig


@dataclass(frozen=True)
class RoutingDecision:
    """Result of routing a prompt to a target model."""

    task_type: str
    model_name: str
    reason: str


_CODE_PATTERNS: Tuple[Tuple[str, Pattern[str]], ...] = (
    ("code fence", re.compile(r"```")),
    ("python", re.compile(r"\bpython\b", re.IGNORECASE)),
    ("sql", re.compile(r"\bsql\b", re.IGNORECASE)),
    ("debug/debugging", re.compile(r"\bdebug(?:ging)?\b", re.IGNORECASE)),
    ("traceback/exception", re.compile(r"\b(?:traceback|stack\s+trace|exception)\b", re.IGNORECASE)),
    ("function/method", re.compile(r"\b(?:function|method|def|class)\b", re.IGNORECASE)),
    ("script", re.compile(r"\bscript(?:ing)?\b", re.IGNORECASE)),
    ("code/refactor", re.compile(r"\b(?:code|coding|refactor|bug|pytest|unit\s+test|regex)\b", re.IGNORECASE)),
)

_DOCUMENT_PATTERNS: Tuple[Tuple[str, Pattern[str]], ...] = (
    ("summarize/summary", re.compile(r"\b(?:summarize|summary|summarise)\b", re.IGNORECASE)),
    ("approval note", re.compile(r"\bapproval\s+note\b", re.IGNORECASE)),
    ("report", re.compile(r"\breport\b", re.IGNORECASE)),
    ("SOP", re.compile(r"\bsop\b", re.IGNORECASE)),
    ("PDF", re.compile(r"\bpdf\b", re.IGNORECASE)),
    ("inspection", re.compile(r"\binspection\b", re.IGNORECASE)),
    ("document/memo/policy", re.compile(r"\b(?:document|memo|policy|manual|audit|compliance)\b", re.IGNORECASE)),
)


class TaskRouter:
    """Deterministic prompt router backed by ModelsConfig."""

    def __init__(self, config: ModelsConfig) -> None:
        self._config = config

    def route(self, prompt: str, task_hint: Optional[str] = None) -> RoutingDecision:
        """Route a prompt (or explicit task_hint) to a configured model."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string.")

        if task_hint is not None:
            if task_hint not in self._config.task_routing:
                raise ValueError(
                    f"Unknown task_hint '{task_hint}'. "
                    f"Available tasks: {sorted(self._config.task_routing.keys())}"
                )
            return RoutingDecision(
                task_type=task_hint,
                model_name=self._config.task_routing[task_hint],
                reason="explicit task_hint",
            )

        task_type, reason = self._classify_prompt(prompt)
        resolved_type, model_name = self._resolve_model(task_type)
        if resolved_type != task_type:
            reason = f"{reason}; fell back to '{resolved_type}' model"

        return RoutingDecision(
            task_type=resolved_type,
            model_name=model_name,
            reason=reason,
        )

    @staticmethod
    def _classify_prompt(prompt: str) -> Tuple[str, str]:
        code_matches: List[str] = [
            label for label, pattern in _CODE_PATTERNS if pattern.search(prompt)
        ]
        doc_matches: List[str] = [
            label for label, pattern in _DOCUMENT_PATTERNS if pattern.search(prompt)
        ]

        if code_matches and len(code_matches) >= len(doc_matches):
            return "code", f"matched code indicators: {', '.join(code_matches)}"

        if doc_matches:
            return "document", f"matched document indicators: {', '.join(doc_matches)}"

        return "general", "defaulted to general (no code or document indicators matched)"

    def _resolve_model(self, task_type: str) -> Tuple[str, str]:
        routing = self._config.task_routing
        if task_type in routing:
            return task_type, routing[task_type]

        if "general" in routing:
            return "general", routing["general"]

        if routing:
            fallback_task = next(iter(routing))
            return fallback_task, routing[fallback_task]

        if self._config.models:
            first_model = next(iter(self._config.models))
            return "general", first_model

        raise ValueError("No models or task_routing entries are configured.")
