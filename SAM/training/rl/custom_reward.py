"""Custom reward entry for consult-focused slime RL training.

Usage:
    --custom-rm-path custom_reward.custom_reward

Reward modes:
1. `verifier_qa`:
   Call a strong answer model on `(question, generated consult summary)` and
   compare the predicted answer against the gold answer.
2. `direct_answer_match`:
   Directly compare the model output itself against the gold answer.

Environment variables used by `verifier_qa`:
- `CONSULT_RL_VERIFIER_MODEL`
- `CONSULT_RL_VERIFIER_API_KEY`
- `CONSULT_RL_VERIFIER_BASE_URL` (optional)
- `CONSULT_RL_VERIFIER_MAX_TOKENS` (optional, default 256)
- `CONSULT_RL_VERIFIER_TEMPERATURE` (optional, default 0.0)
- `CONSULT_RL_VERIFIER_CONCURRENCY` (optional, default 32)
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

try:
    from openai import AsyncOpenAI
except ImportError:
    AsyncOpenAI = None

from slime.utils.types import Sample

from consult_utils import (
    answers_match,
    build_answerer_messages,
    extract_final_answer_from_response,
    parse_response_text,
    strip_thinking,
)


class AsyncVerifier:
    def __init__(self) -> None:
        if AsyncOpenAI is None:
            raise ImportError("The `openai` package is required for `CONSULT_RL_REWARD_MODE=verifier_qa`.")

        self.model = os.environ.get("CONSULT_RL_VERIFIER_MODEL", "").strip()
        self.api_key = os.environ.get("CONSULT_RL_VERIFIER_API_KEY", "").strip()
        self.base_url = os.environ.get("CONSULT_RL_VERIFIER_BASE_URL", "").strip()
        self.max_tokens = int(os.environ.get("CONSULT_RL_VERIFIER_MAX_TOKENS", "256"))
        self.temperature = float(os.environ.get("CONSULT_RL_VERIFIER_TEMPERATURE", "0.0"))
        self.concurrency = max(1, int(os.environ.get("CONSULT_RL_VERIFIER_CONCURRENCY", "32")))

        if not self.model:
            raise ValueError("CONSULT_RL_VERIFIER_MODEL is required when CONSULT_RL_REWARD_MODE=verifier_qa.")
        if not self.api_key:
            raise ValueError("CONSULT_RL_VERIFIER_API_KEY is required when CONSULT_RL_REWARD_MODE=verifier_qa.")

        kwargs: dict[str, Any] = {"api_key": self.api_key}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        self.client = AsyncOpenAI(**kwargs)
        self.semaphore = asyncio.Semaphore(self.concurrency)

    async def answer(self, question: str, consult_summary: str) -> str:
        async with self.semaphore:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=build_answerer_messages(question=question, consult_summary=consult_summary),
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        return parse_response_text(response)


_VERIFIER: AsyncVerifier | None = None


def _reward_mode() -> str:
    return os.environ.get("CONSULT_RL_REWARD_MODE", "verifier_qa").strip().lower()


def _get_verifier() -> AsyncVerifier:
    global _VERIFIER
    if _VERIFIER is None:
        _VERIFIER = AsyncVerifier()
    return _VERIFIER


async def _score_single(sample: Sample) -> float:
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    gold_answer = sample.label or metadata.get("gold_answer") or metadata.get("answer")
    question = metadata.get("question")
    consult_summary = strip_thinking(sample.response or "").strip()

    if not gold_answer or not consult_summary:
        metadata["reward_match_type"] = "missing_input"
        metadata["reward_predicted_answer"] = None
        sample.metadata = metadata
        return 0.0

    mode = _reward_mode()
    if mode in {"direct_answer_match", "answer_match"}:
        verifier_raw = consult_summary
        predicted_answer = extract_final_answer_from_response(consult_summary)
        verifier_model = "direct_answer_match"
    elif mode == "verifier_qa":
        if not question:
            metadata["reward_match_type"] = "missing_question"
            metadata["reward_predicted_answer"] = None
            sample.metadata = metadata
            return 0.0
        verifier = _get_verifier()
        verifier_raw = await verifier.answer(str(question), consult_summary)
        predicted_answer = extract_final_answer_from_response(verifier_raw)
        verifier_model = verifier.model
    else:
        raise ValueError(f"Unsupported CONSULT_RL_REWARD_MODE: {mode}")

    matched, match_type = answers_match(gold_answer, predicted_answer)
    metadata["reward_mode"] = mode
    metadata["reward_verifier_model"] = verifier_model
    metadata["reward_match_type"] = match_type
    metadata["reward_predicted_answer"] = predicted_answer
    metadata["reward_verifier_raw_response"] = verifier_raw[:2048]
    sample.metadata = metadata
    return 1.0 if matched else 0.0


async def custom_reward(args, sample_or_samples, **kwargs):
    if isinstance(sample_or_samples, list):
        return await asyncio.gather(*[_score_single(sample) for sample in sample_or_samples])
    return await _score_single(sample_or_samples)
