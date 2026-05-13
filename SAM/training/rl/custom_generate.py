"""Custom generation hook for consult-focused RL."""

from __future__ import annotations

import copy
import os

from slime.rollout.sglang_rollout import GenerateState, generate as default_generate

from consult_utils import DEFAULT_PREVIOUS_SUMMARY, build_consult_prompt_messages, validate_qwen35_message_sequence


def _should_rebuild_prompt() -> bool:
    value = os.environ.get("CONSULT_RL_GENERATE_FROM_METADATA", "0").strip().lower()
    return value in {"1", "true", "yes", "y"}


def _maybe_materialize_prompt(args, sample) -> None:
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}

    if not _should_rebuild_prompt() and sample.prompt:
        if isinstance(sample.prompt, list):
            validate_qwen35_message_sequence(sample.prompt, allow_tool=False, context="custom_generate.sample.prompt")
            tokenizer = GenerateState(args).tokenizer
            sample.prompt = tokenizer.apply_chat_template(
                sample.prompt,
                tokenize=False,
                add_generation_prompt=True,
            )
        return

    goal = metadata.get("goal")
    page_content = metadata.get("current_page_content")
    if not goal or page_content is None:
        if sample.prompt:
            return
        raise ValueError(
            "Consult RL sample is missing prompt text and also missing `goal` / `current_page_content` in metadata."
        )

    previous_summary = metadata.get("previous_summary") or DEFAULT_PREVIOUS_SUMMARY
    messages = build_consult_prompt_messages(
        goal=str(goal),
        previous_summary=str(previous_summary),
        page_content=str(page_content),
    )
    validate_qwen35_message_sequence(messages, allow_tool=False, context="custom_generate.materialized_messages")
    tokenizer = GenerateState(args).tokenizer
    sample.prompt = tokenizer.apply_chat_template(
        copy.deepcopy(messages),
        tokenize=False,
        add_generation_prompt=True,
    )


async def generate(args, sample, sampling_params, evaluation=False):
    _maybe_materialize_prompt(args, sample)
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    metadata["custom_generate_active"] = 1
    metadata["consult_generate_mode"] = "prompt_materialized"
    sample.metadata = metadata
    return await default_generate(args, sample, sampling_params)
