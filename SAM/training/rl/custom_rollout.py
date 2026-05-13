"""Fixed-reasoner + tree-backed memory-only rollout for training the memory model."""

from __future__ import annotations

import copy
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import requests

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

from slime.rollout.base_types import RolloutFnEvalOutput, RolloutFnTrainOutput
from slime.utils.data import Dataset
from slime.utils.mask_utils import MultiTurnLossMaskGenerator
from slime.utils.processing_utils import load_processor, load_tokenizer
from slime.utils.types import Sample

from consult_utils import (
    CONSULT_INCREMENTAL_USER_TEMPLATE,
    CONSULT_SYSTEM,
    DEFAULT_PREVIOUS_SUMMARY,
    normalize_whitespace,
    parse_response_text,
    parse_summary,
    validate_qwen35_message_sequence,
)
from reasoning_env import (
    MEMORY_TOOL_OPENAI_SPEC,
    build_answer_judge_messages,
    build_reasoner_system_prompt,
    build_reasoner_user_message,
    build_tool_response_message,
    parse_pages_argument,
    parse_reasoner_response_message,
)


DEFAULT_PLACEHOLDER_ASSISTANT = "[NO_VALID_MEMORY_GENERATION]"
DERIVED_SAMPLE_ID_STRIDE = 1_000_000_000
DERIVED_ACTION_ID_STRIDE = 10_000


def _int_env(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or not str(value).strip():
        return default
    return int(value)


def _float_env(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or not str(value).strip():
        return default
    return float(value)


@dataclass(frozen=True)
class ReasonerConfig:
    model: str
    base_url: str
    api_key: str
    temperature: float
    max_tokens: int
    max_steps: int
    max_pages_per_call: int
    page_chunk_tokens: int
    max_tool_calls_per_turn: int
    env_workers: int
    train_branch_factor: int
    eval_branch_factor: int
    branching_depth: int


@dataclass
class EpisodeStats:
    reasoner_memory_requests: int = 0
    memory_action_samples: int = 0
    memory_consult_steps: int = 0
    malformed_tool_turns: int = 0
    multi_tool_call_turns: int = 0
    dropped_tool_calls_total: int = 0
    tree_context_count: int = 0
    tree_terminal_count: int = 0
    max_memory_depth: int = 0
    non_generation_time_s: float = 0.0


@dataclass
class EpisodeBuilder:
    args: Any
    state: "RolloutState"
    root_sample: Sample
    question: str
    gold_answer: str
    memory_pages: List[Dict[str, Any]]
    evaluation: bool
    stats: EpisodeStats = field(default_factory=EpisodeStats)
    next_action_id: int = 1
    next_context_id: int = 1

    def allocate_action_id(self) -> int:
        action_id = self.next_action_id
        self.next_action_id += 1
        return action_id

    def allocate_context_id(self) -> int:
        context_id = self.next_context_id
        self.next_context_id += 1
        return context_id


@dataclass
class ContextBoundary:
    context_id: int
    memory_call_depth: int
    step_index: int
    requested_pages: List[int]
    goal: str
    tool_call_id: str
    raw_reasoner: str
    finish_reason: Any
    reasoner_messages: List[Dict[str, Any]]
    reasoning_trace: List[Dict[str, Any]]


@dataclass
class ExpandResult:
    value: float
    samples: List[Sample]
    terminal_reward_sum: float
    terminal_count: int
    debug_node: Dict[str, Any]


@dataclass
class PendingAction:
    action_id: int
    branch_index: int
    context_id: int
    memory_call_depth: int
    step_index: int
    requested_pages: List[int]
    selected_pages: List[int]
    goal: str
    consult_steps: int
    page_chunk_trace: List[Dict[str, Any]]
    memory_transcript_messages: List[Dict[str, Any]]
    memory_training_steps: List[Dict[str, Any]]
    tool_result: str
    policy_invoked: bool
    reasoner_prefix_trajectory: List[Dict[str, Any]]
    reasoning_trace_prefix: List[Dict[str, Any]]
    child_result: ExpandResult


class RolloutState:
    def __init__(self, args) -> None:
        self.args = args
        self.tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
        self.processor = load_processor(args.hf_checkpoint, trust_remote_code=True)
        self.mask_generator = MultiTurnLossMaskGenerator(self.tokenizer, tokenizer_type=args.loss_mask_type)
        self.reasoner_system_prompt = build_reasoner_system_prompt()
        self.reasoner_cfg = self._load_reasoner_config()
        self._thread_local = threading.local()

    @staticmethod
    def _load_reasoner_config() -> ReasonerConfig:
        model = os.environ.get("CONSULT_RL_REASONER_MODEL", "").strip()
        base_url = os.environ.get("CONSULT_RL_REASONER_BASE_URL", "").strip()
        api_key = os.environ.get("CONSULT_RL_REASONER_API_KEY", "").strip()
        if not model:
            raise ValueError("CONSULT_RL_REASONER_MODEL is required for the memory-only RL environment.")
        if not base_url:
            raise ValueError("CONSULT_RL_REASONER_BASE_URL is required for the memory-only RL environment.")
        if not api_key:
            raise ValueError("CONSULT_RL_REASONER_API_KEY is required for the memory-only RL environment.")
        return ReasonerConfig(
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=_float_env("CONSULT_RL_REASONER_TEMPERATURE", 0.0),
            max_tokens=_int_env("CONSULT_RL_REASONER_MAX_TOKENS", 4096),
            max_steps=_int_env("CONSULT_RL_REASONER_MAX_STEPS", 12),
            max_pages_per_call=max(1, _int_env("CONSULT_RL_MAX_PAGES_PER_MEMORY_CALL", 1)),
            page_chunk_tokens=_int_env("CONSULT_RL_PAGE_CHUNK_TOKENS", 32768),
            max_tool_calls_per_turn=max(1, _int_env("CONSULT_RL_MAX_TOOL_CALLS_PER_TURN", 1)),
            env_workers=_int_env("CONSULT_RL_ENV_WORKERS", 8),
            train_branch_factor=max(1, _int_env("CONSULT_RL_TRAIN_BRANCH_FACTOR", 2)),
            eval_branch_factor=max(1, _int_env("CONSULT_RL_EVAL_BRANCH_FACTOR", 1)),
            branching_depth=max(0, _int_env("CONSULT_RL_BRANCHING_DEPTH", 3)),
        )

    def get_reasoner_client(self) -> OpenAI:
        if OpenAI is None:
            raise ImportError("The `openai` package is required for the fixed reasoning model environment.")
        client = getattr(self._thread_local, "reasoner_client", None)
        if client is None:
            client = OpenAI(
                api_key=self.reasoner_cfg.api_key,
                base_url=self.reasoner_cfg.base_url,
                timeout=None,
            )
            self._thread_local.reasoner_client = client
        return client


STATE: RolloutState | None = None


def _get_state(args) -> RolloutState:
    global STATE
    if STATE is None:
        STATE = RolloutState(args)
    return STATE


def _sampling_params(args, evaluation: bool) -> Dict[str, Any]:
    temperature = args.eval_temperature if evaluation and args.eval_temperature is not None else args.rollout_temperature
    top_p = args.eval_top_p if evaluation and args.eval_top_p is not None else args.rollout_top_p
    top_k = args.eval_top_k if evaluation and args.eval_top_k is not None else args.rollout_top_k
    max_new_tokens = (
        args.eval_max_response_len if evaluation and args.eval_max_response_len is not None else args.rollout_max_response_len
    )
    return {
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "max_new_tokens": max_new_tokens,
        "stop": args.rollout_stop,
        "stop_token_ids": args.rollout_stop_token_ids,
        "skip_special_tokens": args.rollout_skip_special_tokens,
        "no_stop_trim": True,
        "spaces_between_special_tokens": False,
    }


def _policy_generate(args, state: RolloutState, messages: List[Dict[str, str]], evaluation: bool) -> str:
    validate_qwen35_message_sequence(messages, allow_tool=False, context="policy_generate.messages")
    prompt_text = state.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt_ids = state.tokenizer.encode(prompt_text, add_special_tokens=False)
    payload = {
        "input_ids": prompt_ids,
        "sampling_params": _sampling_params(args, evaluation=evaluation),
        "return_logprob": False,
    }
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    response = requests.post(url, json=payload, timeout=None)
    response.raise_for_status()
    data = response.json()
    return str(data.get("text") or "")


def _reasoner_generate(state: RolloutState, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    client = state.get_reasoner_client()
    request_messages = [
        {"role": "system", "content": state.reasoner_system_prompt},
        *messages,
    ]
    validate_qwen35_message_sequence(request_messages, allow_tool=True, context="reasoner_api.messages")
    completion = client.chat.completions.create(
        model=state.reasoner_cfg.model,
        messages=request_messages,
        tools=[MEMORY_TOOL_OPENAI_SPEC],
        tool_choice="auto",
        temperature=state.reasoner_cfg.temperature,
        max_tokens=state.reasoner_cfg.max_tokens,
    )
    choice = completion.choices[0]
    message = getattr(choice, "message", None)
    if message is None and isinstance(choice, dict):
        message = choice.get("message")
    parsed = parse_reasoner_response_message(message)
    parsed["finish_reason"] = getattr(choice, "finish_reason", None) if not isinstance(choice, dict) else choice.get("finish_reason")
    return parsed


def _judge_answer_with_reasoner(
    state: RolloutState,
    *,
    question: str,
    gold_answer: str,
    model_answer: str,
) -> tuple[bool, str]:
    client = state.get_reasoner_client()
    completion = client.chat.completions.create(
        model=state.reasoner_cfg.model,
        messages=build_answer_judge_messages(question, gold_answer, model_answer),
        temperature=0.0,
        max_tokens=4096,
    )
    judge_text = normalize_whitespace(parse_response_text(completion)).upper()
    if judge_text.startswith("CORRECT"):
        return True, judge_text
    if judge_text.startswith("INCORRECT"):
        return False, judge_text
    raise ValueError(f"Unexpected judge output: {judge_text or '[EMPTY]'}")


def _placeholder_messages(error_text: str) -> List[Dict[str, Any]]:
    return [
        {"role": "system", "content": CONSULT_SYSTEM, "step_loss_mask": 0},
        {"role": "user", "content": error_text, "step_loss_mask": 0},
        {"role": "assistant", "content": DEFAULT_PLACEHOLDER_ASSISTANT, "step_loss_mask": 0},
    ]


def _finalize_sample(
    sample: Sample,
    *,
    state: RolloutState,
    memory_messages: List[Dict[str, Any]],
    reward: float,
    remove_sample: bool,
    metadata_updates: Dict[str, Any],
    derived_sample_index: int | None = None,
    derived_group_index: int | None = None,
) -> Sample:
    sample = copy.deepcopy(sample)
    if derived_sample_index is not None:
        sample.index = derived_sample_index
    if derived_group_index is not None:
        sample.group_index = derived_group_index

    validate_qwen35_message_sequence(memory_messages, allow_tool=False, context="memory_training.messages")
    token_ids, loss_mask = state.mask_generator.get_loss_mask(memory_messages, tools=None)
    response_length = state.mask_generator.get_response_lengths([loss_mask])[0]

    sample.prompt = memory_messages
    sample.tokens = token_ids
    sample.response_length = response_length
    sample.loss_mask = loss_mask[-response_length:] if response_length > 0 else []
    sample.reward = reward
    sample.remove_sample = remove_sample
    sample.status = Sample.Status.COMPLETED
    sample.non_generation_time = float(metadata_updates.get("non_generation_time_s") or 0.0)

    assistant_texts = [str(msg.get("content") or "") for msg in memory_messages if msg.get("role") == "assistant"]
    sample.response = "\n\n".join(assistant_texts).strip()

    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    metadata.update(metadata_updates)
    metadata["memory_training_total_tokens"] = len(token_ids)
    metadata["memory_training_response_tokens"] = response_length
    sample.metadata = metadata
    return sample


def _derive_sample_ids(sample: Sample, action_id: int, context_id: int) -> tuple[int | None, int | None]:
    sample_index = sample.index
    group_index = sample.group_index

    derived_sample_index = (
        None if sample_index is None else sample_index * DERIVED_SAMPLE_ID_STRIDE + action_id * DERIVED_ACTION_ID_STRIDE
    )
    derived_group_index = None if group_index is None else group_index * DERIVED_SAMPLE_ID_STRIDE + context_id
    return derived_sample_index, derived_group_index


def _derive_chunk_step_sample_index(base_index: int | None, step_index: int) -> int | None:
    if base_index is None:
        return None
    return base_index + step_index


def _ordered_selected_pages(memory_pages: List[Dict[str, Any]], requested_pages: List[int], max_pages: int) -> List[Dict[str, Any]]:
    lookup = {int(page.get("page_num") or 0): page for page in memory_pages}
    selected: List[Dict[str, Any]] = []
    for page_num in requested_pages:
        if len(selected) >= max_pages:
            break
        page = lookup.get(int(page_num))
        if page is not None:
            selected.append(page)
    return selected


def _split_page_into_chunks(state: RolloutState, page: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw_content = str(page.get("raw_content") or "").strip()
    if not raw_content:
        raw_content = "[Empty page]"

    token_ids = state.tokenizer.encode(raw_content, add_special_tokens=False)
    page_num = int(page.get("page_num") or 0)
    max_chunk_tokens = int(state.reasoner_cfg.page_chunk_tokens)

    if max_chunk_tokens <= 0 or len(token_ids) <= max_chunk_tokens:
        return [
            {
                "page_num": page_num,
                "chunk_index": 1,
                "chunk_count": 1,
                "chunk_token_count": len(token_ids),
                "raw_content": raw_content,
            }
        ]

    chunks: List[Dict[str, Any]] = []
    total_chunks = (len(token_ids) + max_chunk_tokens - 1) // max_chunk_tokens
    for chunk_index in range(total_chunks):
        start = chunk_index * max_chunk_tokens
        end = min(len(token_ids), start + max_chunk_tokens)
        chunk_ids = token_ids[start:end]
        chunk_text = state.tokenizer.decode(chunk_ids, skip_special_tokens=False).strip() or "[Empty page chunk]"
        chunk_header = f"[Original memory page {page_num}, chunk {chunk_index + 1}/{total_chunks}]\n"
        chunks.append(
            {
                "page_num": page_num,
                "chunk_index": chunk_index + 1,
                "chunk_count": total_chunks,
                "chunk_token_count": len(chunk_ids),
                "raw_content": chunk_header + chunk_text,
            }
        )
    return chunks


def _run_memory_tool_call(
    args,
    state: RolloutState,
    *,
    memory_pages: List[Dict[str, Any]],
    requested_pages: List[int],
    goal: str,
    evaluation: bool,
) -> tuple[str, int, List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[int], bool]:
    selected_pages = _ordered_selected_pages(
        memory_pages,
        requested_pages=requested_pages,
        max_pages=state.reasoner_cfg.max_pages_per_call,
    )
    if not selected_pages:
        available = [int(page.get("page_num") or 0) for page in memory_pages if int(page.get("page_num") or 0) > 0]
        tool_result = f"[Memory] None of the requested pages found. Available pages: {available}"
        return tool_result, 0, [], _placeholder_messages(tool_result), [], [], False

    previous_summary = DEFAULT_PREVIOUS_SUMMARY
    consult_steps = 0
    chunk_trace: List[Dict[str, Any]] = []
    memory_transcript_messages: List[Dict[str, Any]] = [{"role": "system", "content": CONSULT_SYSTEM, "step_loss_mask": 0}]
    memory_training_steps: List[Dict[str, Any]] = []
    selected_page_nums = [int(page.get("page_num") or 0) for page in selected_pages]

    for page in selected_pages:
        page_chunks = _split_page_into_chunks(state, page)
        for page_chunk in page_chunks:
            user_content = CONSULT_INCREMENTAL_USER_TEMPLATE.format(
                goal=(goal or "").strip(),
                previous_summary=(previous_summary or DEFAULT_PREVIOUS_SUMMARY).strip(),
                page_content=(page_chunk.get("raw_content") or "[Empty page]").strip(),
            )
            step_messages = [
                {"role": "system", "content": CONSULT_SYSTEM},
                {"role": "user", "content": user_content},
            ]
            raw_response = _policy_generate(args, state, step_messages, evaluation=evaluation)
            parsed_summary = parse_summary(raw_response)

            memory_transcript_messages.append({"role": "user", "content": user_content, "step_loss_mask": 0})
            memory_transcript_messages.append({"role": "assistant", "content": raw_response, "step_loss_mask": 1})

            memory_training_steps.append(
                {
                    "messages": [
                        {"role": "system", "content": CONSULT_SYSTEM, "step_loss_mask": 0},
                        {"role": "user", "content": user_content, "step_loss_mask": 0},
                        {"role": "assistant", "content": raw_response, "step_loss_mask": 1},
                    ],
                    "page_num": int(page_chunk.get("page_num") or 0),
                    "chunk_index": int(page_chunk.get("chunk_index") or 1),
                    "chunk_count": int(page_chunk.get("chunk_count") or 1),
                    "chunk_token_count": int(page_chunk.get("chunk_token_count") or 0),
                    "consult_step_index": consult_steps + 1,
                }
            )

            previous_summary = parsed_summary
            consult_steps += 1
            chunk_trace.append(
                {
                    "page_num": int(page_chunk.get("page_num") or 0),
                    "chunk_index": int(page_chunk.get("chunk_index") or 1),
                    "chunk_count": int(page_chunk.get("chunk_count") or 1),
                    "chunk_token_count": int(page_chunk.get("chunk_token_count") or 0),
                }
            )

    return previous_summary, consult_steps, chunk_trace, memory_transcript_messages, memory_training_steps, selected_page_nums, True


def _build_reasoner_messages(question: str, memory_pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [{"role": "user", "content": build_reasoner_user_message(question, memory_pages)}]


def _build_episode_local_metadata(builder: EpisodeBuilder) -> Dict[str, Any]:
    return {
        "rl_env": "fixed_reasoner_memory_tree",
        "source_episode_sample_index": builder.root_sample.index,
        "source_episode_group_index": builder.root_sample.group_index,
    }


def _branch_factor_for_depth(builder: EpisodeBuilder, memory_call_depth: int) -> int:
    cfg = builder.state.reasoner_cfg
    branch_factor = cfg.eval_branch_factor if builder.evaluation else cfg.train_branch_factor
    if not builder.evaluation and memory_call_depth > cfg.branching_depth:
        return 1
    return max(1, branch_factor)


def _make_terminal_result(
    builder: EpisodeBuilder,
    *,
    reasoner_messages: List[Dict[str, Any]],
    reasoning_trace: List[Dict[str, Any]],
    final_reasoner_text: str,
    final_answer: str,
    terminated_by: str,
) -> ExpandResult:
    matched = False
    judge_raw = ""
    judge_error = ""
    answer_match_type = "no_final_answer"
    reward = 0.0

    final_answer = (final_answer or "").strip()
    if final_answer:
        try:
            matched, judge_raw = _judge_answer_with_reasoner(
                builder.state,
                question=builder.question,
                gold_answer=str(builder.gold_answer),
                model_answer=final_answer,
            )
            answer_match_type = "reasoner_judge"
            reward = 1.0 if matched else 0.0
        except Exception as exc:
            judge_error = str(exc)
            answer_match_type = "reasoner_judge_error"
            reward = 0.0

    builder.stats.tree_terminal_count += 1
    debug_node = {
        "node_type": "terminal",
        "reward": float(reward),
        "episode_correct": bool(matched),
        "answer_match_type": answer_match_type,
        "reasoner_final_raw": final_reasoner_text[:2048],
        "reasoner_final_answer": final_answer,
        "reasoner_judge_raw": judge_raw,
        "reasoner_judge_error": judge_error,
        "terminated_by": terminated_by,
        "reasoning_trace": copy.deepcopy(reasoning_trace),
        "reasoner_full_trajectory": copy.deepcopy(
            [{"role": "system", "content": builder.state.reasoner_system_prompt}, *reasoner_messages]
        ),
    }
    return ExpandResult(
        value=float(reward),
        samples=[],
        terminal_reward_sum=float(reward),
        terminal_count=1,
        debug_node=debug_node,
    )


def _run_reasoner_until_boundary(
    builder: EpisodeBuilder,
    *,
    reasoner_messages: List[Dict[str, Any]],
    reasoning_trace: List[Dict[str, Any]],
    next_step_index: int,
    context_id: int,
    memory_call_depth: int,
) -> tuple[Optional[ContextBoundary], Optional[ExpandResult]]:
    messages = copy.deepcopy(reasoner_messages)
    trace = copy.deepcopy(reasoning_trace)
    last_reasoner_text = ""

    for step_idx in range(next_step_index, builder.state.reasoner_cfg.max_steps + 1):
        reasoner_output = _reasoner_generate(builder.state, messages)
        raw_reasoner = str(reasoner_output.get("raw_content") or "")
        tool_calls = list(reasoner_output.get("tool_calls") or [])
        final_content = str(reasoner_output.get("final_content") or "")
        malformed_tool_call = bool(reasoner_output.get("malformed_tool_call"))
        assistant_message = copy.deepcopy(
            reasoner_output.get("assistant_message") or {"role": "assistant", "content": raw_reasoner}
        )
        last_reasoner_text = raw_reasoner

        if tool_calls:
            original_tool_call_count = len(tool_calls)
            tool_calls = tool_calls[: builder.state.reasoner_cfg.max_tool_calls_per_turn]
            dropped_tool_calls = max(0, original_tool_call_count - len(tool_calls))
            history_tool_calls = list((assistant_message.get("tool_calls") or [])[: len(tool_calls)])
            assistant_message["tool_calls"] = history_tool_calls
            if dropped_tool_calls > 0:
                builder.stats.multi_tool_call_turns += 1
                builder.stats.dropped_tool_calls_total += dropped_tool_calls
        else:
            dropped_tool_calls = 0

        messages.append(assistant_message)

        if malformed_tool_call:
            builder.stats.malformed_tool_turns += 1
            trace.append(
                {
                    "step_index": step_idx,
                    "event": "malformed_tool_call",
                    "raw_reasoner": raw_reasoner,
                    "finish_reason": reasoner_output.get("finish_reason"),
                }
            )
            fallback_call_id = f"call_malformed_{context_id}_{step_idx}"
            if "tool_calls" not in assistant_message:
                assistant_message["tool_calls"] = [
                    {
                        "id": fallback_call_id,
                        "type": "function",
                        "function": {"name": "memory", "arguments": "{\"pages\": [], \"goal\": \"\"}"},
                    }
                ]
                messages[-1] = assistant_message
            messages.append(
                build_tool_response_message(
                    "memory",
                    "[Format error] Your function call could not be parsed. Emit exactly one valid native function call if you need memory.",
                    tool_call_id=(assistant_message.get("tool_calls") or [{}])[0].get("id") or fallback_call_id,
                )
            )
            continue

        if tool_calls:
            tool_call = tool_calls[0]
            function = tool_call.get("function") or {}
            tool_name = str(function.get("name") or "").strip()
            arguments = function.get("arguments") or {}
            if not isinstance(arguments, dict):
                arguments = {}
            tool_call_id = str(tool_call.get("id") or f"call_{context_id}_{step_idx}")

            if tool_name != "memory":
                tool_result = f"[Memory] Error: unsupported tool `{tool_name}`."
                trace.append(
                    {
                        "step_index": step_idx,
                        "event": "unsupported_tool",
                        "tool_name": tool_name,
                        "tool_result": tool_result,
                        "raw_reasoner": raw_reasoner,
                    }
                )
                messages.append(build_tool_response_message(tool_name, tool_result, tool_call_id=tool_call_id))
                continue

            requested_pages = parse_pages_argument(arguments.get("pages"))
            goal = normalize_whitespace(arguments.get("goal"))
            builder.stats.reasoner_memory_requests += 1
            builder.stats.tree_context_count += 1
            trace.append(
                {
                    "step_index": step_idx,
                    "event": "memory_request",
                    "raw_reasoner": raw_reasoner,
                    "finish_reason": reasoner_output.get("finish_reason"),
                    "requested_pages": list(requested_pages),
                    "goal": goal,
                    "dropped_tool_calls": dropped_tool_calls,
                    "memory_call_depth": memory_call_depth,
                    "context_id": context_id,
                }
            )
            return (
                ContextBoundary(
                    context_id=context_id,
                    memory_call_depth=memory_call_depth,
                    step_index=step_idx,
                    requested_pages=list(requested_pages),
                    goal=goal,
                    tool_call_id=tool_call_id,
                    raw_reasoner=raw_reasoner,
                    finish_reason=reasoner_output.get("finish_reason"),
                    reasoner_messages=messages,
                    reasoning_trace=trace,
                ),
                None,
            )

        final_answer = final_content or raw_reasoner.strip()
        trace.append(
            {
                "step_index": step_idx,
                "event": "final_answer",
                "raw_reasoner": raw_reasoner,
                "finish_reason": reasoner_output.get("finish_reason"),
                "final_answer": final_answer,
            }
        )
        return None, _make_terminal_result(
            builder,
            reasoner_messages=messages,
            reasoning_trace=trace,
            final_reasoner_text=raw_reasoner,
            final_answer=final_answer,
            terminated_by="final_answer",
        )

    trace.append(
        {
            "step_index": builder.state.reasoner_cfg.max_steps,
            "event": "max_steps",
            "raw_reasoner": last_reasoner_text,
        }
    )
    return None, _make_terminal_result(
        builder,
        reasoner_messages=messages,
        reasoning_trace=trace,
        final_reasoner_text=last_reasoner_text,
        final_answer="",
        terminated_by="max_steps",
    )


def _expand_context(
    builder: EpisodeBuilder,
    *,
    reasoner_messages: List[Dict[str, Any]],
    reasoning_trace: List[Dict[str, Any]],
    next_step_index: int,
    memory_call_depth: int,
) -> ExpandResult:
    context_id = builder.allocate_context_id()
    boundary, terminal = _run_reasoner_until_boundary(
        builder,
        reasoner_messages=reasoner_messages,
        reasoning_trace=reasoning_trace,
        next_step_index=next_step_index,
        context_id=context_id,
        memory_call_depth=memory_call_depth,
    )
    if terminal is not None:
        return terminal
    assert boundary is not None

    branch_factor = _branch_factor_for_depth(builder, memory_call_depth)
    pending_actions: List[PendingAction] = []

    for branch_index in range(branch_factor):
        action_id = builder.allocate_action_id()
        builder.stats.memory_action_samples += 1
        builder.stats.max_memory_depth = max(builder.stats.max_memory_depth, memory_call_depth)

        (
            tool_result,
            consult_steps,
            page_chunk_trace,
            memory_transcript_messages,
            memory_training_steps,
            selected_pages,
            policy_invoked,
        ) = _run_memory_tool_call(
            builder.args,
            builder.state,
            memory_pages=builder.memory_pages,
            requested_pages=boundary.requested_pages,
            goal=boundary.goal,
            evaluation=builder.evaluation,
        )
        builder.stats.memory_consult_steps += consult_steps

        branch_messages = copy.deepcopy(boundary.reasoner_messages)
        branch_messages.append(build_tool_response_message("memory", tool_result, tool_call_id=boundary.tool_call_id))

        branch_trace = copy.deepcopy(boundary.reasoning_trace)
        branch_trace.append(
            {
                "step_index": boundary.step_index,
                "event": "memory_tool_result",
                "context_id": context_id,
                "action_id": action_id,
                "branch_index": branch_index,
                "requested_pages": list(boundary.requested_pages),
                "selected_pages": list(selected_pages),
                "goal": boundary.goal,
                "consult_steps": consult_steps,
                "page_chunk_trace": copy.deepcopy(page_chunk_trace),
                "tool_result_preview": tool_result[:1024],
                "policy_invoked": policy_invoked,
            }
        )

        child_result = _expand_context(
            builder,
            reasoner_messages=branch_messages,
            reasoning_trace=branch_trace,
            next_step_index=boundary.step_index + 1,
            memory_call_depth=memory_call_depth + 1,
        )

        pending_actions.append(
            PendingAction(
                action_id=action_id,
                branch_index=branch_index,
                context_id=context_id,
                memory_call_depth=memory_call_depth,
                step_index=boundary.step_index,
                requested_pages=list(boundary.requested_pages),
                selected_pages=list(selected_pages),
                goal=boundary.goal,
                consult_steps=consult_steps,
                page_chunk_trace=copy.deepcopy(page_chunk_trace),
                memory_transcript_messages=copy.deepcopy(memory_transcript_messages),
                memory_training_steps=copy.deepcopy(memory_training_steps),
                tool_result=tool_result,
                policy_invoked=policy_invoked,
                reasoner_prefix_trajectory=copy.deepcopy(branch_messages),
                reasoning_trace_prefix=copy.deepcopy(branch_trace),
                child_result=child_result,
            )
        )

    q_values = [pending.child_result.value for pending in pending_actions]
    context_value = sum(q_values) / len(q_values)

    finalized_samples: List[Sample] = []
    action_debug_nodes: List[Dict[str, Any]] = []

    for pending in pending_actions:
        q_value = float(pending.child_result.value)
        advantage = float(q_value - context_value)
        descendant_leaf_mean = (
            pending.child_result.terminal_reward_sum / pending.child_result.terminal_count
            if pending.child_result.terminal_count
            else 0.0
        )
        derived_sample_index, derived_group_index = _derive_sample_ids(
            builder.root_sample,
            pending.action_id,
            pending.context_id,
        )
        metadata_updates = {
            **_build_episode_local_metadata(builder),
            "memory_call_index": pending.action_id,
            "memory_call_step_index": pending.step_index,
            "memory_call_pages_requested": list(pending.requested_pages),
            "memory_call_pages_executed": list(pending.selected_pages),
            "memory_call_goal": pending.goal,
            "memory_call_consult_steps": int(pending.consult_steps),
            "memory_call_page_chunk_trace": copy.deepcopy(pending.page_chunk_trace),
            "tree_context_id": pending.context_id,
            "tree_memory_call_depth": pending.memory_call_depth,
            "tree_branch_index": pending.branch_index,
            "tree_sibling_count": len(pending_actions),
            "tree_sibling_q_values": [float(value) for value in q_values],
            "tree_q_value": q_value,
            "tree_context_value": float(context_value),
            "tree_advantage": advantage,
            "tree_descendant_leaf_count": int(pending.child_result.terminal_count),
            "tree_descendant_leaf_reward_mean": float(descendant_leaf_mean),
            "reasoner_prefix_trajectory": copy.deepcopy(
                [{"role": "system", "content": builder.state.reasoner_system_prompt}, *pending.reasoner_prefix_trajectory]
            ),
            "reasoner_prefix_trace": copy.deepcopy(pending.reasoning_trace_prefix),
        }
        if pending.child_result.debug_node.get("node_type") == "terminal":
            metadata_updates["reasoner_full_trajectory"] = copy.deepcopy(
                pending.child_result.debug_node.get("reasoner_full_trajectory") or []
            )
            metadata_updates["reasoner_terminal_summary"] = {
                "reward": float(pending.child_result.debug_node.get("reward") or 0.0),
                "final_answer": str(pending.child_result.debug_node.get("reasoner_final_answer") or ""),
                "terminated_by": str(pending.child_result.debug_node.get("terminated_by") or ""),
            }

        for training_step in pending.memory_training_steps:
            step_metadata_updates = {
                **metadata_updates,
                "memory_training_granularity": "chunk_step",
                "memory_training_consult_step_index": int(training_step.get("consult_step_index") or 0),
                "memory_training_page_num": int(training_step.get("page_num") or 0),
                "memory_training_chunk_index": int(training_step.get("chunk_index") or 1),
                "memory_training_chunk_count": int(training_step.get("chunk_count") or 1),
                "memory_training_chunk_token_count": int(training_step.get("chunk_token_count") or 0),
            }
            finalized_samples.append(
                _finalize_sample(
                    builder.root_sample,
                    state=builder.state,
                    memory_messages=copy.deepcopy(training_step.get("messages") or []),
                    reward=q_value,
                    remove_sample=not pending.policy_invoked,
                    metadata_updates=step_metadata_updates,
                    derived_sample_index=_derive_chunk_step_sample_index(
                        derived_sample_index,
                        int(training_step.get("consult_step_index") or 0),
                    ),
                    derived_group_index=derived_group_index,
                )
            )
        finalized_samples.extend(pending.child_result.samples)

        action_debug_nodes.append(
            {
                "node_type": "action",
                "action_id": pending.action_id,
                "branch_index": pending.branch_index,
                "selected_pages": list(pending.selected_pages),
                "goal": pending.goal,
                "consult_steps": int(pending.consult_steps),
                "page_chunk_trace": copy.deepcopy(pending.page_chunk_trace),
                "policy_invoked": bool(pending.policy_invoked),
                "tool_result": pending.tool_result,
                "memory_transcript_messages": copy.deepcopy(pending.memory_transcript_messages),
                "memory_training_step_count": len(pending.memory_training_steps),
                "q_value": q_value,
                "advantage": advantage,
                "child": copy.deepcopy(pending.child_result.debug_node),
            }
        )

    context_debug_node = {
        "node_type": "context",
        "context_id": context_id,
        "memory_call_depth": memory_call_depth,
        "step_index": boundary.step_index,
        "requested_pages": list(boundary.requested_pages),
        "goal": boundary.goal,
        "raw_reasoner": boundary.raw_reasoner,
        "finish_reason": boundary.finish_reason,
        "branch_factor": len(pending_actions),
        "value": float(context_value),
        "reasoning_trace_prefix": copy.deepcopy(boundary.reasoning_trace),
        "reasoner_prefix_trajectory": copy.deepcopy(
            [{"role": "system", "content": builder.state.reasoner_system_prompt}, *boundary.reasoner_messages]
        ),
        "actions": action_debug_nodes,
    }
    return ExpandResult(
        value=float(context_value),
        samples=finalized_samples,
        terminal_reward_sum=sum(pending.child_result.terminal_reward_sum for pending in pending_actions),
        terminal_count=sum(pending.child_result.terminal_count for pending in pending_actions),
        debug_node=context_debug_node,
    )


def _attach_episode_level_metadata(samples: List[Sample], builder: EpisodeBuilder, root_result: ExpandResult) -> None:
    terminal_reward_mean = (
        root_result.terminal_reward_sum / root_result.terminal_count if root_result.terminal_count else 0.0
    )
    shared_updates = {
        "episode_root_value": float(root_result.value),
        "episode_terminal_reward_mean": float(terminal_reward_mean),
        "episode_tree_context_count": int(builder.stats.tree_context_count),
        "episode_tree_action_count": int(builder.stats.memory_action_samples),
        "episode_tree_terminal_count": int(builder.stats.tree_terminal_count),
        "episode_leaf_count": int(root_result.terminal_count),
        "episode_reasoner_memory_request_count": int(builder.stats.reasoner_memory_requests),
        "episode_memory_consult_steps_total": int(builder.stats.memory_consult_steps),
        "episode_max_memory_depth": int(builder.stats.max_memory_depth),
        "malformed_tool_turns": int(builder.stats.malformed_tool_turns),
        "multi_tool_call_turns": int(builder.stats.multi_tool_call_turns),
        "dropped_tool_calls_total": int(builder.stats.dropped_tool_calls_total),
        "non_generation_time_s": float(builder.stats.non_generation_time_s),
    }
    for sample in samples:
        metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
        metadata.update(shared_updates)
        sample.metadata = metadata

    if not samples:
        return

    primary_sample = samples[0]
    primary_index = primary_sample.index
    primary_metadata = primary_sample.metadata if isinstance(primary_sample.metadata, dict) else {}
    primary_metadata["episode_tree_debug"] = copy.deepcopy(root_result.debug_node)
    primary_metadata["episode_tree_debug_primary"] = True
    primary_metadata["episode_tree_debug_primary_sample_index"] = primary_index
    primary_sample.metadata = primary_metadata

    for sample in samples[1:]:
        metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
        metadata["episode_tree_debug_primary"] = False
        metadata["episode_tree_debug_primary_sample_index"] = primary_index
        sample.metadata = metadata


def _build_placeholder_episode_sample(
    sample: Sample,
    *,
    state: RolloutState,
    reward: float,
    error_text: str,
    metadata_updates: Dict[str, Any],
) -> Sample:
    return _finalize_sample(
        sample,
        state=state,
        memory_messages=_placeholder_messages(error_text),
        reward=reward,
        remove_sample=True,
        metadata_updates=metadata_updates,
        derived_sample_index=sample.index,
        derived_group_index=sample.group_index,
    )


def _process_episode(args, sample: Sample, *, evaluation: bool) -> List[Sample]:
    state = _get_state(args)
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    question = str(metadata.get("question") or sample.prompt or "").strip()
    gold_answer = sample.label or metadata.get("gold_answer") or metadata.get("answer")
    memory_pages = copy.deepcopy(metadata.get("memory_pages") or [])

    start_time = time.time()
    if not question or not gold_answer or not memory_pages:
        non_generation_time_s = time.time() - start_time
        return [
            _build_placeholder_episode_sample(
                sample,
                state=state,
                reward=0.0,
                error_text="[Invalid episode] Missing question, answer, or memory_pages.",
                metadata_updates={
                    "rl_env": "fixed_reasoner_memory_tree",
                    "episode_root_value": 0.0,
                    "episode_terminal_reward_mean": 0.0,
                    "episode_tree_context_count": 0,
                    "episode_tree_action_count": 0,
                    "episode_tree_terminal_count": 0,
                    "episode_leaf_count": 0,
                    "episode_reasoner_memory_request_count": 0,
                    "episode_memory_consult_steps_total": 0,
                    "episode_max_memory_depth": 0,
                    "malformed_tool_turns": 0,
                    "multi_tool_call_turns": 0,
                    "dropped_tool_calls_total": 0,
                    "non_generation_time_s": non_generation_time_s,
                    "reasoner_error": "missing_question_answer_or_pages",
                },
            )
        ]

    builder = EpisodeBuilder(
        args=args,
        state=state,
        root_sample=sample,
        question=question,
        gold_answer=str(gold_answer),
        memory_pages=memory_pages,
        evaluation=evaluation,
    )

    try:
        root_result = _expand_context(
            builder,
            reasoner_messages=_build_reasoner_messages(question, memory_pages),
            reasoning_trace=[],
            next_step_index=1,
            memory_call_depth=1,
        )
    except Exception as exc:
        builder.stats.non_generation_time_s = time.time() - start_time
        return [
            _build_placeholder_episode_sample(
                sample,
                state=state,
                reward=0.0,
                error_text=f"[Episode error] {exc}",
                metadata_updates={
                    "rl_env": "fixed_reasoner_memory_tree",
                    "episode_root_value": 0.0,
                    "episode_terminal_reward_mean": 0.0,
                    "episode_tree_context_count": int(builder.stats.tree_context_count),
                    "episode_tree_action_count": int(builder.stats.memory_action_samples),
                    "episode_tree_terminal_count": int(builder.stats.tree_terminal_count),
                    "episode_leaf_count": 0,
                    "episode_reasoner_memory_request_count": int(builder.stats.reasoner_memory_requests),
                    "episode_memory_consult_steps_total": int(builder.stats.memory_consult_steps),
                    "episode_max_memory_depth": int(builder.stats.max_memory_depth),
                    "malformed_tool_turns": int(builder.stats.malformed_tool_turns),
                    "multi_tool_call_turns": int(builder.stats.multi_tool_call_turns),
                    "dropped_tool_calls_total": int(builder.stats.dropped_tool_calls_total),
                    "non_generation_time_s": float(builder.stats.non_generation_time_s),
                    "reasoner_error": str(exc),
                },
            )
        ]

    builder.stats.non_generation_time_s = time.time() - start_time
    finalized_samples = root_result.samples
    if not finalized_samples:
        placeholder = _build_placeholder_episode_sample(
            sample,
            state=state,
            reward=float(root_result.value),
            error_text="[No valid memory action sample was produced in this episode.]",
            metadata_updates={
                **_build_episode_local_metadata(builder),
                "tree_q_value": float(root_result.value),
                "tree_context_value": float(root_result.value),
                "tree_advantage": 0.0,
                "reasoner_full_trajectory": copy.deepcopy(
                    root_result.debug_node.get("reasoner_full_trajectory") or []
                ),
            },
        )
        finalized_samples = [placeholder]

    _attach_episode_level_metadata(finalized_samples, builder, root_result)
    return finalized_samples


def _process_groups(args, groups: List[List[Sample]], *, evaluation: bool) -> List[List[Sample]]:
    state = _get_state(args)
    episode_seeds = [group[0] for group in groups if group]
    if not episode_seeds:
        return []

    max_workers = max(1, min(state.reasoner_cfg.env_workers, len(episode_seeds)))
    results: Dict[int, List[Sample]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(_process_episode, args, sample, evaluation=evaluation): sample.index for sample in episode_seeds
        }
        for future in as_completed(future_map):
            sample_index = future_map[future]
            results[sample_index] = future.result()

    processed_groups: List[List[Sample]] = []
    for sample in episode_seeds:
        for processed_sample in results.get(sample.index, []):
            processed_groups.append([processed_sample])
    return processed_groups


def _train_metrics(groups: List[List[Sample]]) -> Dict[str, Any]:
    flat = [sample for group in groups for sample in group]
    episode_metrics: Dict[int, Dict[str, float]] = {}
    tree_advantages: List[float] = []
    tree_q_values: List[float] = []
    memory_training_total_tokens: List[float] = []
    usable_train_samples = 0

    for sample in flat:
        metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
        source_episode_index = metadata.get("source_episode_sample_index")
        if source_episode_index is not None and int(source_episode_index) not in episode_metrics:
            episode_metrics[int(source_episode_index)] = {
                "root_value": float(metadata.get("episode_root_value") or 0.0),
                "leaf_reward_mean": float(metadata.get("episode_terminal_reward_mean") or 0.0),
                "context_count": float(metadata.get("episode_tree_context_count") or 0.0),
                "action_count": float(metadata.get("episode_tree_action_count") or 0.0),
                "consult_steps": float(metadata.get("episode_memory_consult_steps_total") or 0.0),
            }

        tree_advantages.append(float(metadata.get("tree_advantage") or 0.0))
        tree_q_values.append(float(metadata.get("tree_q_value") or sample.reward or 0.0))
        if metadata.get("memory_training_total_tokens") is not None:
            memory_training_total_tokens.append(float(metadata.get("memory_training_total_tokens") or 0.0))
        if not sample.remove_sample:
            usable_train_samples += 1

    episode_values = list(episode_metrics.values())
    return {
        "custom_rollout_active": 1,
        "consult_rl_reasoner_env_active": 1,
        "episode_root_value_mean": (
            sum(item["root_value"] for item in episode_values) / len(episode_values) if episode_values else 0.0
        ),
        "episode_leaf_reward_mean": (
            sum(item["leaf_reward_mean"] for item in episode_values) / len(episode_values) if episode_values else 0.0
        ),
        "tree_context_count_mean": (
            sum(item["context_count"] for item in episode_values) / len(episode_values) if episode_values else 0.0
        ),
        "tree_action_count_mean": (
            sum(item["action_count"] for item in episode_values) / len(episode_values) if episode_values else 0.0
        ),
        "memory_consult_steps_mean": (
            sum(item["consult_steps"] for item in episode_values) / len(episode_values) if episode_values else 0.0
        ),
        "tree_q_value_mean": sum(tree_q_values) / len(tree_q_values) if tree_q_values else 0.0,
        "tree_advantage_abs_mean": (
            sum(abs(value) for value in tree_advantages) / len(tree_advantages) if tree_advantages else 0.0
        ),
        "memory_training_total_tokens_mean": (
            sum(memory_training_total_tokens) / len(memory_training_total_tokens)
            if memory_training_total_tokens
            else 0.0
        ),
        "memory_training_total_tokens_max": max(memory_training_total_tokens) if memory_training_total_tokens else 0.0,
        "train_sample_count": len(flat),
        "usable_train_sample_count": usable_train_samples,
    }


def reward_post_process(args, samples: List[Sample]) -> tuple[List[float], List[float]]:
    raw_rewards: List[float] = []
    backed_up_advantages: List[float] = []
    branching_depth = max(0, _int_env("CONSULT_RL_BRANCHING_DEPTH", 3))
    deep_terminal_max_effective_steps = max(1, _int_env("CONSULT_RL_DEEP_TERMINAL_MAX_EFFECTIVE_STEPS", 4))
    for sample in samples:
        metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
        tree_q_value = metadata.get("tree_q_value")
        if tree_q_value is None:
            tree_q_value = sample.get_reward_value(args) or 0.0
        tree_q_value = float(tree_q_value)
        raw_rewards.append(tree_q_value)

        memory_call_depth = int(metadata.get("tree_memory_call_depth") or 0)
        if memory_call_depth > branching_depth:
            terminal_reward = metadata.get("tree_descendant_leaf_reward_mean")
            if terminal_reward is None:
                terminal_reward = tree_q_value
            terminal_reward = float(terminal_reward)
            consult_steps = int(metadata.get("memory_call_consult_steps") or 1)
            call_scale = min(consult_steps, deep_terminal_max_effective_steps) / max(1, consult_steps)
            advantage = terminal_reward * call_scale
            reward_mode = "terminal_reward_capped"
        else:
            advantage = float(metadata.get("tree_advantage") or 0.0)
            call_scale = 1.0
            reward_mode = "tree_advantage"
        if reward_mode == "tree_advantage" and metadata.get("memory_training_granularity") == "chunk_step":
            consult_steps = int(metadata.get("memory_call_consult_steps") or 1)
            advantage = advantage / max(1, consult_steps)
        if isinstance(sample.metadata, dict):
            sample.metadata["policy_reward_mode"] = reward_mode
            sample.metadata["policy_reward_call_scale"] = float(call_scale)
            sample.metadata["policy_optimized_reward"] = float(advantage)
        backed_up_advantages.append(advantage)
    return raw_rewards, backed_up_advantages


def _load_eval_groups(args, dataset_cfg) -> List[List[Sample]]:
    state = _get_state(args)
    dataset = Dataset(
        path=dataset_cfg.path,
        tokenizer=state.tokenizer,
        processor=state.processor,
        max_length=args.eval_max_prompt_len,
        prompt_key=dataset_cfg.input_key,
        label_key=dataset_cfg.label_key,
        metadata_key=dataset_cfg.metadata_key,
        tool_key=dataset_cfg.tool_key,
        multimodal_keys=args.multimodal_keys,
        apply_chat_template=args.apply_chat_template,
        apply_chat_template_kwargs=args.apply_chat_template_kwargs,
    )
    groups: List[List[Sample]] = []
    sample_index = 0
    group_index = 0
    for prompt_sample in dataset.samples:
        group: List[Sample] = []
        for _ in range(dataset_cfg.n_samples_per_eval_prompt):
            sample = copy.deepcopy(prompt_sample)
            sample.group_index = group_index
            sample.index = sample_index
            sample.metadata = dataset_cfg.inject_metadata(getattr(sample, "metadata", None))
            sample.generate_function_path = getattr(dataset_cfg, "custom_generate_function_path", None)
            sample_index += 1
            group.append(sample)
        groups.append(group)
        group_index += 1
    return groups


def _eval_rollout(args, rollout_id: int) -> RolloutFnEvalOutput:
    if not getattr(args, "eval_datasets", None):
        return RolloutFnEvalOutput(data={}, metrics={"custom_rollout_active": 1, "consult_rl_reasoner_env_active": 1})

    eval_data: Dict[str, Dict[str, Any]] = {}
    for dataset_cfg in args.eval_datasets:
        groups = _load_eval_groups(args, dataset_cfg)
        processed_groups = _process_groups(args, groups, evaluation=True)
        all_samples = [sample for group in processed_groups for sample in group]
        samples_by_episode: Dict[int, Sample] = {}
        ordered_samples: List[Sample] = []
        episode_rewards: List[float] = []
        for sample in all_samples:
            metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
            source_episode_index = metadata.get("source_episode_sample_index", sample.index)
            episode_key = int(source_episode_index) if source_episode_index is not None else int(sample.index or 0)
            if episode_key in samples_by_episode:
                continue
            samples_by_episode[episode_key] = sample
            ordered_samples.append(sample)
            episode_rewards.append(float(metadata.get("episode_root_value") or sample.reward or 0.0))
        eval_data[dataset_cfg.name] = {
            "rewards": episode_rewards,
            "truncated": [sample.status == Sample.Status.TRUNCATED for sample in ordered_samples],
            "samples": ordered_samples,
        }
    return RolloutFnEvalOutput(
        data=eval_data,
        metrics={"custom_rollout_active": 1, "consult_rl_reasoner_env_active": 1},
    )


def generate_rollout(args, rollout_id, data_source, evaluation=False):
    if evaluation:
        return _eval_rollout(args, rollout_id)

    groups = data_source.get_samples(args.rollout_batch_size)
    processed_groups = _process_groups(args, groups, evaluation=False)
    return RolloutFnTrainOutput(samples=processed_groups, metrics=_train_metrics(processed_groups))
