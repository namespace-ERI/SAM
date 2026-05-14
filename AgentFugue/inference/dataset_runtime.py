from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict

from multi_agent_config import Configuration

if TYPE_CHECKING:
    from gizmo_runtime.tools.local_search_tool import LocalSearchTool
    from gizmo_runtime.tools.search_tool import SearchTool


DATASET_ALIASES = {
    "bcp": "bcp",
    "bc": "bc",
    "bc_zh": "bc_zh",
    "bc-zh": "bc_zh",
    "browsecomp_zh": "bc_zh",
    "browsecomp-zh": "bc_zh",
    "browsecompzh": "bc_zh",
    "ws": "ws",
    "widesearch": "ws",
    "wide_search": "ws",
    "hle": "hle",
    "humanitys_last_exam": "hle",
    "humanitys-last-exam": "hle",
    "humanitys_last_exam_text": "hle",
}


DATASET_SPECS: dict[str, dict[str, str]] = {
    "bcp": {
        "display_name": "BCP",
        "full_name": "BrowseCompPlus",
        "eval_data_path": "../../SAM/data/BrowseCompPlus/eval_full.jsonl",
        "results_dir": "../../SAM/data/BrowseCompPlus/results",
        "logs_base_dir": "../../SAM/data/BrowseCompPlus/logs",
        "search_mode": "local",
    },
    "bc": {
        "display_name": "BC",
        "full_name": "BrowseComp",
        "eval_data_path": "../../SAM/data/BrowseComp/eval_bc_100.jsonl",
        "results_dir": "../../SAM/data/BrowseComp/results",
        "logs_base_dir": "../../SAM/data/BrowseComp/logs",
        "search_mode": "online",
    },
    "bc_zh": {
        "display_name": "BC_ZH",
        "full_name": "BrowseCompZH",
        "eval_data_path": "../../SAM/data/BrowseCompZH/eval_bc_zh_200.jsonl",
        "results_dir": "../../SAM/data/BrowseCompZH/results",
        "logs_base_dir": "../../SAM/data/BrowseCompZH/logs",
        "search_mode": "online",
    },
    "ws": {
        "display_name": "WS",
        "full_name": "WideSearch",
        "eval_data_path": "../../SAM/data/WideSearch/eval_100.jsonl",
        "results_dir": "../../SAM/data/WideSearch/results",
        "logs_base_dir": "../../SAM/data/WideSearch/logs",
        "search_mode": "online",
    },
    "hle": {
        "display_name": "HLE",
        "full_name": "Humanity's Last Exam",
        "eval_data_path": "../../SAM/data/HLE/eval_100.jsonl",
        "results_dir": "../../SAM/data/HLE/results",
        "logs_base_dir": "../../SAM/data/HLE/logs",
        "search_mode": "online",
    },
}


def _resolve_repo_path(path: str) -> str:
    if not path:
        return path
    raw_path = Path(path).expanduser()
    if raw_path.is_absolute():
        return str(raw_path)
    return str((Path(__file__).resolve().parent / raw_path).resolve())


def normalize_dataset(dataset: str) -> str:
    raw_dataset_name = (dataset or "bcp").strip().lower()
    dataset_name = DATASET_ALIASES.get(raw_dataset_name, raw_dataset_name)
    if dataset_name not in DATASET_SPECS:
        supported = ", ".join(sorted(DATASET_ALIASES))
        raise ValueError(
            f"Unsupported dataset '{dataset}'. Expected one of: {supported}."
        )
    return dataset_name


def get_dataset_spec(dataset: str) -> dict[str, str]:
    return DATASET_SPECS[normalize_dataset(dataset)]


def is_online_dataset(dataset: str) -> bool:
    return get_dataset_spec(dataset)["search_mode"] == "online"


def uses_hle_extended_tools(dataset: str) -> bool:
    return normalize_dataset(dataset) == "hle"


def resolve_dataset_paths(config: Configuration, dataset: str) -> Dict[str, str]:
    spec = get_dataset_spec(dataset)
    return {
        "eval_data_path": _resolve_repo_path(config.eval_data_path or spec["eval_data_path"]),
        "results_dir": _resolve_repo_path(config.results_dir or spec["results_dir"]),
        "logs_base_dir": _resolve_repo_path(config.logs_base_dir or spec["logs_base_dir"]),
    }


def validate_dataset_config(config: Configuration, dataset: str) -> None:
    dataset_name = normalize_dataset(dataset)
    if is_online_dataset(dataset_name):
        if not config.search_api_key:
            raise ValueError(
                f"{dataset_name} evaluation requires --search_api_key, "
                "--serper_api_key, or SERPER_API_KEY."
            )
        if not config.jina_api_key:
            raise ValueError(
                f"{dataset_name} evaluation requires --jina_api_key or JINA_API_KEY."
            )
        if uses_hle_extended_tools(dataset_name) and not config.scholar_api_key:
            raise ValueError(
                "hle evaluation requires --scholar_api_key, SCHOLAR_API_KEY, "
                "or SERPER_API_KEY for the google_scholar tool."
            )
        return

    if not config.corpus_index_path or not config.corpus_data_path:
        raise ValueError(
            f"{dataset_name} evaluation requires both corpus_index_path and "
            "corpus_data_path."
        )


def build_corpus_searcher(config: Configuration, dataset: str) -> Any:
    dataset_name = normalize_dataset(dataset)
    validate_dataset_config(config, dataset_name)

    if is_online_dataset(dataset_name):
        from gizmo_runtime.tools.search_tool import SearchTool

        print("Initializing SearchTool ...")
        return SearchTool(api_key=config.search_api_key)

    from gizmo_runtime.tools.local_search_tool import LocalSearchTool

    print("Initializing LocalSearchTool ...")
    return LocalSearchTool(
        index_path=config.corpus_index_path,
        corpus_path=config.corpus_data_path,
        embed_api_url=config.embed_api_url,
        embed_model=config.embed_model,
        embed_api_key=config.embed_api_key,
        top_k=config.corpus_search_top_k,
        snippet_max_tokens=config.snippet_max_tokens,
    )
