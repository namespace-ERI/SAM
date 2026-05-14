"""
Build FAISS index for browsecomp-plus-corpus using Qwen3-Embedding-0.6B.

Usage:
    python build_corpus_index.py \
        --corpus_path SAM/data/BrowseCompPlus/corpus \
        --model_path Qwen/Qwen3-Embedding-0.6B \
        --index_save_path SAM/data/BrowseCompPlus/corpus_index_qwen_0_6B \
        --passage_max_len 4096 \
        --batch_size 32
"""
import argparse
import json
import os
import pickle
from pathlib import Path

import faiss
import numpy as np
import torch
from datasets import load_dataset, concatenate_datasets
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

SAM_ROOT = Path(__file__).resolve().parents[2]


def last_token_pool(last_hidden_states, attention_mask):
    """EOS pooling: take the embedding of the last non-padding token."""
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    else:
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[
            torch.arange(batch_size, device=last_hidden_states.device),
            sequence_lengths,
        ]


def encode_texts(model, tokenizer, texts, max_length, batch_size, device, prefix=""):
    """Encode texts into normalized embeddings using EOS pooling."""
    all_embeddings = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Encoding"):
        batch = texts[i : i + batch_size]
        if prefix:
            batch = [prefix + t for t in batch]
        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            embeddings = last_token_pool(
                outputs.last_hidden_state, inputs["attention_mask"]
            )
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        all_embeddings.append(embeddings.cpu().float().numpy())
    return np.concatenate(all_embeddings, axis=0)


def main():
    parser = argparse.ArgumentParser(description="Build FAISS index for corpus")
    parser.add_argument(
        "--corpus_path",
        type=str,
        default=os.environ.get(
            "CORPUS_PATH",
            str(SAM_ROOT / "data" / "BrowseCompPlus" / "corpus"),
        ),
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=os.environ.get("MODEL_PATH", "Qwen/Qwen3-Embedding-0.6B"),
    )
    parser.add_argument(
        "--index_save_path",
        type=str,
        default=os.environ.get(
            "INDEX_SAVE_PATH",
            str(SAM_ROOT / "data" / "BrowseCompPlus" / "corpus_index_qwen_0_6B"),
        ),
    )
    parser.add_argument("--passage_max_len", type=int, default=4096)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument(
        "--test_query",
        type=str,
        default="What is machine learning?",
    )
    args = parser.parse_args()

    save_path = Path(args.index_save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    # ── 1. Load corpus ──────────────────────────────────────────────
    print("Loading corpus ...")
    arrow_files = sorted(Path(args.corpus_path).glob("*.arrow"))
    if not arrow_files:
        raise FileNotFoundError(f"No .arrow files in {args.corpus_path}")
    datasets = []
    for f in tqdm(arrow_files, desc="Loading arrow files"):
        datasets.append(load_dataset("arrow", data_files=str(f), split="train"))
    full_dataset = concatenate_datasets(datasets)
    print(f"Total documents: {len(full_dataset)}")

    docids = full_dataset["docid"]
    urls = full_dataset["url"]
    texts = full_dataset["text"]

    # ── 2. Load model ───────────────────────────────────────────────
    print(f"Loading model: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, padding_side='left', trust_remote_code=True)
    model = AutoModel.from_pretrained(
        args.model_path, trust_remote_code=True
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 多卡并行
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs with DataParallel")
        model = torch.nn.DataParallel(model)
    
    model = model.to(device).eval()
    embedding_dim = model.module.config.hidden_size if hasattr(model, 'module') else model.config.hidden_size
    print(f"Embedding dim: {embedding_dim}, device: {device}, num_gpus: {torch.cuda.device_count()}")

    # ── 3. Encode corpus (no prefix for passages) ───────────────────
    print("Encoding corpus ...")
    corpus_embeddings = encode_texts(
        model,
        tokenizer,
        texts,
        max_length=args.passage_max_len,
        batch_size=args.batch_size,
        device=device,
        prefix="",
    )
    print(f"Embeddings shape: {corpus_embeddings.shape}")

    # ── 4. Build FAISS index (inner product = cosine on normalized vecs)
    print("Building FAISS index ...")
    index = faiss.IndexFlatIP(embedding_dim)
    index.add(corpus_embeddings.astype("float32"))
    print(f"Index total vectors: {index.ntotal}")

    # ── 5. Save ─────────────────────────────────────────────────────
    # 5a. FAISS index
    index_file = save_path / "corpus.index"
    faiss.write_index(index, str(index_file))
    print(f"Saved FAISS index to {index_file}")

    # 5b. Lookup: position i -> (docid, url)
    lookup = list(zip(docids, urls))
    lookup_file = save_path / "corpus_lookup.pkl"
    with open(lookup_file, "wb") as f:
        pickle.dump(lookup, f)
    print(f"Saved lookup ({len(lookup)} entries) to {lookup_file}")

    # 5c. Config
    config = {
        "model_path": args.model_path,
        "embedding_dim": embedding_dim,
        "num_documents": len(full_dataset),
        "passage_max_len": args.passage_max_len,
    }
    config_file = save_path / "config.json"
    with open(config_file, "w") as f:
        json.dump(config, f, indent=2)
    print(f"Saved config to {config_file}")

    # ── 6. Quick sanity test ────────────────────────────────────────
    if args.test_query:
        print(f"\n{'='*60}")
        print(f"Test query: {args.test_query}")
        query_prefix = (
            "Instruct: Given a web search query, retrieve relevant passages "
            "that answer the query\nQuery: "
        )
        q_emb = encode_texts(
            model,
            tokenizer,
            [args.test_query],
            max_length=512,
            batch_size=1,
            device=device,
            prefix=query_prefix,
        )
        scores, indices = index.search(q_emb.astype("float32"), 5)
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), 1):
            did, u = lookup[idx]
            snippet = texts[idx][:200].replace("\n", " ")
            print(f"\n  {rank}. score={score:.4f}  docid={did}")
            print(f"     url={u}")
            print(f"     {snippet}...")
        print(f"\n{'='*60}")

    print("\nIndex build complete!")


if __name__ == "__main__":
    main()
