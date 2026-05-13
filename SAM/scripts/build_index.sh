#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-6,7}"

CORPUS_PATH="${CORPUS_PATH:-$PROJECT_ROOT/data/BrowseCompPlus/corpus}"
MODEL_PATH="${MODEL_PATH:-/share/project/yuyang/model/Qwen/Qwen3-Embedding-8B}"
INDEX_SAVE_PATH="${INDEX_SAVE_PATH:-$PROJECT_ROOT/data/BrowseCompPlus/corpus_index_qwen_8B}"
PASSAGE_MAX_LEN="${PASSAGE_MAX_LEN:-4096}"
BATCH_SIZE="${BATCH_SIZE:-16}"

echo "============================================"
echo "  Build Corpus Index"
echo "============================================"
echo "  Corpus:        ${CORPUS_PATH}"
echo "  Model:         ${MODEL_PATH}"
echo "  Save to:       ${INDEX_SAVE_PATH}"
echo "  Max len:       ${PASSAGE_MAX_LEN}"
echo "  Batch size:    ${BATCH_SIZE}"
echo "============================================"

cd "$PROJECT_ROOT/data_process"
python build_corpus_index.py \
  --corpus_path "$CORPUS_PATH" \
  --model_path "$MODEL_PATH" \
  --index_save_path "$INDEX_SAVE_PATH" \
  --passage_max_len "$PASSAGE_MAX_LEN" \
  --batch_size "$BATCH_SIZE"

echo "Done. Index saved to ${INDEX_SAVE_PATH}"
