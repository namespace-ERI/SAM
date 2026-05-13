# Memory Consult RL 说明

## 1. 当前默认版本是什么

现在默认版本已经改成你说的正式方向：

- 固定一个 `reasoning model`
- reasoning model 的 system prompt 单独复制在本目录里，不再从 Gizmo 里 import
- 工具只有一个：`memory`
- reasoning model 可以多次调用 `memory`
- `memory` 背后接的是当前正在训练的 memory model
- 最终 reward 直接看 reasoning model 最终答案是否和 gold answer 匹配

也就是说，当前默认 RL 不是之前那个 “teacher 固定 `pages + goal` 的 consult 子任务版” 了。

那个版本的脚本我保留了，但默认训练入口现在已经切到：

- `fixed reasoner + memory-only tool environment`

## 2. 关键文件

### 训练侧

- `/share/project/yuyang/SAM-Toolkit/SAM/training/rl/custom_rollout.py`
  这里是主环境。现在真正的 rollout 逻辑在这里。
  reasoning model 现在通过原生 OpenAI Chat Completions `tools` / `tool_calls` 跑多轮工具调用。

- `/share/project/yuyang/SAM-Toolkit/SAM/training/rl/reasoning_env.py`
  这里放了 reasoning model 用的 system prompt、OpenAI 原生 `memory` tool schema，以及 native tool-call 解析逻辑。
  你要改 reasoning prompt 或 tool schema，就改这个文件。

- `/share/project/yuyang/SAM-Toolkit/SAM/training/rl/rl_train.sh`
  训练启动脚本。默认已经切到新环境。

### 数据侧

- `/share/project/yuyang/SAM-Toolkit/SAM/data_process/rl/build_reasoner_memory_rl_dataset.py`
  这个脚本把 `memory_augmented_trajectories.jsonl` 转成 RL 训练/验证用 JSONL。

### 保留但不再是默认主线的旧脚本

- `/share/project/yuyang/SAM-Toolkit/SAM/data_process/rl/collect_consult_teacher_episodes.py`
- `/share/project/yuyang/SAM-Toolkit/SAM/data_process/rl/build_consult_rl_dataset.py`

这两个现在更适合做 warmup / bootstrap，不是默认正式 RL 入口。

## 3. 现在的 rollout 是怎么工作的

对每个题目：

1. 从数据里读出：
   - `question`
   - `answer`
   - `memory_pages`

2. 构造一个固定 reasoning 环境：
   - system prompt 用 `/training/rl/reasoning_env.py` 里的拷贝版 prompt
   - user message 里放原问题 + `Exploration Memory` 页摘要
   - `memory` 工具通过 OpenAI 原生 `tools=[...]` 注入，不再在 prompt 里手写工具说明/XML 协议

3. reasoning model 只允许调用 `memory`
   - 调用格式是原生 `assistant.tool_calls`
   - 工具返回格式是原生 `role="tool"` + `tool_call_id`

4. 每次 reasoning model 调用：
   - `memory(pages, goal)`
   - 环境会让当前 policy memory model 按真实 `consult_pages` 逻辑逐页读
   - 每页都会形成一个 consult 子 prompt：
     - `goal`
     - `previous_summary`
     - `current_page raw_content`

5. memory model 返回 summary 给 reasoning model

6. reasoning model 可以继续多次调用 `memory`，直到最终作答

7. 用最终答案和 gold answer 匹配：
   - 对：reward = 1
   - 错：reward = 0

8. 训练时真正有 loss 的 token 是 memory model 的 consult 输出，不是 reasoning model 的 token

## 4. 为什么这样设计

这样做有两个好处：

1. 真正训练的是你要的 memory model，而不是 reasoning model
2. reward 来自完整任务结果，和你部署时的使用方式一致

它比之前的 teacher 固定 `pages + goal` 版本更贴近你的真实目标。

## 5. prompt 在哪改

你之前特别强调 “不要 import，复制过来方便修改”，现在已经按这个做了。

你要改 reasoning prompt，就直接改：

- `/share/project/yuyang/SAM-Toolkit/SAM/training/rl/reasoning_env.py`

主要看：

- `BC_MEMORY_ONLY_SYSTEM_PROMPT`
- `MEMORY_TOOL_OPENAI_SPEC`

这里已经改成原生 OpenAI tool-calling 版本，所以 prompt 里不再手写工具 schema。

## 6. 数据怎么准备

先把已有的 memory-page 数据转成 RL 数据：

```bash
/share/project/yuyang/envs/memory/bin/python \
  /share/project/yuyang/SAM-Toolkit/SAM/data_process/rl/build_reasoner_memory_rl_dataset.py \
  --input-jsonl /share/project/yuyang/SAM-Toolkit/SAM/data_process/rl/outputs/openseeker_memory_pages/memory_augmented_trajectories.jsonl \
  --output-root /share/project/yuyang/SAM-Toolkit/SAM/data_process/rl/outputs/reasoner_memory_rl_run1
```

输出：

- `reasoner_memory_rl_train.jsonl`
- `reasoner_memory_rl_eval.jsonl`

每条数据里主要有：

- `prompt`
- `label`
- `metadata.memory_pages`
- `metadata.question`
- `metadata.answer`

## 7. 训练怎么跑

先设置：

```bash
export PROMPT_DATA=/share/project/yuyang/SAM-Toolkit/SAM/data_process/rl/outputs/reasoner_memory_rl_run1/reasoner_memory_rl_train.jsonl
export EVAL_PROMPT_DATA=/share/project/yuyang/SAM-Toolkit/SAM/data_process/rl/outputs/reasoner_memory_rl_run1/reasoner_memory_rl_eval.jsonl

export CONSULT_RL_REASONER_MODEL=Qwen3-32B
export CONSULT_RL_REASONER_BASE_URL=http://127.0.0.1:8004/v1
export CONSULT_RL_REASONER_API_KEY=EMPTY
```

然后跑：

```bash
bash /share/project/yuyang/SAM-Toolkit/SAM/training/rl/rl_train.sh
```

## 8. `rl_train.sh` 现在默认改了什么

现在默认：

- `CUSTOM_ROLLOUT_PATH=custom_rollout.generate_rollout`
- `CUSTOM_GENERATE_PATH=""`
- `CUSTOM_RM_PATH=""`
- `APPLY_CHAT_TEMPLATE=0`

因为真正的环境逻辑已经搬到 `custom_rollout.py` 里了。

## 9. 你最常需要改的地方

### 必改

- `PROMPT_DATA`
- `EVAL_PROMPT_DATA`
- `HF_CHECKPOINT`
- `REF_LOAD`
- `CONSULT_RL_REASONER_MODEL`
- `CONSULT_RL_REASONER_BASE_URL`
- `CONSULT_RL_REASONER_API_KEY`

### 常改

- `CONSULT_RL_REASONER_MAX_STEPS`
- `CONSULT_RL_MAX_PAGES_PER_MEMORY_CALL`
- `ROLLOUT_BATCH_SIZE`
- `N_SAMPLES_PER_PROMPT`
- `ROLLOUT_MAX_RESPONSE_LEN`
- `MAX_TOKENS_PER_GPU`

## 10. 现在还保留的限制

虽然现在已经是你要的正式方向了，但还是有一个工程上的近似：

- 如果一个 episode 里 reasoning model 多次调用 `memory`
- 这些 memory consult 轨迹会被拼到同一个训练 sample 里
- 中间通过重复 system message 来显式重启每次 memory consult session

这已经比旧版更接近真实环境了，但严格来说仍然不是完全独立的多 sample session。

如果后面你还想继续往最严格的 environment 走，下一步就是把这层进一步拆成真正的 session-level rollout buffer。不过就目前来说，这版已经能按照你的设计思路正式开跑了。
