# Multi-Agent With Memory V2

## 1. 这个版本是在做什么

这个版本对应当前 SAM 里的 multi-agent `with_mem_v2` 推理方案，核心目标是：

1. 让多个 agent 并行做同一道题。
2. 每个 agent 保持和 single-agent `with_mem_v2` 基本一致的行为。
3. 当上下文过长时，不是简单丢历史，而是把历史 exploration flush 成 memory pages。
4. 这些 memory pages 不是单 agent 私有，而是整支 team 共享。
5. 任意 agent 都可以通过 `memory` tool 检索自己或队友之前写入的 memory pages。

现在这套 multi-agent 版本已经不再是 qwen-only，而是支持：

- 全 qwen
- 全 glm
- 全 kimi
- 混合 team，例如 `kimi,glm,glm`
- 最多 10 个 agent 并行


## 2. 整体运行思路

对每一道题，系统会做下面几件事：

1. 根据配置解析出一组 `AgentSpec`。
2. 为这道题创建一个共享的 `SharedPageMemoryState`。
3. 并行启动多个 agent。
4. 每个 agent 正常执行搜索、访问网页、调用工具、生成回答。
5. 如果某个 agent 的 live context 超过阈值，就把当前 live window 总结为若干 memory pages，写入共享 memory。
6. 后续每个 agent 的首条 user message 里，都会注入一个“viewer-specific”的 shared memory 摘要：
   - `Your Explorations`
   - `Teammate 1 Explorations`
   - `Teammate 2 Explorations`
   - ...
7. 如果 agent 需要更细节的信息，可以显式调用 `memory` tool，读取指定 page。
8. 最终 runner 会输出：
   - 一个 team-level 结果文件
   - 每个 agent 一个结果文件


## 3. 和 single-agent with_mem_v2 的关系

这套 multi-agent 版本不是另起炉灶，而是尽量复用 single-agent `with_mem_v2` 的行为。

已经对齐的关键点包括：

- `qwen / glm / kimi` 三种 agent family 的选择逻辑
- system prompt 选择逻辑
- `reasoning_output_max_tokens`
- `context_window_tokens`
- `context_management_tokens`
- `page_max_tokens`
- `llm_stream`
- `enable_thinking`
- HLE 下的额外工具：
  - `google_scholar`
  - `python`

所以可以把它理解成：

“多个 single-agent with_mem_v2 共享同一个 page-based memory store，并能互相读 memory。”


## 4. 核心 memory 机制

### 4.1 什么时候写 memory

不是每轮都写。

只有当当前 agent 的上下文 token 数超过 `context_management_tokens` 时，才会触发 flush：

1. 把首条 user message 后面的 live window 提取出来
2. 按 turn group 切分
3. 按 `page_max_tokens` 切成一个或多个 page chunk
4. 用 `MemoryAgent` 为每个 chunk 生成 summary
5. 把 summary + raw content 写入共享 memory pages
6. 清空 live history，只保留 system prompt 和首条 user message


### 4.2 shared memory 是怎么展示给 agent 的

每个 agent 看到的 shared memory 不是完全一样的。

它看到的是面向“自己”的视图：

- 自己的 pages 会显示在 `Your Explorations`
- 队友的 pages 会显示在 `Teammate N Explorations`

这样做的目的是让 agent 更容易区分：

- 哪些是自己已经探索过的
- 哪些是队友探索过的


### 4.3 为什么还需要 `memory` tool

首条 user message 里注入的 shared memory 只是摘要，不是完整原文。

如果 agent 真的要依赖某一页里的细节，还是应该通过 `memory` tool 去读对应 page 的原始内容并做二次总结。

这也是 `with_mem_v2` 的核心设计：

- prompt 里只放 page summary
- 细节按需通过 tool 取回


### 4.4 为了支持 10 个 agent，新加了什么限制

如果 agent 太多，所有队友的 pages 都直接塞进 prompt 会很容易爆 context。

所以现在新增了两个相关设置：

- `memory_tool_max_pages`
  - 一次 `memory` tool 最多可读几页
- `shared_memory_max_teammate_pages`
  - 每个 teammate 在 prompt 里最多展示多少个最近的 pages

如果设置了 `shared_memory_max_teammate_pages`，更老的 teammate pages 不会消失，只是不会全部展示在 prompt 中，仍然可以通过 `memory` tool 读取。


## 5. 关键文件说明

### 5.1 [multi_agent_react_with_mem_v2.py](/share/project/yuyang/SAM-Toolkit/SAM/inference/multi_agent_react_with_mem_v2.py)

这是 multi-agent with memory v2 的核心执行文件。

主要职责：

- 定义 `AgentSpec`
- 解析每个 agent 的 family/model/url/api_key
- 管理共享 memory state
- 定义 shared memory tool
- 定义 shared memory context manager
- 为每个 agent 选择具体 agent class：
  - `QwenAgent`
  - `GLMAgent`
  - `KimiAgent`
- 并行运行整个 team

重点函数：

- `parse_agent_specs(config)`
  - 把配置解析成多 agent 的规格列表
- `run_react_agent(...)`
  - 跑单个 agent，但接入共享 memory
- `run_multi_agent(...)`
  - 对一道题并行启动整个 team


### 5.2 [run_task_multi_with_mem_v2.py](/share/project/yuyang/SAM-Toolkit/SAM/inference/run_task_multi_with_mem_v2.py)

这是评测 runner。

主要职责：

- 加载数据集
- 创建 searcher
- 调用 `run_multi_agent`
- 管理 logs 和 resume
- 输出 team-level 和 per-agent 结果文件

它现在的 resume 逻辑是：

1. 先以 team-level 结果文件为准判断哪些样本已经完成
2. 如果已有 team-level 文件，会先用它重建 per-agent 结果文件
3. 再继续跑剩余样本

这样可以避免：

- team file 和 per-agent file 中途断掉后不一致


### 5.3 [run_task_multi_with_mem_v2.sh](/share/project/yuyang/SAM-Toolkit/SAM/scripts/run_task_multi_with_mem_v2.sh)

这是最方便的 shell 启动入口。

主要职责：

- 提供数据集切换：
  - `bcp`
  - `bc`
  - `ws`
  - `hle`
- 从环境变量读取 multi-agent 配置
- 组织好参数后调用 `run_task_multi_with_mem_v2.py`

这是推荐的启动方式。


### 5.4 [config.py](/share/project/yuyang/SAM-Toolkit/SAM/inference/config.py)

这里定义了 multi-agent 会用到的公共配置。

和 multi-agent 直接相关的新参数有：

- `--num_agents`
- `--agent_families`
- `--agent_models`
- `--agent_urls`
- `--agent_api_keys`
- `--memory_tool_max_pages`
- `--shared_memory_max_teammate_pages`


### 5.5 [agent_tool_utils.py](/share/project/yuyang/SAM-Toolkit/SAM/inference/agent_tool_utils.py)

这里负责一些公共选择逻辑。

和 multi-agent 直接相关的是：

- `normalize_agent_family`
- `select_multi_system_prompt`
- `build_visit_tool`
- `resolve_reasoning_output_max_tokens`
- `resolve_context_window_tokens`
- `resolve_context_management_tokens`


## 6. 参数是怎么组织的

每个 agent 有四类最关键的字段：

- family
- model
- base_url
- api_key

这些参数支持两种模式：

### 6.1 广播模式

如果某个字段只给 1 个值，就会广播给所有 agent。

例如：

```bash
--num_agents 3 \
--agent_families glm \
--agent_models z-ai/glm-4.7 \
--agent_urls https://openrouter.ai/api/v1 \
--agent_api_keys $OPENROUTER_API_KEY
```

这就表示 3 个 agent 全部用同样的 glm 配置。


### 6.2 对位模式

如果给了多个值，就必须和 `num_agents` 一一对应。

例如：

```bash
--num_agents 3 \
--agent_families kimi,glm,glm \
--agent_models moonshotai/kimi-k2-thinking,z-ai/glm-4.7,z-ai/glm-4.7 \
--agent_urls https://openrouter.ai/api/v1 \
--agent_api_keys $OPENROUTER_API_KEY
```

这里 `agent_urls` 和 `agent_api_keys` 只有 1 个值，所以会广播；
`agent_families` 和 `agent_models` 给了 3 个值，所以按 agent 顺序一一对应。


## 7. 结果文件会写到哪里

对一次 run，会生成两类结果：

### 7.1 team-level 结果文件

形式类似：

```text
eval_results_<team_tag>_<version>_team.jsonl
```

每条记录对应一个样本，里面包含：

- 整个 team 的 `agent_results`
- shared memory 摘要
- memory pages
- 总耗时


### 7.2 per-agent 结果文件

形式类似：

```text
eval_results_<family>_<model>_<version>_agent0.jsonl
eval_results_<family>_<model>_<version>_agent1.jsonl
...
```

每个文件只保存对应 agent 的结果，方便后处理和单独分析。

现在 per-agent 结果里除了最终 `messages` 之外，还会额外保留：

- `trajectory`
  - 结构化的完整 agent 运行轨迹
- `trajectory_path`
  - 该 agent 的独立 trajectory 日志文件路径

其中 `trajectory` 里会包含该 agent 自己写入的 memory pages，所以即使早期对话已经被 flush 出 live context，也不会在导出的轨迹里丢失。


### 7.3 logs 目录

logs 目录仍然按 run tag 建子目录。

每个样本下通常会有：

- agent trajectory
- memory agent trajectory

runner 会优先复用已有的 log dir，以支持 resume。


## 8. 最常用的启动方式

### 8.1 用 shell 脚本启动

推荐入口：

- [run_task_multi_with_mem_v2.sh](/share/project/yuyang/SAM-Toolkit/SAM/scripts/run_task_multi_with_mem_v2.sh)

示例 1：两个 qwen agent 跑 HLE

```bash
AGENT_FAMILIES=qwen,qwen \
NUM_AGENTS=2 \
AGENT_MODELS=Qwen3.5-35B-A3B,Qwen3.5-35B-A3B \
AGENT_URLS=http://localhost:8001/v1,http://localhost:8005/v1 \
AGENT_API_KEYS=EMPTY,EMPTY \
bash /share/project/yuyang/SAM-Toolkit/SAM/scripts/run_task_multi_with_mem_v2.sh hle
```

示例 2：一个 kimi 两个 glm，走同一个 OpenRouter 入口

```bash
AGENT_FAMILIES=kimi,glm,glm \
NUM_AGENTS=3 \
AGENT_MODELS=moonshotai/kimi-k2-thinking,z-ai/glm-4.7,z-ai/glm-4.7 \
AGENT_URLS=https://openrouter.ai/api/v1 \
AGENT_API_KEYS=$OPENROUTER_API_KEY \
bash /share/project/yuyang/SAM-Toolkit/SAM/scripts/run_task_multi_with_mem_v2.sh hle
```

示例 3：限制 prompt 里每个 teammate 只展示最近 2 个 pages

```bash
AGENT_FAMILIES=kimi,glm,glm \
NUM_AGENTS=3 \
AGENT_MODELS=moonshotai/kimi-k2-thinking,z-ai/glm-4.7,z-ai/glm-4.7 \
AGENT_URLS=https://openrouter.ai/api/v1 \
AGENT_API_KEYS=$OPENROUTER_API_KEY \
SHARED_MEMORY_MAX_TEAMMATE_PAGES=2 \
bash /share/project/yuyang/SAM-Toolkit/SAM/scripts/run_task_multi_with_mem_v2.sh hle
```


### 8.2 直接用 Python runner 启动

可以直接调用：

- [run_task_multi_with_mem_v2.py](/share/project/yuyang/SAM-Toolkit/SAM/inference/run_task_multi_with_mem_v2.py)

示例：

```bash
cd /share/project/yuyang/SAM-Toolkit/SAM/inference
PYTHONPATH=/share/project/yuyang/SAM-Toolkit \
python3 run_task_multi_with_mem_v2.py \
  --dataset hle \
  --num_agents 3 \
  --agent_families kimi,glm,glm \
  --agent_models moonshotai/kimi-k2-thinking,z-ai/glm-4.7,z-ai/glm-4.7 \
  --agent_urls https://openrouter.ai/api/v1 \
  --agent_api_keys "$OPENROUTER_API_KEY" \
  --memory_model Qwen3.5-9B-SFT \
  --memory_model_base_url http://localhost:8003/v1 \
  --search_api_key "$SEARCH_API_KEY" \
  --scholar_api_key "$SCHOLAR_API_KEY" \
  --jina_api_key "$JINA_API_KEY" \
  --version multi_3agent_hle_test
```


## 9. 关键配置项建议

### 9.1 `num_agents`

- 范围是 `1..10`
- 实际总并发约等于：
  - `question_workers * num_agents`

例如：

- `question_workers=4`
- `num_agents=3`

则最多会同时跑 `12` 个 agent 线程。


### 9.2 `context_window_tokens`

这是硬 context window 预算。

超过之后会强制做一次最终回答，并且这次最终回答不再调用工具。


### 9.2.1 `context_management_tokens`

这是触发 context management 的软预算。

超过之后才会触发 flush 到 shared memory。


### 9.3 `page_max_tokens`

这是单个 memory page 的最大 token 预算。

如果一段被 flush 的 live window 太大，会拆成多个 pages。


### 9.4 `memory_tool_max_pages`

一次 `memory` tool 调用最多读取多少页。

默认是 `5`。


### 9.5 `shared_memory_max_teammate_pages`

prompt 里每个 teammate 最多展示多少个最近 pages。

这个参数对 5 到 10 agent 的设置尤其有用。


## 10. 调用链总结

最常见的调用链如下：

```text
run_task_multi_with_mem_v2.sh
  -> run_task_multi_with_mem_v2.py
    -> run_multi_agent(...)
      -> parse_agent_specs(...)
      -> 为每个 agent 启动 _agent_thread(...)
        -> run_react_agent(...)
          -> 具体 QwenAgent / GLMAgent / KimiAgent
          -> SharedMemoryTurnManagerV2
          -> SharedMemoryTool
```


## 11. 适合什么时候用

这个版本适合：

- 问题很难，希望多个 agent 并行探索不同方向
- 希望保留较长的探索历史，但又不能一直把历史塞在 live context 里
- 希望 agent 之间能共享中间探索结果，而不是完全各自为战

不太适合：

- 非常短小、一步就能回答的问题
- endpoint 很脆弱、无法承受更高并发的场景


## 12. 当前已知注意事项

1. `num_agents` 增大后，真实总并发会随 `question_workers` 一起增大，要留意后端吞吐。
2. 即使 prompt 中限制了 teammate pages 的显示数量，更老的 pages 仍然存在，只是需要通过 `memory` tool 访问。
3. runner 的 resume 以 team-level 结果文件为准，per-agent 文件是可重建的派生结果。
4. 如果混合使用不同 family，建议明确给出：
   - `AGENT_FAMILIES`
   - `AGENT_MODELS`
   - `AGENT_URLS`
   - `AGENT_API_KEYS`


## 13. 快速自检命令

查看脚本帮助：

```bash
bash /share/project/yuyang/SAM-Toolkit/SAM/scripts/run_task_multi_with_mem_v2.sh --help
```

查看 Python runner 帮助：

```bash
cd /share/project/yuyang/SAM-Toolkit/SAM/inference
PYTHONPATH=/share/project/yuyang/SAM-Toolkit python3 run_task_multi_with_mem_v2.py --help
```

如果只是想确认参数解析是否正常，可以先跑一个很小的数据集或手动指定一个小的 `eval_data_path`。
