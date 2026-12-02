# 测试与验证工具

工具都在 `tools/`。Python 的只用标准库（板端 python3 直接能跑），shell 的只用 coreutils；
`cap_check.cpp` 是唯一的例外，它不碰卡和模型，`g++ -O2 -std=c++11` 就能单独跑。
默认请求 `http://127.0.0.1:8080`；要从别的机器跑，加 `--base http://<host>:8080`。

先跑哪个：想确认服务正常，用 `protocol_check.py`；想压一压，用 `run_stress_suite.sh`；
想查某个具体行为（复读、长上下文、工具、思考通道），直接找表里对应的脚本。

改了采样判据或思考通道，按这个顺序跑（缺一条就可能只看到半边）：
`repeat_probe.py`（真循环必须仍然被拦住）→ `fuse_audit.py`（正常的风格复用不该被拦）→
`answer_matrix.py`（"交不出正文"必须为 0，`--raw` 用来确认模型本身的行为没变）→
`protocol_check.py --slots on` → `agent_check.py --thinking on` → `slot_think_check.py` →
`token_count_check.py`。

| 脚本 | 查什么 | 关键参数 |
|---|---|---|
| `run_stress_suite.sh` | **一键全套**：先跑复读专项，再跑十一阶段压力，前后各拍一次卡状态并抓 journal 错误 | 无（内部固定）；产物 `stress_report.json`、`repeat_probe.json` |
| `stress_server.py` | 协议与鲁棒性：顺序正确性、并发、流式、客户端硬断开、长 prompt 阶梯、工具、`response_format`、浸泡、OpenAI 语义检查（HEAD、`/v1/models/{id}`、未知 id 404、`n>1`→400、reasoning 分离、`role:"tool"`、`/v1/completions`、logprobs、`/stats` 队列水位） | `--threads 24 --soak 120` |
| `repeat_probe.py` | 24 组**对抗性** prompt（要求重复句子/数数/循环填空/代码复读/诗歌复读…）× thinking on/off × temp 0/0.8 = 48 组，判 `flagged` / `runaway` | `--out` |
| `longctx_probe.py` | 长上下文阶梯：逐级加大 prompt 并埋 needle 检查回忆，每级后复查卡健康 | `--steps 40000,56000` |
| `eval_llm.py` | 留出集评测（正确率 / 复读指标 / 用时 / usage），可请求级覆盖 `--thinking`、`--effort`、`--inject`、`--temperature` | `--eval datasets/eval_real.json --per-domain 10 --max-tokens 1200` |
| `eval_summary.py` | 把上面那份 JSON 汇总成表（含复读率最高的 5 条） | `<json>` |
| `budget_retest.py` | 把"撞生成上限且判错"的样本放宽预算复测，判断正确率是被预算压低还是真的不会 | `--sample-per-domain 10 --max-tokens 2600 --cap-at 1190`（`--cap-at` 要取评测那轮 `max_tokens-10`，否则挑不到样本） |
| `loop_replay.py` | 从评测结果里挑出疑似复读/被截断的样本重放，验证熔断是否生效 | `--limit 20` |
| `tools_probe.py` | 工具调用链路（官方 function-call 示例那套工具与 prompt），检查 `finish_reason=tool_calls`、`arguments` 可 JSON 解析、不给 tools 时不伪造 | — |
| `defaults_probe.py` | 服务端默认采样是否等于模型厂商推荐；`max_tokens` 不限制/截断/`-1` 语义 | — |
| `sampling_regression.py` | 改采样实现后的对拍：同 seed 同 prompt 的输出是否逐字节一致，顺带比较默认 `top_p=0.95` 与 OpenAI 默认 `top_p=1.0` 两条路径的 decode 速度 | `[输出 json]`（默认 `results/sampling_regression.json`） |
| `cap_check.cpp` | 候选上限的算术验证（不需要卡、不需要模型）：常见分布停在 4096、被裁掉的概率约 1e-7；分布很平时扩到整表；客户端给了 `top_k` 就按它截断 | `g++ -O2 -std=c++11 -o cap_check tools/cap_check.cpp && ./cap_check` |
| `thinking_grammar_probe.py` | "思考段必须闭合"grammar 的对照：同一道 fib 题在 grammar on / off / 加硬性 `json_schema` 三种情况下的输出（结论见 `docs/server.md` 4.3） | `--base`、`--out` |
| `sysprobe.py` | **system 消息有没有真的进模型**：往 system/developer 轮埋暗号、只向 user 轮提问（判 `HIT=n/6`，含一条 user 轮对照）。修复 `--system-in-prompt` 前后分别是 6/6 与 1/6 | `--base http://<host>:8080` |
| `feat_probe.py` | 新增 OpenAI 特性（`logit_bias`、`top_logprobs`、`reasoning_effort`、429 + `Retry-After`） | — |
| `protocol_check.py` | **对外协议验收（29 项）**：流式 tool_calls 增量、`content=null`、`tool_choice=required`、`stop` 句中截断、未知 `response_format` 400（含错误体形状）、chunked、CORS、`/v1/responses`（流式含 `reasoning` 事件）、`/v1/completions` 流式、`/v1/embeddings`、思考分离（`reasoning_content` / `content` 都不漏出思考标记）、Anthropic `/v1/messages`（非流式、`tool_use` + `tool_result` 回放、流式事件顺序与流式 `tool_use`、`thinking` 块、`stop_sequences`、错误体形状）、`count_tokens` 与 `input_tokens`（并要求它们等于真实 `usage.prompt_tokens`）、`/props`（含 `thinking_guard`）、`thinking_budget` 的强制闭合、`chat_template_kwargs.{reasoning_effort,thinking_effort}` 档位别名、多轮 KV 槽位 | `--base`、`--slots on|off`、`--save`、`--compare a.json b.json` |
| `answer_matrix.py` | **"交不出正文"的回归**：同一份中文人格 prompt 跑 7 种配置 × N 次。默认走客户端路径（思考分离），看 `content` 是否有正文、`usage.thinking_tokens` / `forced_answer_close`；加 `--raw` 走 `reasoning_format=none`，直接看模型原始文本里有没有思考结束标记（用来区分"模型没写答案段"和"服务端切掉了"，也用来确认兜底没改动正常收尾的请求）。`--min-answer-rate`（默认 1.0）不达标就退出码 1 | `--base`、`--runs`、`--raw`、`--out` |
| `gguf_token_id.py` | 查 `tokenizer.gguf` 里某个标记是不是单个 token（思考结束标记 = id 4，`token_type=USER_DEFINED`，不是停止符）——服务端的思考段兜底依赖这一条 | `tools/gguf_token_id.py <tokenizer.gguf> "</think>"` |
| `token_count_check.py` | **token 计数口径**：七种 prompt 形状（普通、长 system、多轮、带工具、开思考、工具+思考、中文）逐个比较 `input_tokens` 估算与真实 `usage.prompt_tokens`，要求 `diff=+0`；顺带打印 `/props` 里的当前口径 | `--base` |
| `agent_check.py` | **Agent 端到端**：思考开着 + 流式，两轮工具调用（要 `tool_calls`、参数可解析，再回放 `tool_result` 看第二轮是否用上结果） | `--base`、`--thinking on|off` |
| `slot_think_check.py` | 思考开着时的 **KV 槽位续接**：把上一轮的 `reasoning_content` 原样回放，第二轮必须命中槽位（`kv_prefix_tokens > 0`）且不丢上下文；再对照"不回放 reasoning"的冷启动 | `--base`、`--out` |
| `cache_probe.py` | **缓存命中率与保留策略实测**：按真实客户端会做的事排一串请求（连续多轮、原样重试、不回放上一轮、改写最后一轮、分支、短会话、多会话挤占槽位后再回来），逐条看有没有复用、是不是部分复用，并且**每条都问一个只有上下文还在才答得出的暗号**（命中但答错比未命中更严重）。末尾打服务端的 `stats`（hit_rate/reused_tokens/images_wasted/session_resets）和每个槽的 `activity/score`，用来判断驱逐顺序是否符合预期。`--slots off` 是对照组（全部应当不命中）。 | `--base`、`--model`、`--slots on\|off`、`--out cache.json` |
| `fuse_audit.py` | 熔断判得准不准（与 `repeat_probe.py` 相对）：抓一段真实的退化输出，把重复出现的片段按"连续重复 / 分散复用"分类，并读 `usage.degeneration_veto` / `degeneration_loop` 看是哪一层触发的。短句式反复出现不算循环 | `--base`、`--samples`、`--temperature`、`--save-dir` |
| `reasoning_probe.py` | 思考通道专项：thinking on/off × 非流式/流式 × 完整/截断，检查 `reasoning_content` 与 SSE 每行 UTF-8 | `--base` |
| `perf_probe.py` / `timing_probe.py` / `mt_sweep.py` | prefill/decode 吞吐与"是否存在每请求固定开销"的定量判定 | — |
| `fib_probe.py` | 同一道"只输出代码"的题在 6 种推理配置下的对照（结论见 `docs/benchmarks.md`） | — |
| `kv_sweep.sh` | KV cache 运行时策略扫描（默认 / RECURRENT / NORMAL / `n_keep`） | 会临时改 env 并在结束时恢复 |
| `temp_watch.sh` | 每 60 s 记录 SoC 热区 + 卡温度/利用率/显存，用于峰值统计 | `<样本数>` |
| `gguf_meta.py` | 从 `.tokenizer.gguf` 里导出全部元数据（含 `tokenizer.chat_template` 逐字） | `<gguf>` |

## 结果解读注意

- **判成败看汇总，不要只看脚本退出码**：早期版本的 `run_stress_suite.sh` 用 `cmd | tail` 取 `$?`，
  永远得到 0。现在改成先把输出落盘再取退出码，但仍建议以日志里的 `失败 N / 共 M` 和
  `stress_report.json` 为准。
- **复读指标 `degeneracy()`**：取"行重复率"与"24 字符滑窗重复率"的最大值。
  注意文本短于一个窗口时窗口集合为空 —— 旧实现会返回 1.0 把"答案很短"误判成复读崩坏（本仓库已修：短于 48 字符直接判 0）。
  如果你自己改这个指标，别重犯。
- **评测公平性**：对比两个配置时必须用**同一批题**（`eval_llm.py` 按 `_domain` 排序取前 N 条，`--per-domain` 相同即同题集）、
  同一 `--max-tokens`、同一 `--temperature`。
- **长上下文测试最后跑**：单级 prefill 很大，历史上有把卡打挂的先例（`docs/troubleshooting.md` 第 3 条）。
