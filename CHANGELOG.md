# Changelog

## v1.2.2 — 2026-11-30

聊天/Agent 客户端上最刺眼的一个失效：开着思考时服务端交回一条 `content` 为空、`finish_reason=stop`
的轮次。查下来是三件事叠在一起，分开修：模型在思考段里反复写候选句（模型行为，不动它）；我们的
n-gram 熔断把这种风格复用误判成循环、在 700 token 左右强行收尾（判据错了，修）；以及服务端没有任何
机制保证"这一轮至少有答案段"（补一层只在出错时起作用的兜底）。

### 修复

- **n-gram 熔断把风格复用当循环**。审计（`tools/fuse_audit.py`）：那几条空正文的请求里，文本级长块
  检测一次都没触发（`usage.degeneration_loop=0`），触发的是 token 级 n-gram 计数（`degeneration_veto=7`，
  到 `--veto-limit` 就强制收尾）；而全文里被原样重复的最长片段只有四五个字的语气短语，出现位置相距
  50–450 字节——分散复用，不是连着复读。判据改成"较长的片段被原样重复"：`--ngram-len` 默认 8 → 32，
  `--ngram-ban-at` 默认 3 → 2。真循环仍然拦得住（对照见 `tools/repeat_probe.py`，`docs/testing.md` 有它那条用例）。
- **思考段没闭合就收尾 → `content` 空串**。思考结束标记在这张词表里是单个 token（id 4，
  `tools/gguf_token_id.py` 可复核），采样器直接补得出来。这一轮还在思考段里却即将结束时，把"结束"
  换成"补一个思考结束标记"，让模型进入答案段。四种触发：模型自己选 EOS、复读判定要停、思考段到达
  `thinking_budget`、客户端的 `max_tokens` 快被思考段吃光（再不想就得整段预算都是 reasoning）。
  每请求最多补一次；客户端断开、命中 `stop` 串、墙钟超时不补。补标记只对会拆出正文的请求做：
  `reasoning_format=none` 与 `/v1/completions` 要的是模型原始文本。生成是否从思考段开始由
  `compose_spark()` 导出的 `gen_in_thinking` 判定（`/v1/completions` 用 prompt 结尾判定），不猜参数。
- **复读检测会拿思考段的复述截断正文**。过"思考段 → 答案段"边界时，周期 / n-gram / 连续片段 / 长块
  四种检测的计数按新的一段重新起算（`m_gen` 与 `m_out` 本身不清空，日志和 `logprobs` 要按完整序列
  对齐）。此前实测出现过正文只剩半句。
- **`chat_template_kwargs.reasoning_effort` 之前不生效**：文档写着认（`docs/chat_template.md` §4），
  代码里只读顶层和 `extra_body`。现在两处都读，并接受官方模板里那个变量的本名 `thinking_effort` 作别名。

### 新增

- `--force-answer-close on|off`（默认 on）与请求级 `chat_template_kwargs.force_answer_close: false`：
  关掉即旧行为（这种轮次只有 `reasoning_content`）。
- `thinking_budget`（顶层或 `chat_template_kwargs`）与 `--thinking-budget N`（默认 0=不设上限）：
  思考段 token 上限，到量强制进入答案段。Anthropic 的 `thinking.budget_tokens` 现在真正映射到它。
- 可观测：`usage.thinking_tokens`、`usage.forced_answer_close`；`/props` 的 `thinking_guard`
  （含解析到的 `close_token_id`）；`/v1/models` 的 `meta.sampling_defaults`；日志每请求
  `thinktok=… forceclose=…`。
- 探针：`tools/answer_matrix.py`（空正文回归，7 种配置，`--raw` 看模型原始文本，不达标退出码 1）、
  `tools/fuse_audit.py`（熔断判准：把重复片段分成"连续重复 / 分散复用"）、
  `tools/gguf_token_id.py`（标记是否为单 token、是否在停止符里）。
- `tools/protocol_check.py` 加两项（27 → 29）：`thinking_budget cap`、`/props` 断言 `thinking_guard`；
  `tools/token_count_check.py` 支持 `--base`（原先写死 127.0.0.1，只能在卡端跑）。

### 没改的东西

- 采样默认值仍然是模型厂商 `generation_config.json` 的推荐（`temp 1.0 / top_p 0.95 / top_k 关闭 / 无惩罚`）。
  温度、`top_k` 与这个循环的关系有实测（`docs/server.md` §4.3 两张表），但那是模型行为：按用途调
  `--temp` 或请求级 `temperature`，不靠改默认值换掉厂商契约。
- 兜底不改模型怎么选 token：它只在"这一轮即将没有正文"时补一个标记。表 1 里两次
  `forced_answer_close` 没出现，就是模型自己收尾、服务端完全没参与的路径。
- 判据修正会改变生成轨迹（这正是修它的目的）：被禁的 token 集合变了，所以不再有半句被砍掉的正文，
  也不再有 700 token 处的强行收尾。同一份 prompt 走 `--raw`（不补标记）时 6 次里 5 次由模型自己
  走完思考并作答；旧判据下同样的对照组 10 次只有 3 次有正文，其中一次正文被截成 21 字的半句。

### 验收状态（这一版发布时）

已在**最终二进制**上跑过并通过：`token_count_check`（干净状态与混合流量之后都是 7/7 `diff=+0`）、
`fuse_audit`（不再误判：`guard=False veto=0 loop=0`）、`agent_check --thinking on`、
`slot_think_check`（第二轮 `prefix=1601`）。

在**同一套代码的前一个构建**上通过、最终二进制上没重跑的（最后两处改动只影响 prompt 计数标定，
不影响生成路径，但仍应补跑）：`protocol_check` 29 项、`answer_matrix` 客户端路径 6/6 有正文、
`repeat_probe` 真循环回归 28 行。补跑时被测试客户端自己的 600 s 超时打断——服务端仍在为已经放弃的
客户端生成（见下面的待办），卡温也到了 46 °C。下一轮从 `tools/protocol_check.py --slots on` 与
`tools/answer_matrix.py --runs 1 --max-tokens 600` 接着跑。

发布时发现的两个待办（不在这一版改）：

- **非流式请求的客户端断开不会被感知**：客户端放弃后卡还在继续生成（日志里出现过 7277 / 5028 token
  的"没人接收"的生成，最长一条 6 分钟）。llama.cpp 在这种情况下会 abort。修法要么在生成过程中探测
  连接是否被对端关闭，要么在部署里设 `--max-new-tokens-cap`。
- `docs/server.md` §4.3 的两张表里，`top_k 20` 一行的结论（截断候选不能避免绕圈）样本只有 1–2 次，
  换温度/换任务前应重跑。

## v1.2.1 — 2026-11-29

把 token 计数做成精确的：`input_tokens` / `count_tokens` / 超窗 400 的判断，
与真实 `usage.prompt_tokens` 现在逐 token 相同。

### 修复

- **`input_tokens`、`/v1/messages/count_tokens`、上下文预算用的估算与真实值不一致**（实测偏小 39–108 token）。
  原因是估算只数了服务端自己拼的文本，而 runtime 会把默认 system 块与生成引导另外补上再编码。
  现在不再猜差值：每次生成后从 `tokenizer_callback` 里还原 runtime 实际编码的字符串形状
  （`pre + 我们的文本 + post`，加上一段单独编码的 61 token），按 thinking × 是否带工具四种组合分别记下，
  估算时拼同样的字符串再数一遍 —— 与 runtime 数的是同一个字符串。
  服务启动时先用真实请求链路（`prepare_chat` → 槽位 → `generate`）跑 4 条 1 token 的小请求把口径标定好，
  所以第一条真实请求就是准的；之后每条生成都会重新校正，形状变化会打日志。
- **`usage.prompt_tokens` 的取值口径**：优先用 runtime 报的 `n_input_tokens`（槽位续接时加上卡上已缓存的
  前缀），其次 `prefill+reuse`，最后才是 tokenizer 回调的最大值。原来以回调最大值为准，
  而 runtime 会分几次调用它（先 system 块、再本轮文本），把其中一段当成整段会算错。

### 新增

- `GET /props` 的 `prompt_accounting`：当前标定出来的 `shape_pre_bytes_*` / `shape_post_bytes_*` /
  `shape_extra_*` 与差值兜底 `overhead_*`，排查计数问题直接读这里。
- `tools/token_count_check.py`：七种 prompt 形状（普通、长 system、多轮、带工具、开思考、
  工具+思考、中文）逐个比较估算与真实值，要求 `diff=+0`。
- `tools/protocol_check.py` 增加三项断言：`input_tokens == usage`、`count_tokens == usage`、
  `thinking-on token count`（验收从 24 项变成 27 项）。

### 已知代价（记进文档，未改）

- runtime 补的那部分（132 B 前缀 + 70 B 生成引导 + 61 token 的默认 system 块）与我们自己写的 ChatML
  重复了一遍，每轮白花这些 token。计数与预算已经把它算进去；要真正去掉需要改
  `compose_spark()` 与 `set_chat_template` 的分工并重跑整套验证。

## v1.2.0 — 2026-11-29

对着 llama.cpp 的 llama-server 把对外协议过了一遍，并修掉一个真 bug：思考通道的标记常量写错，
导致开着思考时 `content` 永远是空的。顺带补上 Anthropic Messages、token 计数、`/props` 这些
llama.cpp 已经有、这边缺的接口。验收：`tools/protocol_check.py` 24 项通过（含 `--slots on`
的多轮槽位续接），`tools/agent_check.py`（思考 on + 流式 + 两轮工具调用）与
`tools/slot_think_check.py` 通过。模型行为类的旧数字要重测，见本节末尾"待重测"。

### 修复

- **思考通道标记写错，导致开思考时 `content` 永远为空**：`server/cpp/app.cpp` 里的思考开/闭标记常量是
  `" thinking"` 和 `" response"`，而模型和官方模板用的是 `&lt;think&gt;` / `&lt;/think&gt;`。
  后果不止一处：切分器永远找不到思考结束标记，整段输出（含正式回答）都进 `reasoning_content`，
  `content` 是空串；关思考时拼在 prompt 末尾的生成后缀也是错的；多轮历史里回放 assistant 消息、
  以及 KV 槽位按文本前缀续接，都对不上卡上的原始文本。
  修正后 `tools/protocol_check.py` 的 `reasoning split`、`anthropic thinking`、多轮槽位续接全部通过，
  实测同一条 prompt 的思考段与答案段分别落在 `reasoning_content` 与 `content` 里。
- **`tool_choice:"none"` 仍会把工具定义写进 system**：现在这种请求不带工具说明，模型不会再去调工具。
- **错误体补齐 OpenAI 字段**：`error.param`（null）与 `error.code`（无值时为 null）。超窗错误带
  `code: "context_length_exceeded"`。
- **`logprobs` 字段名对齐 OpenAI/llama.cpp**：`id` / `token` / `bytes` / `logprob` / `top_logprobs`，
  去掉自造的 `token_id`。
- **`/v1/responses` 流式补全**：先发 `response.in_progress`；思考段作为 `reasoning` item 和
  `response.reasoning_text.*` 事件输出（原来直接丢弃）；被 `max_output_tokens` 截断时
  `status:"incomplete"` + `incomplete_details`；`output` 数组按 `output_index` 排序；出错时发
  `error` 事件而不是静默收尾。`model` 回显请求里的值。
- CORS 放行 `anthropic-version` / `anthropic-beta`。

### 新增

- **Anthropic Messages API**：`POST /v1/messages`（流式 + 非流式）与 `POST /v1/messages/count_tokens`。
  `system`、内容块（`text` / `tool_use` / `tool_result` / `thinking` / `image`）、`tools[].input_schema`、
  `tool_choice`（`auto/any/none/tool`）、`stop_sequences`、`thinking:{type:enabled|disabled}` 都有映射；
  响应给出 `thinking` / `text` / `tool_use` 块、`stop_reason`（`end_turn`/`max_tokens`/`tool_use`/
  `stop_sequence`）和 `usage.cache_read_input_tokens`。流式按 Anthropic 的事件流（`message_start` →
  `content_block_start/delta/stop` → `message_delta` → `message_stop`，不带 OpenAI 的 `[DONE]`）。
  实现方式与 llama.cpp 相同：转换后复用同一条 chat 链路，所以三种协议共享采样、排队与 KV 槽位。
- **token 计数端点**：`/v1/chat/completions/input_tokens`、`/v1/responses/input_tokens`、
  `/tokenize`、`/detokenize`（用模型自带词表，不做生成）。
- **`GET /props`**：模型路径、上下文长度、词表大小、槽位数、默认采样值；**`GET /v1/health`** 作为
  `/health` 的别名。
- **响应带 `timings` 对象**（`prompt_n/prompt_ms/prompt_per_second/predicted_n/...`），字段名与
  llama.cpp 一致；流式在收尾块和 usage 块上给出。原有的 `usage.prefill_ms` 等字段保持不变。
- **`reasoning_format` 默认改为 `deepseek`**（思考进 `reasoning_content`），与 llama.cpp 的
  `--reasoning-format auto` 一致；`--reasoning-format none` 或请求级 `reasoning_format:"none"` 回到
  旧行为。非法取值会被纠正并写日志。
- `tools/agent_check.py`：Agent 用法端到端检查（思考开着 + 流式 + 两轮工具调用回放）。
- 版本号收敛到一处（`app.cpp` 的 `SPARK_SERVER_VERSION`，本次为 `1.2.0`）：响应头 `Server:`、
  `GET /props` 的 `version`、`/v1/models` 的 `meta.server_version` 都读它。`system_fingerprint`
  同步更新，因为提示词模板里的思考标记变了。

### 重构

- `endpoints.cpp`：把"解析参数 → 组装提示 → token 预算 → grammar"抽成 `prepare_chat()`，
  OpenAI / Responses / Anthropic 三条协议路径共用；`responses_to_chat()` 独立出来，
  `/v1/responses` 与它的 `input_tokens` 走同一份转换。

### 待重测（下列数字来自修正前）

- `docs/benchmarks.md` 和 `docs/server.md` §4.1/§4.3 的模型行为数字是在错误的思考标记下测出来的：
  prompt 与模型自带的 `chat_template` 不一致，引用前要重跑。
- 已经重跑过的两项：`--thinking-grammar` 的对照结论不变（换成真正的思考结束标记后，grammar on/off
  仍然逐字节相同，84 token、`content` 空），所以"只思考不作答"确实是模型/运行时行为；
  但 §4.1 表里"关思考就能写出代码"这一行反了 —— 现在 thinking off 的 fib 输出变成 139 token 的复述，
  没有出现 `def fib`。这条以前是靠错误后缀 `" response"` 侥幸得到的，不能作为推荐配置。
- 新增 `tools/slot_think_check.py`：开思考 + 长 system 的两轮对话，第二轮复用前缀 1601 token、
  答案正确；不回放 `reasoning_content` 时退回冷启动，结果仍正确。
  最终二进制上：`tools/protocol_check.py` 22 项通过、`tools/agent_check.py`（思考 on + 流式 +
  两轮工具调用）通过、`tools/slot_think_check.py` 通过。
- `/v1/completions` 补上流式（`text_completion` 分片 + `stream_options.include_usage`）。
  之前客户端传 `stream:true` 会拿到一个整包 JSON，是协议错误。
- 排队满时各协议用各自的错误体回 429（Anthropic 路径此前会连着写两份响应）。

### 新增（默认关闭）

- **`--thinking-grammar on|off`**（请求级 `chat_template_kwargs.thinking_grammar`）：thinking 开启时下发
  `structural_tag`，要求"思考段 → 思考结束标记 → 自由回答"，用于减少 `content` 为空的轮次。
  **在 RK1828 + 1.2.0 运行时上实测无效，因此默认关闭**：语法引擎会屏蔽 EOS，但只作用于最终格式段，
  思考段里模型仍然可以直接选 EOS。现象与复现见 `docs/server.md` §4.3；开关保留，换固件后可直接重试。

### 修复

- **`--params-file` 可以单独启动**：不再强制先给 7 个位置参数；JSON 里的同名字段覆盖命令行。
  新增 `--print-config`，解析完配置后打印最终生效值并退出，不加载模型，便于检查 params-file。
- **API key 改为精确匹配**：只接受 `Authorization: Bearer <key>`（scheme 不区分大小写）或
  `X-API-Key: <key>`；旧实现用子串匹配，`Bearer x<key>x` 也能通过。配置里的 key 会先去掉首尾空白。
- **`top_k` 关闭时的候选上限不再取决于 `top_p`**：客户端按 OpenAI 默认传 `top_p=1.0` 时不再退回整表排序。
  同一 prompt、同样生成 63 token，从 39 ms/token 降到 22 ms/token；默认采样值与默认路径的输出不变，
  `tools/protocol_check.py` 13/13 通过。
- 新增 `tools/cap_check.cpp`：不加载模型，单独验证候选上限的算术（常见分布被裁掉约 1e-7，
  重尾 1e-4，分布极平时扩到整表）。机制见 `docs/server.md` §4。

### 重构

- `server/cpp/main.cpp`（约 3200 行）按职责拆成六层：`app.*`（配置/全局状态/指标/工具）、`prompt.*`（Spark 模板）、
  `openai.*`（请求参数与 grammar）、`stream.h`（文本流通道分离）、`sse.h`（两种 SSE 出口）、`endpoints.*`
  （HTTP 端点与路由），`main.cpp` 只保留启动与命令行。对外接口与行为不变：
  `tools/protocol_check.py` 13/13，补充端点冒烟 10/10。


## v1.1.0 — 2026-11-27

面向 Agent 客户端的协议对齐、`/v1/responses` 和 4 槽 KV 复用。数字仍来自真机（OrangePi5Max + RK1828，固件 1.2.0）。

### 新增

- **流式工具调用按 OpenAI 规范增量下发**：首片带 `index/id/type/function.name`（`arguments` 为空串），
  后续片只带 `index` + `arguments` 片段；工具标记不再漏进 `content`，有调用时非流式 `content` 为 `null`。
  工具解析只作用于答案通道（`reasoning_content` 里转述的工具语法不会被误判）。
  `content`/`reasoning_content` 里的模板标记在开启槽位时不做裁剪（见下面"KV 槽位"）。
- **`tool_choice` 生效**：`required`、`{"type":"function","function":{"name":...}}` 用 `structural_tag`
  约束工具调用外层结构（可用 `--tool-grammar on|off` 关闭）；`parallel_tool_calls:false` 会在工具说明里
  加"只发一个调用"的约束。
- **`/v1/responses`**（流式 + 非流式）：`instructions`、`input`（字符串或 item 数组）、扁平 `tools`、
  `max_output_tokens`、`reasoning.effort`、`text.format`；事件包括 `response.created`、
  `response.output_item.added/done`、`response.output_text.delta/done`、`response.function_call_arguments.delta/done`、
  `response.completed`。DeepSeek Harness 的 `openai-responses` 路由可直接接。
- **`/v1/embeddings`**：词嵌入表均值池化 + L2 归一化（本模型 2560 维）。只是近似嵌入，不是训练过的
  embedding 模型，够做粗粒度检索/去重。
- **HTTP 细节**：支持 chunked 请求体；`OPTIONS` 带 `Allow-Methods/Allow-Headers/Max-Age`；
  `/health`、`/healthz` 不要求 api-key（其余端点仍校验）。
- **`/v1/models` 元数据**：补 `properties.context_length`、`capabilities`、`supported_parameters`、
  `system_fingerprint`，`meta` 里带 KV 槽位配置与 `kv_reuse_probe`。
- **KV 槽位分页（`--kv-slots 4`）**：每个会话的 KV 存成主机内存镜像（`/run/rk1828-kv`，11G tmpfs），
  卡上只放活跃槽。命中条件是"新提示词以该槽的上次提示词 + 原始生成文本开头"，命中后只送新增的一轮；
  卡上是别的槽时先存后 load；未命中且槽满按 LRU 清理；单槽 2560 MB、总量 10240 MB 预算，超出丢镜像。
  启动时做一次 save→load→续接自检，runtime 不支持就自动关闭槽位。
- **FIFO 排队**：请求按到达顺序拿卡（标准 `std::mutex` 不保证公平）。
- **`tools/protocol_check.py`**：13 项协议验收（流式工具调用、`content=null`、`tool_choice`、`stop` 句中截断、
  `response_format` 400、chunked、CORS、`/v1/responses`、多轮槽位），支持 `--save` / `--compare`。

### 修复

- **每轮重设 chat template / 工具 / grammar 会清空 runtime 的 KV**，导致 `load_kvcache` 后 `n_reuse_tokens`
  恒为 0。现在这些设置只在内容变化时下发，KV 复用才成立（同一会话第二轮 prefill 1214 → 18 token）。
- `stop` 从"只看输出末尾"改成整段任意位置匹配，跨 SSE 片段也能命中。
- `tool_call.id` 改为全请求唯一（`call_<seq>_<12hex>`）。
- prompt 预算改用真实词表计数，超窗返回 400 + `context_length_exceeded`，不再按字符数估算。
- `include_usage` 的尾块改为 `choices: []` + `usage`（OpenAI 规范）。
- `response_format` 未知 `type` 返回 400；思考模式下用 `structural_tag` 把思考段和约束段合成一份 grammar。
- 带 `tools` 时放宽复读熔断（工具参数里重复的键/括号不再误触发）。

### 实测

- 协议验收 13/13 通过（槽位开、关各跑一遍）。
- 多轮 KV：同一会话第二轮 `reuse=1214, prefill=18`；A/B 两个会话交替切换答案正确；槽位开/关的贪心输出
  逐字节一致。
- 镜像大小 ≈ 78 MB + 31 KB/token（1.2k token 约 110 MB，5.9k 约 261 MB，64K 约 2.4 GB）；
  保存 0.4–1.0 s，加载约 0.2 s（tmpfs）。
- 滑窗 KV 的续接点必须正好在镜像末尾；截断到中间位置需要 checkpoint，1.2.0 默认策略下会报
  `can not find the kvcache_checkpoint`。

### 已知限制

- 单 session，推理仍严格串行；4 个槽位解决的是会话切换的重复 prefill，不是并行推理。
- 槽位命中要求客户端原样回放上一轮的 `content` 与 `reasoning_content`；回放不一致会冷启动（结果正确，只是慢）。
- 工具调用轮次如果客户端回放的 `tool_calls` 重新序列化后与原始生成文本不一致，也会冷启动。
- `/v1/embeddings` 是均值池化近似，不保证语义效果。

## v1.0.0 — 2026-11-10

首个公开发布版本。全部数字来自真机（OrangePi5Max + RK1828 M.2，固件 1.2.0）。

### 新增

- **`server/`：OpenAI 兼容推理服务**（C++11，单文件级依赖）
  - 端点：`/v1/chat/completions`（非流式与 SSE 流式）、`/v1/completions`、`/v1/models`、`/v1/models/{id}`、
    `/health`(+HEAD)、`/healthz`、`/metrics`(Prometheus)、`/stats`、`/v1/slots`、
    `/slots/{id}/pause|resume|interrupt`、`/slots/{id}/kvcache/save|load`、`/v1/kvcache/save|load`、CORS 预检
  - 请求参数：`messages`（含 `system/user/assistant/tool` 角色与 `assistant.tool_calls` 历史）、
    `stream`、`stream_options.include_usage`、`max_tokens`/`max_completion_tokens`/`n_predict`、
    `temperature`、`top_p`、`top_k`、`frequency_penalty`、`presence_penalty`、`repeat_penalty`、`stop`、`seed`、
    `logprobs` + `top_logprobs`、`logit_bias`、`tools` + `tool_choice` + `parallel_tool_calls`、
    `response_format`(`text`/`json_object`/`json_schema`，走 runtime grammar)、
    `reasoning_format=deepseek`(`reasoning_content` 分离)、`reasoning_effort`、
    `chat_template_kwargs.{thinking,enable_thinking,thinking_effort_inject}`
  - 语义细节：`n>1` 明确返回 400；队列超过 `--max-queue` 返回 429 + `Retry-After: 2`；
    模型未就绪 503；连接过多 503；`finish_reason` 用"采样器是否选中 EOS"判截断（避开 runtime 的 off-by-one）
  - 复读防线：三层熔断（token 级周期 / token 级 8-gram / 文本级长块），旋钮
    `--veto-period-max`、`--ngram-len`、`--ngram-ban-at`、`--loop-max-occurrences`、`--veto-limit`、`--fuse-off`；
    `usage` 里回显 `degeneration_veto/loop/guard`
  - 健壮性：客户端硬断开不影响服务；输出里的非法 UTF-8 做修复与跨片段续接，出站 JSON 一律 `replace` 模式
- **`convert/`：转换流水线**
  - `run_conversion.sh` 一键：GRQ(w4a16/group32) 导出 ONNX + `.tokenizer.gguf` + `.embed.bin` → RKNN
    （`--ctx` 与 `--kv int4|int8|fp16` 可选）
  - `export_rknn.py` 暴露 KV 档位、`llm_head`、tie-embedding、`seq`、`core_num` 等旋钮
  - `build_datasets.sh` 从公开数据集重建 884 条校准集与 392 条留出集；`quant_eval_grq.py` 量化质量自检
  - `render_chat_template.py` + `check_chat_template.py`：与官方模板做**逐字节**一致性比对（8/11 一致，其余为有意偏差）
- **`deploy/`：常驻化**：systemd 单元模板（`Restart=always`、优雅 SIGTERM 收尾）、20 s 健康守护 timer
  （含"模型加载期不累计失败"的防自激设计）、`/etc/rk1828-spark.env` 集中配置、`start.sh` 包装、`install_service.sh`
- **`tools/`：19 个验证脚本**（评测、复读专项、长上下文阶梯、十一阶段压力、KV 策略扫描、温度采样等）
- **`docs/`：build / conversion / server / chat_template / benchmarks / testing / troubleshooting**

### 实测（详见 `docs/benchmarks.md`）

- 上下文：`ctx 73728` 档位可用（单次 prefill 53,166 token / 115.6 s，needle 命中）；int4 KV 硬上限 ≈ 79,900 token
- 性能：decode 50–52 tok/s（短上下文）；prefill 647 → 788 → 685 tok/s（88 / 4.3k / 14.8k token）
- 精度：392 题留出集 99/332 = 29.8 %；GRQ w4a16 与 bf16 top-1 一致率 96.16 %
- 复读：392 题真实复读 0 条；对抗性 48 组 runaway 2（均为 prompt 明确要求重复）
- 压力：31 项套件失败 1（模型行为，非服务缺陷）
- KV 精度 A/B：int4(28.0 %) 不比 fp16(26.0 %) 差 → 长上下文场景直接用 int4

### 修复

- **system 消息此前不会进入模型**：RKNN3 1.2.0 的 `rknn3_session_set_chat_template()` 不吃 `system_prompt`，
  客户端 `system` 被静默丢弃（`role:"developer"` 也一律降级成 user）。新增 `--system-in-prompt on`（默认）——
  整段 ChatML 由服务端拼进 prompt 文本，`tools/sysprobe.py` 从 1/6 变 6/6，`prompt_tokens` 开始包含 system。
  同时 `role:"developer"` 归入 system、遗留 `role:"function"` 归入 tool。
  详见 `docs/troubleshooting.md` §12、`docs/server.md` §4.2、`docs/benchmarks.md` §6.2。
- `finish_reason` 判截断改用"采样器是否选中 EOS"（避开 runtime 的 off-by-one，`max_tokens=64` 现在报 `ct=63/length`）。

### 已知限制

- 单 session 串行；`n>1` 拒绝；`beam_search`、多模态输入、`/v1/embeddings`、audio、异步重叠取样未实现
- `llm_head` 的 w6a16 在 RKNN3 1.2.0 上匹配失败（`Match llm_head with 'auto' failed`），输出头实际按 w4a16 编译
- `thinking on` 时模型可能"只复述不作答"（`fib_probe` 命中 2/6）；同一送达方式下 thinking on 在留出集 32 % vs thinking off 16 %
