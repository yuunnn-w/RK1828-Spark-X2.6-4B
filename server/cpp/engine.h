// SPDX-FileCopyrightText: 2026 yuunnn-w
// SPDX-License-Identifier: GPL-3.0-only
// 本文件属 RK1828-Spark-X2.6-4B 项目；许可证见 LICENSE（GPL-3.0）与 NOTICE（第三方部件）。
// engine.h — RKNN3 Spark 推理引擎封装（常驻 session + 自定义采样 + 复读熔断）
#ifndef _RKNN_SPARK_ENGINE_H_
#define _RKNN_SPARK_ENGINE_H_

#include <stdint.h>
#include <string>
#include <unordered_map>
#include <vector>

#include "Tokenizer.h"
#include "rknn3_api.h"

// 流式文本出口（HTTP 层实现，用于逐 token 推送 SSE）
struct TextSink {
  virtual ~TextSink() {}
  // 返回 false 表示对端已断开，需要尽快停止生成
  virtual bool on_text(const std::string& piece) = 0;
};

struct GenRequest {
  std::string system_prompt;   // 完整的 system 块（含 Spark 控制标记）
  std::string prompt_prefix;   // 用户轮起始标记
  std::string prompt_postfix;  // 生成引导（思考开标签或思考闭标签）
  std::string text;            // 本轮文本（多轮历史已串在里面）

  // 缺省值与服务端生产默认一致；各端点都会用 apply_gen_params 覆盖，这里只保证单独使用时行为合理
  int   max_new_tokens = 0;
  float temperature = 1.0f;
  int   top_k = 0;
  float top_p = 0.95f;
  float repeat_penalty = 1.0f;
  float frequency_penalty = 0.0f;
  float presence_penalty = 0.0f;
  long  seed = -1;

  bool thinking = false;
  // 这次生成是从思考段开始的（由提示词组装层判定，不是猜 thinking 参数）。为真时引擎跟踪
  // 思考段/答案段的边界，过边界就把复读检测重新起算——否则思考段里攒下的复述会把刚开头的
  // 正文直接截断（实测只剩半句）。
  bool thinking_channel = false;
  // 在跟踪到边界的前提下，还要"这一轮还在思考段里却即将结束时补一个思考结束标记"，让模型进入
  // 答案段。只对"客户端会消费 content"的请求置位（思考分离开着）；原始文本请求
  // （reasoning_format=none、/v1/completions）不补，服务端不替模型写标记。
  bool force_answer_close = false;
  int thinking_budget = 0;  // >0：思考段最多这些 token，到量同样强制闭合（0 = 不设上限）
  std::string role;   // "user" 或 "tool"（runtime 需要它来判断这一轮是什么）
  bool use_runtime_sampler = false;  // true = 用 runtime 内置采样（不做熔断）

  std::vector<std::string> stop_strings;
  int  timeout_ms = 0;               // 0 = 不限
  bool want_logprobs = false;
  int  top_logprobs = 0;                  // >0：每个生成 token 额外给 top_logprobs 条候选
  std::vector<int32_t> logit_bias_ids;    // OpenAI logit_bias（key 是 token id 的十进制字符串）
  std::vector<float> logit_bias_vals;

  bool          use_grammar = false;
  std::string   grammar_str;
  int           grammar_type = 0;  // rknn3_grammar_type
  bool          use_tools = false;
  std::string   tools_json;
  // tool_choice 需要语法约束时为真："required" 或指定函数名 → 下发 Spark 工具调用 structural_tag
  bool          force_tool_grammar = false;
  std::vector<std::string> allowed_tools;  // 约束里允许出现的工具名（空 = 任意合法名）

  // KV 槽位续接：cached_prefix_tokens > 0 表示卡上已缓存该 prompt 的前缀，不清 KV、不重算
  int cached_prefix_tokens = 0;
  bool keep_kv_after = false;  // 生成结束后不清 KV（槽位模式：由调用方保存/换入下一个会话）
  // 带工具时放宽复读熔断：工具参数里重复的键/括号会触发 n-gram 与长块检测
  bool relax_guard = false;
};

struct TokenProb {
  int   token_id;
  float logprob;
};

struct GenResult {
  std::string text;
  long prompt_tokens = 0;        // runtime 报告的本次 prefill token 数（含复用部分）
  long reused_tokens = 0;        // runtime 从卡上 KV 复用的 token 数
  long completion_tokens = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  std::string finish_reason;   // stop | length | tool_calls | error
  std::string stop_string;     // 命中的 stop 串（Anthropic 的 stop_sequence 要回真实值）
  int  veto_hits = 0;
  int  loop_hits = 0;      // 文本级长块复读检测命中次数
  bool degeneration_guard = false;  // 触发了复读熔断并强行收尾
  bool answer_forced_close = false; // 思考段没闭合，服务端补了思考结束标记（否则这一轮没有正文）
  long thinking_tokens = 0;         // 落在思考段里的生成 token 数
  bool client_gone = false;
  int  ret = 0;
  std::vector<std::vector<TokenProb> > logprobs;  // 每个生成 token 的 top-N
  std::vector<int32_t> gen_tokens;               // 实际生成的 token id 序列
  long kv_total_tokens = 0;      // runtime 报告的当前 KV 总 token 数（镜像真实长度）
  long runtime_reused_tokens = 0;  // runtime 自己报告的 n_reuse_tokens（未加工）
  std::vector<int32_t> prompt_token_ids;  // runtime 自己的 prompt token id（st.input_tokens 的副本）
  bool prompt_ids_suffix = false;         // true = 该 ids 只是本次新增的后缀（KV 复用时）
};

struct EngineConfig {
  std::string model_path;
  std::string weight_path;
  std::string tokenizer_path;
  std::string embed_path;
  std::string safetensors_path;
  std::string device_id;      // 空 = 第一个设备
  uint32_t    core_mask = 0xff;
  int         max_context_len = 0;  // 0 = 用模型自带
  std::string logits_name = "logits_gathered";
  // 思考结束标记的字面串（由调用方从模板常量传入）。引擎据此找到它的单 token id，
  // 才能在"思考段还没闭合就要收尾"时补上这个标记，让模型进入答案段。留空 = 这条兜底不启用。
  std::string think_close_tag;
  int         veto_period_max = 400;
  int         veto_limit = 6;
  int         penalty_window = 512;
  int         loop_window_bytes = 120;   // 文本级长块复读检测窗口
  int         loop_check_min_bytes = 420;
  int         loop_check_stride_bytes = 64;
  int         loop_max_occurrences = 3;
  // token 级 n-gram 复读检测：判据是"一段足够长的文字被原样重复"，不是"某个短句式出现了很多次"。
  // 窗口从 8 提到 32、次数从 3 降到 2 的原因是实测：开放性长文本里模型会反复复用四五个字的短语
  // （人格腔调、"不对，再想想"这类自我修正），8-gram 出现 3 次很容易误判成循环并把整轮打断；
  // 而真循环一定会重复较长的片段，32-gram 两次就能抓到。证据与复核见 docs/server.md §3 与 tools/fuse_audit.py。
  int         ngram_len = 32;
  int         ngram_ban_at = 2;      // 同一个 n-gram 闭合到这么多次就禁止续写
  int  kvcache_policy = -1;   // -1=不设置(用 runtime 默认)；0=RECURRENT 1=NORMAL 256=SAVE_CHECKPOINT
  long kv_n_keep = 0;         // RECURRENT 下保留的 cache 数（有 system prompt 时 runtime 会自行取用）
  long kv_n_keep_aligned = 0;
  // SAVE_CHECKPOINT 策略（滑窗/线性注意力模型）：复用点必须落在 checkpoint 网格上
  int  kv_ckpt_start = 0;
  int  kv_ckpt_interval = 128;
  int  kv_ckpt_count = 0;     // 0 = 按 max_context_len/interval 自动算
  int  kv_align_cfg = 0;      // 复用/截断对齐：0=自动(32；checkpoint 策略用 interval)，可强制（滑窗模型常用 128）
};

class Engine {
public:
  Engine();
  ~Engine();

  int init(const EngineConfig& cfg);
  void shutdown();

  bool ready() const { return m_ready; }
  int  kv_align() const { return m_kv_align; }
  int  model_max_ctx() const { return m_max_ctx; }
  const std::string& model_type() const { return m_model_type; }
  int  vocab_size() const { return m_vocab_size; }
  int  think_close_token_id() const { return m_think_close_id; }
  std::string token_piece(int id) const { return m_tokenizer ? m_tokenizer->TokenToPiece(id) : std::string(); }

  // 用真实词表统计一段文本的 token 数（主机侧，不上卡）；用于 prompt 预算与 KV 槽位前缀匹配
  int count_tokens(const std::string& text) const;
  // 把文本编码成 token 序列（用于槽位前缀指纹）；n_max 为上限
  int encode_tokens(const std::string& text, std::vector<int32_t>& out) const;
  // prompt 计数口径 = 主机分词器数自己的文本 + runtime 在两侧补的部分（默认 system 块、生成引导、
  // 注册工具时还要多一段）。后者用每次生成后 runtime 报的权威长度反推，按
  // (thinking, use_tools) 四种组合分别标定；没标定过的组合退化为只算自己的文本（会偏小）。
  long prompt_estimate(const std::string& text, bool thinking, bool tools) const;
  // 下标 = (thinking?1:0)*2 + (tools?1:0)；未标定过返回 -1，形状未知返回空串
  long prompt_overhead(int idx) const { return m_prompt_overhead[idx]; }
  std::string prompt_shape_pre(int idx) const { return m_shape[idx].pre; }
  std::string prompt_shape_post(int idx) const { return m_shape[idx].post; }
  long prompt_shape_extra(int idx) const { return m_shape[idx].extra; }
  // 把 token 序列的 [from,to) 段还原成文本（用于 KV 截断后续写）
  std::string decode_range(const std::vector<int32_t>& ids, int from, int to) const;
  // 词嵌入表的均值池化 + L2 归一化（近似嵌入，不是训练过的 embedding 模型）
  bool embed_mean(const std::string& text, std::vector<float>& out) const;

  // 生成一次；线程安全由调用方保证（同一时刻只允许一个 generate）
  int generate(const GenRequest& req, GenResult& out, TextSink* sink);

  // KV cache / slot 控制（与官方 rkllm3-server 的 API 面对齐）
  int clear_kvcache();
  int save_kvcache(const std::string& path);
  int load_kvcache(const std::string& path);
  // 把卡上的 KV 截断到前 n_tokens 个 token（RKNN3_KVCACHE_KEEP_N_TOKENS）
  int truncate_kvcache(uint32_t n_tokens);
  // 这次请求会不会改动会话级设置（chat template / 工具 / grammar）。
  // 实测这类改动会让 runtime 顺手重置 session，卡上的 KV 一起没了：日志里见过
  // "slot 1 hit: prefix 52878 tokens" 之后 state 报 total=3435 —— 上一段的上下文
  // 实际上已经被丢掉，而 usage 还按 52878 记账。槽位续接之前必须先问这一句。
  bool session_state_changes(const GenRequest& req) const;
  int stop_generation();
  int pause_session();
  int resume_session();

 private:
  static int cb_tokenizer(void* ud, const char* text, int32_t len, int32_t* tokens, int32_t n_max);
  static int cb_embed(void* ud, int32_t* tokens, uint64_t n, void* embed, uint64_t len);
  static int cb_sampling(void* ud, float16* logits, char* logits_name);
  static int cb_result(void* ud, RKLLMResult* result, LLMCallState state);
  static int cb_input(void* ud, rknn3_tensor* tensors, uint32_t n, LLMInputCallbackParam param);
  static int cb_output(void* ud, rknn3_tensor* tensors, uint32_t n, LLMOutputCallbackState state);

  int sample_token(const float16* logits, int V);
  void update_bans();
  // 这一轮还处在思考段里，但接下来就会没有正文了：四种情况成立就返回真（调用处已排除
  // 答案段、没有可用标记、客户端断开、命中 stop 串、墙钟超时）。
  bool think_should_close(int tok) const;
  bool is_eos_token(int tok) const {
    if (tok == m_eos_id) {
      return true;
    }
    for (int i = 0; i < m_vocab.n_special_eos_id; ++i) {
      if (tok == m_vocab.special_eos_id[i]) {
        return true;
      }
    }
    return false;
  }
  // 从词表里找思考结束标记的 token id（必须是单 token，否则补不出来）
  void resolve_control_tokens();
  // 思考段 -> 答案段的边界：复读检测的状态在这里重新起算
  void enter_answer_channel(bool forced);
  uint64_t gram_hash(int candidate) const;
  void note_text(const std::string& piece);
  // 用 runtime 报的权威 prompt 长度反推它补上的部分（见 prompt_estimate）
  void calibrate_prompt(const GenRequest& req, long auth);

  EngineConfig m_cfg;
  rknn3_context m_ctx = 0;
  rknn3_session* m_sess = NULL;
  rknn3_llm_config m_llm_config;
  Tokenizer* m_tokenizer = NULL;
  float16* m_embed = NULL;
  size_t m_embed_size = 0;
  int m_embed_fd = -1;
  int m_embedding_dim = 0;
  int m_vocab_size = 0;
  void* m_rope_map = NULL;
  size_t m_rope_size = 0;
  int m_rope_fd = -1;
  struct RopeCache {
    const uint8_t* data;
    int shape[5];
    int dtype;
  };
  RopeCache m_rope[4];
  std::string m_rope_names[4];
  rknn3_tensor* m_input_tensors = NULL;
  int m_n_input_tensors = 0;
  std::vector<int32_t> m_ext_input_idx;
  rknn3_tensor m_output_tensors[1];
  int m_n_output_tensors = 0;
  VocabInfo m_vocab;
  bool m_grammar_ready = false;
  int m_max_ctx = 0;
  int m_kv_align = 32;
  int m_eos_id = 1;
  int m_linefeed_id = -1;
  int m_think_close_id = -1;  // 思考结束标记的 token id；-1 = 词表里没有单 token 形态，兜底不启用
  bool m_ready = false;
  std::string m_model_type;

  // 每请求状态
  GenRequest m_req;
  GenResult* m_res = NULL;
  TextSink* m_sink = NULL;
  std::vector<int32_t> m_hist;   // prompt + 已生成
  std::vector<int32_t> m_gen;    // 仅已生成
  size_t m_gen_base = 0;         // 复读检测只看 m_gen 的这一段之后（进入答案段时重置）
  std::vector<int32_t> m_banned;
  std::unordered_map<uint64_t, int> m_ng;   // 本次生成里 n-gram 出现次数
  std::vector<int16_t> m_cnt;
  std::vector<int32_t> m_touched;
  std::vector<float> m_lb;              // logit_bias 增量表（按 vocab 大小，只清 touched）
  std::vector<int32_t> m_lb_touched;
  std::string m_pending_utf8;     // 半截 UTF-8 续接缓冲
  bool m_client_gone = false;
  bool m_force_stop = false;
  bool m_deadline_hit = false;
  bool m_stop_hit = false;
  bool m_eos_emitted = false;  // 采样器自己选中了 EOS（区分"自然收尾"与"被 max_new_tokens 截断"）
  // 思考段/答案段边界（每请求）：生成开始时模型处在哪个通道，由 prompt 的生成引导决定
  bool m_think_open = false;
  bool m_answer_forced = false;  // 本次已经补过一次思考结束标记，不再补第二次
  long m_think_tokens = 0;
  size_t m_loop_base = 0;        // 复读检测从 m_out 的这个位置起算（进入答案段时重置）
  int m_veto_hits = 0;
  int m_loop_hits = 0;
  size_t m_next_loop_check = 0;
  long m_t0 = 0;
  long m_first_token_t = 0;
  long m_deadline = 0;
  std::string m_out;
  size_t m_sent_len = 0;    // 已推送给 sink 的字节数（stop 截断后不再补发）
  size_t m_stop_scan = 0;   // stop 串扫描水位
  int m_prompt_tok = 0;     // 单次 tokenizer 调用的最大 token 数（只作兜底，见 calibrate_prompt）
  std::string m_prompt_text;  // 上面那次调用收到的原文，用来还原 runtime 补上的部分
  // runtime 拿去编码的字符串形状：pre + 我们的文本 + post（默认 system 块、生成引导都在里面）
  struct PromptShape {
    std::string pre, post;
    long extra = 0;  // runtime 另外单独编码的那部分（与内容无关，实测各档位都是固定值）
    bool known = false;
  };
  PromptShape m_shape[4];
  long m_prompt_overhead[4] = {-1, -1, -1, -1};  // 形状还原不出来时按差值记
  std::string m_tmpl_sys, m_tmpl_pre, m_tmpl_post;  // 已下发的 chat 模板（变化才重设，避免重置 KV）
  bool m_tmpl_valid = false;
  std::string m_tools_sent;      // 已下发的工具定义
  std::string m_grammar_sent;    // 已下发的 grammar
  int m_grammar_type_sent = -1;
  std::string m_last_piece;       // 用于重复行检测
  int m_repeat_line_run = 0;
};

#endif
