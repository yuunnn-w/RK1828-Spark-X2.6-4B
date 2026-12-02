// SPDX-FileCopyrightText: 2026 yuunnn-w
// SPDX-License-Identifier: GPL-3.0-only
// 本文件属 RK1828-Spark-X2.6-4B 项目；许可证见 LICENSE（GPL-3.0）与 NOTICE（第三方部件）。
// endpoints.cpp — /v1/chat/completions、/v1/completions、/v1/responses、/v1/embeddings、运维端点与路由
#include "endpoints.h"

#include <cctype>
#include <sstream>

#include "anthropic.h"
#include "openai.h"
#include "prompt.h"
#include "sse.h"

static void err_json(ResponseWriter& w, int status, const std::string& msg, const std::string& type,
                     const std::string& code) {
  json e;
  e["error"]["message"] = msg;
  e["error"]["type"] = type;
  e["error"]["param"] = nullptr;
  e["error"]["code"] = code.empty() ? json(nullptr) : json(code);
  w.write_full(status, safe_dump(e), "application/json");
}

// 队列是否已满（各协议用自己的错误体回答）
static bool queue_full() { return g_waiting.load() >= g_max_queue; }

static bool reject_if_queue_full(ResponseWriter& w) {
  if (!queue_full()) {
    return false;
  }
  err_json(w, 429, "inference queue is full, retry later", "rate_limit_error", "");
  return true;
}

// 采样与生成长度的统一下发（chat / completions / responses 共用）
static void apply_gen_params(const ChatParams& cp, GenRequest& gr) {
  gr.max_new_tokens = cp.max_new;
  gr.temperature = cp.temperature;
  gr.top_k = cp.top_k;
  gr.top_p = cp.top_p;
  gr.repeat_penalty = cp.repeat_penalty;
  gr.frequency_penalty = cp.frequency_penalty;
  gr.presence_penalty = cp.presence_penalty;
  gr.seed = cp.seed;
  gr.thinking = cp.thinking;
  gr.use_runtime_sampler = g_cfg.use_runtime_sampler;
  gr.stop_strings = cp.stops;
  gr.timeout_ms = g_cfg.request_timeout_sec * 1000;
}

// OpenAI logprobs 的 bytes 字段是 token 的原始字节序列
static ordered_json bytes_json(const std::string& s) {
  ordered_json a = ordered_json::array();
  for (size_t i = 0; i < s.size(); ++i) {
    a.push_back((unsigned char)s[i]);
  }
  return a;
}

// llama.cpp 风格的 timings：不改变 OpenAI 标准字段，客户端/压测工具可直接读取
static json timings_json(const GenResult& r) {
  json t;
  t["prompt_n"] = r.prompt_tokens;
  t["prompt_ms"] = r.prefill_ms;
  t["prompt_per_token_ms"] = r.prompt_tokens > 0 ? r.prefill_ms / (double)r.prompt_tokens : 0.0;
  t["prompt_per_second"] = r.prefill_ms > 0 ? (double)r.prompt_tokens * 1000.0 / r.prefill_ms : 0.0;
  t["predicted_n"] = r.completion_tokens;
  t["predicted_ms"] = r.decode_ms;
  t["predicted_per_token_ms"] = r.completion_tokens > 0 ? r.decode_ms / (double)r.completion_tokens : 0.0;
  t["predicted_per_second"] = r.decode_ms > 0 ? (double)r.completion_tokens * 1000.0 / r.decode_ms : 0.0;
  return t;
}

// 送进 runtime 的完整文本（system/prefix/postfix 分开时也要算上）
static std::string full_prompt_text(const PromptParts& pp) { return pp.system + pp.prefix + pp.text + pp.postfix; }

// 用真实词表计数并夹紧生成预算；失败时填 msg/code，由调用方决定错误体形状
static bool check_prompt_budget(const PromptParts& pp, ChatParams& cp, std::string& msg, std::string& code,
                                long* out_tokens) {
  std::string full = full_prompt_text(pp);
  int max_ctx = g_engine.model_max_ctx();
  // 计数口径必须与 runtime 一致：主机分词器 + runtime 自己补的模板标记（prompt_estimate 里标定）
  long ntok = g_engine.prompt_estimate(full, cp.thinking, cp.use_tools);
  if (out_tokens) {
    *out_tokens = ntok;
  }
  if (max_ctx <= 0 || ntok <= 0) {
    return true;
  }
  if (ntok >= max_ctx - 8) {
    msg = "prompt is " + std::to_string(ntok) + " tokens, exceeding the loaded context window (" +
          std::to_string(max_ctx) + " tokens)";
    code = "context_length_exceeded";
    return false;
  }
  if (cp.max_new > 0 && (long)ntok + cp.max_new > (long)max_ctx - 8) {
    cp.max_new = (int)((long)max_ctx - 8 - ntok);
    if (cp.max_new < 1) {
      cp.max_new = 1;
    }
  }
  return true;
}

// 一份已经校验、组装好的 chat 请求；三套协议（OpenAI/Responses/Anthropic）共用
struct PreparedChat {
  ChatParams cp;
  PromptParts pp;
  GenRequest gr;
  std::string id;
  bool streaming = false;
  bool split_reason = false;
  long prompt_tokens = 0;
};

// force_split：Anthropic 必须把思考段单独成块，与 reasoning_format 配置无关
static bool prepare_chat(const json& body, bool force_split, PreparedChat& pc, int& status, std::string& msg,
                         std::string& code) {
  status = 400;
  code.clear();
  if (!body.is_object()) {
    msg = "request body must be a JSON object";
    return false;
  }
  if (!body.contains("messages") || !body["messages"].is_array() || body["messages"].empty()) {
    msg = "'messages' must be a non-empty array";
    return false;
  }
  pc.cp = parse_params(body);
  if (pc.cp.err) {
    msg = pc.cp.err_msg;
    return false;
  }
  if (body.contains("n") && body["n"].is_number() && body["n"].get<int>() > 1) {
    msg = "n>1 is not supported by this server (single NPU session per request); use n=1";
    return false;
  }

  // tool_choice=none 时不要把工具定义塞进 system，否则模型仍会尝试调用
  json tools_arg = (pc.cp.use_tools && body.contains("tools") && body["tools"].is_array())
                       ? body["tools"]
                       : json::array();
  bool inject_effort = (pc.cp.inject_effort >= 0) ? (pc.cp.inject_effort == 1) : g_cfg.thinking_effort_inject;
  pc.pp = compose_spark(body["messages"], pc.cp.thinking, g_cfg.system_prompt, tools_arg, pc.cp.effort,
                        inject_effort, g_cfg.system_in_prompt, pc.cp.forced_tool, pc.cp.require_tool,
                        pc.cp.single_tool);
  if (!pc.pp.ok) {
    msg = pc.pp.err;
    return false;
  }
  if (!check_prompt_budget(pc.pp, pc.cp, msg, code, &pc.prompt_tokens)) {
    return false;
  }

  GenRequest& gr = pc.gr;
  apply_gen_params(pc.cp, gr);
  gr.system_prompt = pc.pp.system;
  gr.prompt_prefix = pc.pp.prefix;
  gr.prompt_postfix = pc.pp.postfix;
  gr.text = pc.pp.text;
  gr.role = (pc.pp.last_role == "tool") ? "tool" : "user";
  gr.use_tools = pc.cp.use_tools;
  gr.tools_json = pc.cp.tools_json;
  gr.relax_guard = pc.cp.use_tools;
  gr.want_logprobs = pc.cp.want_logprobs;
  gr.top_logprobs = pc.cp.top_logprobs;
  gr.logit_bias_ids = pc.cp.lb_ids;
  gr.logit_bias_vals = pc.cp.lb_vals;
  bool think_grammar_on = (pc.cp.thinking_grammar >= 0) ? (pc.cp.thinking_grammar == 1) : g_cfg.thinking_grammar;
  if (build_runtime_grammar(body.contains("response_format") ? body["response_format"] : json(), pc.cp.use_grammar,
                            pc.cp.thinking, pc.cp.forced_tool, pc.cp.require_tool, g_cfg.tool_grammar,
                            think_grammar_on, gr.grammar_str, gr.grammar_type)) {
    gr.use_grammar = true;
  }

  // reasoning_format：deepseek/auto = 拆到 reasoning_content；none = 留在 content
  bool split = (g_cfg.reasoning_format == "deepseek");
  if (body.contains("reasoning_format") && body["reasoning_format"].is_string()) {
    std::string f = body["reasoning_format"].get<std::string>();
    split = (f == "deepseek" || f == "auto");
  }
  pc.split_reason = (force_split || split) && pc.cp.thinking;
  // 生成从思考段开始就要跟踪边界：过"思考段 -> 答案段"时复读检测重新起算，否则思考段里的
  // 复述会把刚开头的正文截断。补不补思考结束标记是另一件事，只对会拆出正文的请求做。
  gr.thinking_channel = pc.pp.gen_in_thinking;
  gr.force_answer_close = g_cfg.force_answer_close && pc.split_reason && gr.thinking_channel;
  if (pc.cp.force_answer_close >= 0) {
    gr.force_answer_close = gr.force_answer_close && (pc.cp.force_answer_close == 1);
  }
  gr.thinking_budget = (pc.cp.thinking_budget >= 0) ? pc.cp.thinking_budget : g_cfg.thinking_budget;
  pc.streaming = pc.cp.stream;
  pc.id = rand_id();
  return true;
}

// chat.completion 的 usage（流式与非流式相同）
static json chat_usage(const GenResult& res, const SlotPlan& plan, long t0) {
  json usage;
  usage["prompt_tokens"] = res.prompt_tokens;
  usage["completion_tokens"] = res.completion_tokens;
  usage["total_tokens"] = res.prompt_tokens + res.completion_tokens;
  usage["prompt_tokens_details"]["cached_tokens"] = res.reused_tokens;
  usage["prefill_ms"] = (long)(res.prefill_ms + 0.5);
  usage["decode_ms"] = (long)(res.decode_ms + 0.5);
  usage["e2e_ms"] = (long)((double)((long)getCurrentTimeUs() - t0) / 1000.0 + 0.5);
  usage["tokens_per_second"] =
      res.decode_ms > 0 && res.completion_tokens > 0 ? (double)res.completion_tokens / (res.decode_ms / 1000.0) : 0.0;
  if (plan.slot >= 0) {
    usage["kv_slot"] = plan.slot;
    usage["kv_prefix_tokens"] = plan.prefix_tokens;
    usage["kv_image_loaded"] = plan.loaded ? 1 : 0;
    if (plan.rewound) {
      // 部分命中：只共享一段前缀，卡上的 KV 已截到最近的轮次接缝
      usage["kv_partial"] = 1;
      usage["kv_reprefill_tokens"] = plan.new_tokens;
    }
  }
  if (res.veto_hits > 0) {
    usage["degeneration_veto"] = res.veto_hits;
  }
  if (res.loop_hits > 0) {
    usage["degeneration_loop"] = res.loop_hits;
  }
  if (res.degeneration_guard) {
    usage["degeneration_guard"] = 1;
  }
  if (res.thinking_tokens > 0) {
    usage["thinking_tokens"] = res.thinking_tokens;
  }
  if (res.answer_forced_close) {
    usage["forced_answer_close"] = 1;  // 这一段正文是服务端把思考通道强制闭合后才有的
  }
  return usage;
}

// /v1/completions 的 usage：这条路径不碰槽位，cached_tokens 只会是 0
static json completions_usage(const GenResult& res) {
  json u;
  u["prompt_tokens"] = res.prompt_tokens;
  u["completion_tokens"] = res.completion_tokens;
  u["total_tokens"] = res.prompt_tokens + res.completion_tokens;
  u["prompt_tokens_details"]["cached_tokens"] = res.reused_tokens;
  return u;
}

static json responses_usage(const GenResult& res) {
  json u;
  u["input_tokens"] = res.prompt_tokens;
  u["output_tokens"] = res.completion_tokens;
  u["total_tokens"] = res.prompt_tokens + res.completion_tokens;
  u["input_tokens_details"]["cached_tokens"] = res.reused_tokens;
  return u;
}

// 排队 + 槽位换入 + 生成 + 槽位提交，全部在 FIFO 闸门内完成
static int run_core(const PromptParts& pp, GenRequest& gr, StreamParser& parser, GenResult& res, SlotPlan& plan) {
  int ret = -1;
  g_waiting++;
  {
    FifoGuard guard(g_engine_gate);
    g_waiting--;
    g_m.active++;
    if (g_slots.enabled()) {
      GenRequest gr0 = gr;  // 完整提示词那一份：命中失败时要靠它整段重算
      plan = g_slots.acquire(g_engine, pp.text, gr, 0);  // 0 = 让槽位按引擎标定口径自己估算
      if (plan.slot >= 0) {
        gr.cached_prefix_tokens = plan.prefix_tokens;
        gr.keep_kv_after = true;
        if (!plan.send_text.empty()) {
          gr.text = plan.send_text;
        }
      }
      ret = g_engine.generate(gr, res, &parser);
      if (plan.slot >= 0) {
        bool retryable = (ret != RKNN3_SUCCESS && plan.reused && res.text.empty() && res.completion_tokens == 0);
        if (retryable) {
          // 命中路径在生成任何正文之前就失败了（例如那个位置没有可用的恢复点）：
          // 不能把一次缓存尝试变成一次 500。丢掉这个槽的状态，按完整历史重来一次。
          // 已经吐出过正文的失败不重试 —— 那会把一段回答变成两段。
          LOGF("slot %d 命中后生成失败 ret=%d（prefix=%d）-> 整段重算一次", plan.slot, ret, plan.prefix_tokens);
          g_slots.note_failed_reuse(plan.slot);
          g_engine.clear_kvcache();
          plan = g_slots.acquire(g_engine, pp.text, gr0, 0);
          gr = gr0;
          if (plan.slot >= 0) {
            gr.cached_prefix_tokens = plan.prefix_tokens;
            gr.keep_kv_after = true;
          }
          res = GenResult();
          ret = g_engine.generate(gr, res, &parser);
        }
        if (ret == RKNN3_SUCCESS && plan.slot >= 0) {
          g_slots.commit(g_engine, plan.slot, pp, res, plan.prefix_tokens);
        } else if (ret != RKNN3_SUCCESS && plan.slot >= 0) {
          g_slots.invalidate(g_engine, plan.slot);
        }
      }
    } else {
      ret = g_engine.generate(gr, res, &parser);
    }
    g_m.active--;
  }
  parser.finish();
  return ret;
}

static void do_chat(const HttpRequest& rq, ResponseWriter& w) {
  json body;
  try {
    body = json::parse(rq.body);
  } catch (const std::exception& e) {
    err_json(w, 400, std::string("invalid json: ") + e.what(), "invalid_request_error", "");
    return;
  }
  PreparedChat pc;
  int status = 400;
  std::string err_msg, err_code;
  if (!prepare_chat(body, false, pc, status, err_msg, err_code)) {
    err_json(w, status, err_msg, "invalid_request_error", err_code);
    return;
  }
  ChatParams& cp = pc.cp;
  PromptParts& pp = pc.pp;
  GenRequest& gr = pc.gr;
  const std::string& id = pc.id;
  bool streaming = pc.streaming;
  bool split_reason = pc.split_reason;
  long rid = ++g_req_id;
  bool json_mode = body.contains("response_format") &&
                   (body["response_format"].value("type", std::string("")) == "json_object" ||
                    body["response_format"].value("type", std::string("")) == "json_schema");
  if (json_mode && cp.use_tools) {
    // 两种约束没法同时满足；按官方优先级，JSON 模式优先，工具仅保留定义
    LOGF("REQ %ld: response_format=%s 与 tools 同时出现，按 JSON 模式约束输出", rid,
         body["response_format"].value("type", std::string("")).c_str());
  }

  // 流式通道：思考分离（split_reason）已在 prepare_chat 里按 reasoning_format/thinking 决定

  if (reject_if_queue_full(w)) {
    return;
  }

  long t0 = (long)getCurrentTimeUs();
  GenResult res;
  SlotPlan plan;
  int ret = -1;

  if (streaming) {
    if (!w.write_sse_start()) {
      return;
    }
    ChatSse csse(w, id, g_cfg.model_alias, g_cfg.stream_tool_parse);
    csse.emit_role(cp.use_tools);
    StreamParser parser(csse, split_reason, cp.use_tools);
    ret = run_core(pp, gr, parser, res, plan);
    bool ok = (ret == RKNN3_SUCCESS);
    std::string finish = ok ? (parser.tool_count() > 0 ? std::string("tool_calls") : res.finish_reason)
                            : std::string("error");
    json usage = chat_usage(res, plan, t0);
    g_m.record((double)((long)getCurrentTimeUs() - t0) / 1000.0, res.prompt_tokens, res.completion_tokens, ok,
               res.degeneration_guard, res.veto_hits, true, parser.tool_count() > 0);
    LOGF("REQ %ld stream prompt=%ld completion=%ld finish=%s prefill=%.1fms decode=%.1fms slot=%d reused=%ld "
         "tools=%d ret=%d thinktok=%ld forceclose=%d",
         rid, res.prompt_tokens, res.completion_tokens, finish.c_str(), res.prefill_ms, res.decode_ms, plan.slot,
         res.reused_tokens, parser.tool_count(), ret, res.thinking_tokens, (int)res.answer_forced_close);
    if (!ok) {
      ordered_json e;
      e["error"]["message"] = "inference failed ret=" + std::to_string(ret);
      e["error"]["type"] = "server_error";
      e["error"]["param"] = nullptr;
      e["error"]["code"] = 500;
      w.write_sse_data(safe_dump(e));
    } else {
      json timings = timings_json(res);
      csse.emit_final(finish, cp.include_usage ? &usage : NULL, &timings);
    }
    w.write_sse_end();
    return;
  }

  AccHandler acc;
  StreamParser parser(acc, split_reason, cp.use_tools);
  ret = run_core(pp, gr, parser, res, plan);
  bool ok = (ret == RKNN3_SUCCESS);

  json usage = chat_usage(res, plan, t0);
  g_m.record((double)((long)getCurrentTimeUs() - t0) / 1000.0, res.prompt_tokens, res.completion_tokens, ok,
             res.degeneration_guard, res.veto_hits, false, !acc.calls.empty());
  LOGF("REQ %ld json prompt=%ld completion=%ld finish=%s prefill=%.1fms decode=%.1fms slot=%d reused=%ld tools=%d "
       "ret=%d thinktok=%ld forceclose=%d",
       rid, res.prompt_tokens, res.completion_tokens, res.finish_reason.c_str(), res.prefill_ms, res.decode_ms,
       plan.slot, res.reused_tokens, (int)acc.calls.size(), ret, res.thinking_tokens, (int)res.answer_forced_close);

  if (!ok) {
    err_json(w, 500, "inference failed ret=" + std::to_string(ret), "server_error", "");
    return;
  }

  std::string content = acc.text;
  std::string reasoning = acc.reasoning;
  // 槽位续接依赖"客户端回放的内容 == 原始生成文本"，所以开启槽位时不做任何裁剪
  if (!g_slots.enabled()) {
    trim_front(content);
    endswith_trim_special(content);
    trim_front(reasoning);
    if (reasoning.compare(0, strlen(TAG_THINK_OPEN), TAG_THINK_OPEN) == 0) {
      reasoning.erase(0, strlen(TAG_THINK_OPEN));
    }
  }
  if (!split_reason) {
    reasoning.clear();  // 没有思考通道时模型正文就是 content
  }
  bool has_tools = !acc.calls.empty();
  std::string finish = has_tools ? std::string("tool_calls") : res.finish_reason;

  ordered_json resp;
  resp["id"] = id;
  resp["object"] = "chat.completion";
  resp["created"] = (long)time(NULL);
  resp["model"] = body.contains("model") && body["model"].is_string() ? body["model"].get<std::string>()
                                                                      : g_cfg.model_alias;
  resp["system_fingerprint"] = g_fingerprint;
  ordered_json msg;
  msg["role"] = "assistant";
  msg["content"] = has_tools ? ordered_json(nullptr) : ordered_json(content);
  if (split_reason && !reasoning.empty()) {
    msg["reasoning_content"] = reasoning;
  }
  if (has_tools) {
    ordered_json calls = ordered_json::array();
    for (size_t i = 0; i < acc.calls.size(); ++i) {
      calls.push_back(tool_call_json(acc.calls[i].id, acc.calls[i].name, acc.calls[i].args));
    }
    msg["tool_calls"] = calls;
  }
  ordered_json choice;
  choice["index"] = 0;
  choice["message"] = msg;
  choice["logprobs"] = nullptr;
  if (cp.want_logprobs && !res.logprobs.empty()) {
    ordered_json lp;
    ordered_json content_lp = ordered_json::array();
    for (size_t i = 0; i < res.logprobs.size(); ++i) {
      ordered_json item;
      int tid = (i < res.gen_tokens.size()) ? res.gen_tokens[i] : -1;
      std::string piece = tid >= 0 ? g_engine.token_piece(tid) : std::string();
      item["id"] = tid;
      item["token"] = piece;
      item["bytes"] = bytes_json(piece);
      item["logprob"] = res.logprobs[i].empty() ? 0.0f : res.logprobs[i][0].logprob;
      if (res.logprobs[i].size() > 1) {
        ordered_json tl = ordered_json::array();
        for (size_t k = 0; k < res.logprobs[i].size(); ++k) {
          ordered_json t;
          int id2 = res.logprobs[i][k].token_id;
          std::string piece2 = g_engine.token_piece(id2);
          t["id"] = id2;
          t["token"] = piece2;
          t["bytes"] = bytes_json(piece2);
          t["logprob"] = res.logprobs[i][k].logprob;
          tl.push_back(t);
        }
        item["top_logprobs"] = tl;
      }
      content_lp.push_back(item);
    }
    lp["content"] = content_lp;
    choice["logprobs"] = lp;
  }
  choice["finish_reason"] = finish;
  resp["choices"] = ordered_json::array({choice});
  resp["usage"] = usage;
  resp["timings"] = timings_json(res);
  w.write_full(200, safe_dump(resp), "application/json");
}

// /v1/completions（传统补全）：prompt 原样作为用户轮文本
static void do_completions(const HttpRequest& rq, ResponseWriter& w) {
  json body;
  try {
    body = json::parse(rq.body);
  } catch (...) {
    err_json(w, 400, "invalid json", "invalid_request_error", "");
    return;
  }
  if (!body.contains("prompt")) {
    err_json(w, 400, "'prompt' is required", "invalid_request_error", "");
    return;
  }
  std::string prompt;
  if (body["prompt"].is_string()) {
    prompt = body["prompt"].get<std::string>();
  } else if (body["prompt"].is_array() && body["prompt"].size() == 1 && body["prompt"][0].is_string()) {
    prompt = body["prompt"][0].get<std::string>();
  } else {
    err_json(w, 400, "'prompt' must be a string (or 1-element array)", "invalid_request_error", "");
    return;
  }

  ChatParams cp = parse_params(body);
  if (cp.err) {
    err_json(w, 400, cp.err_msg, "invalid_request_error", cp.err_code);
    return;
  }
  GenRequest gr;
  gr.system_prompt.clear();  // 空 system：prompt 完全由客户端控制
  gr.prompt_prefix.clear();
  gr.prompt_postfix.clear();
  gr.text = prompt;
  // 客户端自己拼的 prompt 以思考开标记结尾 = 这次生成从思考段开始：跟踪思考/答案边界（只保证
  // 不拿思考段的复述去截断正文），不替模型补标记。
  {
    size_t tl = strlen(TAG_THINK_OPEN);
    gr.thinking_channel = prompt.size() >= tl && prompt.compare(prompt.size() - tl, tl, TAG_THINK_OPEN) == 0;
  }
  apply_gen_params(cp, gr);
  gr.use_grammar = cp.use_grammar;
  gr.grammar_str = cp.grammar_str;
  gr.grammar_type = cp.grammar_type;

  // chat/completions 走的是另一条链路：这里 prompt 原样送入，不做任何通道分离
  std::string model = body.value("model", g_cfg.model_alias);
  std::string cid = "cmpl-" + rand_hex(24);

  if (reject_if_queue_full(w)) {
    return;
  }
  GenResult res;
  int ret;
  long t0 = (long)getCurrentTimeUs();
  if (cp.stream) {
    if (!w.write_sse_start()) {
      return;
    }
    CompletionSse csse(w, cid, model);
    g_waiting++;
    {
      FifoGuard guard(g_engine_gate);
      g_waiting--;
      g_m.active++;
      ret = g_engine.generate(gr, res, &csse);
      g_m.active--;
    }
    bool ok = (ret == RKNN3_SUCCESS);
    double e2e_ms = (double)((long)getCurrentTimeUs() - t0) / 1000.0;
    g_m.record(e2e_ms, res.prompt_tokens, res.completion_tokens, ok, res.degeneration_guard, res.veto_hits, true,
               false);
    LOGF("REQ %s stream(cmpl) prompt=%ld completion=%ld finish=%s ret=%d", cid.c_str(), res.prompt_tokens,
         res.completion_tokens, res.finish_reason.c_str(), ret);
    if (!ok) {
      ordered_json e;
      e["error"]["message"] = "inference failed ret=" + std::to_string(ret);
      e["error"]["type"] = "server_error";
      e["error"]["param"] = nullptr;
      e["error"]["code"] = 500;
      w.write_sse_data(safe_dump(e));
    } else {
      json usage = completions_usage(res);
      json timings = timings_json(res);
      csse.emit_final(res.finish_reason, cp.include_usage ? &usage : NULL, &timings);
    }
    w.write_sse_end();
    return;
  }

  g_waiting++;
  {
    FifoGuard guard(g_engine_gate);
    g_waiting--;
    g_m.active++;
    ret = g_engine.generate(gr, res, NULL);
    g_m.active--;
  }
  double e2e_ms = (double)((long)getCurrentTimeUs() - t0) / 1000.0;
  g_m.record(e2e_ms, res.prompt_tokens, res.completion_tokens, ret == RKNN3_SUCCESS, res.degeneration_guard,
             res.veto_hits, false, false);
  if (ret != RKNN3_SUCCESS) {
    err_json(w, 500, "inference failed ret=" + std::to_string(ret), "server_error", "");
    return;
  }
  std::string text = res.text;
  endswith_trim_special(text);
  ordered_json resp;
  resp["id"] = cid;
  resp["object"] = "text_completion";
  resp["created"] = (long)time(NULL);
  resp["model"] = model;
  resp["system_fingerprint"] = g_fingerprint;
  ordered_json item;
  item["text"] = text;
  item["index"] = 0;
  item["logprobs"] = nullptr;
  item["finish_reason"] = res.finish_reason;
  resp["choices"] = ordered_json::array({item});
  resp["usage"] = completions_usage(res);
  resp["timings"] = timings_json(res);
  w.write_full(200, safe_dump(resp), "application/json");
}

namespace {
class NullHandler : public StreamHandler {
 public:
  bool on_text(bool, const std::string&) override { return true; }
  bool on_tool_start(int, const std::string&, const std::string&) override { return true; }
  bool on_tool_args(int, const std::string&) override { return true; }
  bool on_tool_end(int, const std::string&) override { return true; }
};
}  // namespace

// 服务开始前把 token 计数口径标定好（docs/server.md §3.4）：走的是与真实请求完全相同的一条链路
// （prepare_chat → 槽位 → generate），只是每条只生成 1 个 token。四种 thinking / 工具组合都过一遍，
// 因为 runtime 补的部分按组合不同。
void warm_prompt_accounting() {
  json tools = json::array();
  tools.push_back(json{{"type", "function"},
                       {"function", json{{"name", "noop"},
                                         {"description", "accounting warmup tool"},
                                         {"parameters", json{{"type", "object"},
                                                             {"properties", json::object()}}}}}});
  static const int order[4][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};  // thinking, tools

  auto warm_once = [&](bool th, bool tl) -> int {
    json body = json::object();
    body["messages"] = json::array();
    body["messages"].push_back(json{{"role", "system"}, {"content", "accounting warmup"}});
    body["messages"].push_back(json{{"role", "user"}, {"content", "accounting warmup"}});
    body["max_tokens"] = 1;
    body["temperature"] = 0.0f;
    body["chat_template_kwargs"] = json{{"thinking", th}};
    if (tl) {
      body["tools"] = tools;
    }
    PreparedChat pc;
    int status = 400;
    std::string msg, code;
    if (!prepare_chat(body, false, pc, status, msg, code)) {
      LOGF("prompt accounting warmup rejected (%d): %s（预算检查会退回主机计数）", status, msg.c_str());
      return -1;
    }
    NullHandler nh;
    StreamParser parser(nh, pc.split_reason, pc.cp.use_tools);
    GenResult res;
    SlotPlan plan;
    pc.gr.force_answer_close = false;  // 预热只要一次完整生成，别额外补思考结束标记
    return run_core(pc.pp, pc.gr, parser, res, plan);
  };

  // 三轮：runtime 的默认模板要到第二次生成之后才补上（第一轮 4 个请求都拿到"没有包裹"的样本，
  // 第二轮第一个请求有时还没生效），多跑一轮让四种组合都拿到规范样本。每个请求只生成 1 token。
  for (int pass = 0; pass < 3; ++pass) {
    for (int i = 0; i < 4; ++i) {
      if (warm_once(order[i][0] == 1, order[i][1] == 1) != RKNN3_SUCCESS) {
        LOGF("prompt accounting warmup failed（预算检查会退回主机计数）");
        return;
      }
    }
  }
  // 收尾：把工具注册清回"没有工具"这一档。工具/语法/chat template 的改动会让 runtime 重置
  // session（卡上的 KV 一起没了），槽位层现在会为此主动放弃命中；不收尾的话，第一个
  // 不带 tools 的真实请求会白付一次整段重算。
  if (warm_once(g_cfg.default_thinking, false) != RKNN3_SUCCESS) {
    LOGF("prompt accounting warmup (tools off) failed（会话级设置留在带工具那一档）");
  }
  LOGF("prompt accounting warmed up: pre=%ld/%ld/%ld/%ld post=%ld/%ld/%ld/%ld extra=%ld/%ld/%ld/%ld",
       (long)g_engine.prompt_shape_pre(0).size(), (long)g_engine.prompt_shape_pre(1).size(),
       (long)g_engine.prompt_shape_pre(2).size(), (long)g_engine.prompt_shape_pre(3).size(),
       (long)g_engine.prompt_shape_post(0).size(), (long)g_engine.prompt_shape_post(1).size(),
       (long)g_engine.prompt_shape_post(2).size(), (long)g_engine.prompt_shape_post(3).size(),
       g_engine.prompt_shape_extra(0), g_engine.prompt_shape_extra(1), g_engine.prompt_shape_extra(2),
       g_engine.prompt_shape_extra(3));
}

// ------------------------------------------------------------------ 其它端点
static void do_models(ResponseWriter& w, const std::string& req_id) {
  ordered_json item;
  item["id"] = g_cfg.model_alias;
  item["object"] = "model";
  item["created"] = g_start_time;
  item["owned_by"] = "rk1828";
  item["context_length"] = g_engine.model_max_ctx();
  item["max_context_length"] = g_engine.model_max_ctx();
  item["properties"] = ordered_json{{"context_length", g_engine.model_max_ctx()},
                                    {"max_tokens", g_cfg.max_new_tokens},
                                    {"max_output_tokens", g_cfg.max_new_tokens}};
  item["capabilities"] = ordered_json{{"chat", true},
                                      {"completions", true},
                                      {"responses", true},
                                      {"anthropic_messages", true},
                                      {"tokenize", true},
                                      {"tools", true},
                                      {"tool_choice", true},
                                      {"response_format", true},
                                      {"stream", true},
                                      {"stream_options", true},
                                      {"logprobs", true},
                                      {"seed", true},
                                      {"thinking", true},
                                      {"embeddings", g_cfg.embeddings}};
  item["supported_parameters"] = ordered_json::array(
      {"messages", "model", "stream", "stream_options", "max_tokens", "max_completion_tokens", "temperature", "top_p",
       "top_k", "stop", "seed", "frequency_penalty", "presence_penalty", "repeat_penalty", "logprobs", "top_logprobs",
       "logit_bias", "tools", "tool_choice", "parallel_tool_calls", "response_format", "reasoning_effort", "thinking",
       "thinking_budget", "chat_template_kwargs"});
  ordered_json meta;
  meta["server_version"] = SPARK_SERVER_VERSION;
  meta["model_type"] = g_engine.model_type();
  meta["max_context_len"] = g_engine.model_max_ctx();
  meta["vocab_size"] = g_engine.vocab_size();
  meta["quant"] = "w4a16 + GRQ + group32 (weights), Int4_to_F16/GroupQuant/group16/resid64 (KV cache)";
  meta["kv_slots"] = g_cfg.kv_slots;
  meta["kv_slot_dir"] = g_cfg.kv_slot_dir;
  meta["kv_slot_min_tokens"] = g_cfg.kv_slot_min_tokens;
  meta["kv_slot_max_image_mb"] = g_cfg.kv_slot_max_image_mb;
  meta["kv_slot_max_total_mb"] = g_cfg.kv_slot_max_total_mb;
  meta["kv_reuse_probe"] = g_kv_probe;
  meta["sampling_defaults"] = {{"temperature", g_cfg.temperature},
                               {"top_k", g_cfg.top_k},
                               {"top_p", g_cfg.top_p},
                               {"repeat_penalty", g_cfg.repeat_penalty},
                               {"frequency_penalty", g_cfg.frequency_penalty},
                               {"presence_penalty", g_cfg.presence_penalty},
                               {"max_new_tokens", g_cfg.max_new_tokens},
                               {"max_new_tokens_cap", g_cfg.max_new_tokens_cap},
                               {"thinking", g_cfg.default_thinking},
                               {"reasoning_format", g_cfg.reasoning_format},
                               {"thinking_effort_inject", g_cfg.thinking_effort_inject},
                               {"thinking_grammar", g_cfg.thinking_grammar},
                               {"force_answer_close", g_cfg.force_answer_close},
                               {"thinking_budget", g_cfg.thinking_budget},
                               {"system_in_prompt", g_cfg.system_in_prompt}};
  if (!g_cfg.reasoning_effort.empty()) {
    meta["sampling_defaults"]["reasoning_effort"] = g_cfg.reasoning_effort;
  }
  meta["sampling_defaults_note"] =
      "默认取自模型厂商 XHToken/Spark-X2.6-4B 的 generation_config.json（temp 1.0 / top_p 0.95 / top_k -1 / "
      "penalties 关闭 / do_sample true / max_tokens=1048576）；本部署按用途刻意保持 repeat_penalty=1.0（不加重复惩罚）；"
      "max_new_tokens=0 表示不限制输出长度，生成到 EOS 或上下文用完为止";
  item["meta"] = meta;
  if (!req_id.empty()) {
    // GET /v1/models/{id}：OpenAI 语义是返回单个 model 对象，不认识的就 404
    if (req_id != g_cfg.model_alias) {
      err_json(w, 404, "model not found: " + req_id, "invalid_request_error", "model_not_found");
      return;
    }
    w.write_full(200, safe_dump(item), "application/json");
    return;
  }
  ordered_json resp;
  resp["object"] = "list";
  resp["data"] = ordered_json::array({item});
  w.write_full(200, safe_dump(resp), "application/json");
}


static void do_health(ResponseWriter& w, bool head_only) {
  if (!g_ready.load()) {
    if (head_only) {
      w.write_status_only(503, "application/json");
    } else {
      w.write_full(503, "{\"error\":{\"code\":503,\"message\":\"Loading model\",\"type\":\"unavailable_error\"}}",
                   "application/json");
    }
    return;
  }
  if (head_only) {
    w.write_status_only(200, "application/json");
  } else {
    w.write_full(200, "{\"status\":\"ok\"}", "application/json");
  }
}

static void do_metrics(ResponseWriter& w) { w.write_full(200, g_m.snapshot().dump(2), "application/json"); }

static void do_metrics_text(ResponseWriter& w) {
  json j = g_m.snapshot();
  std::ostringstream o;
  o << "# rknn_spark_server metrics\n";
  for (json::iterator it = j.begin(); it != j.end(); ++it) {
    if (it.value().is_number()) {
      o << "rkllm_" << it.key() << " " << it.value() << "\n";
    }
  }
  w.write_full(200, o.str(), "text/plain; version=0.0.4");
}

static void do_slots(ResponseWriter& w) {
  std::vector<SlotState> snap = g_slots.snapshot();
  SlotStats st = g_slots.stats();
  SlotCaps caps = g_slots.caps();
  SlotPolicy pol = g_slots.policy();
  ordered_json resp;
  resp["object"] = "list";
  resp["kv_enabled"] = g_slots.enabled();
  resp["kv_reuse_probe"] = g_kv_probe;
  resp["kv_caps"] = {{"tail", caps.tail}, {"swap", caps.swap}, {"rewind", caps.rewind},
                     {"rewind_after_swap", caps.rewind_after_swap}};
  resp["kv_policy"] = {{"min_prefix_tokens", pol.min_prefix},
                       {"rewind", pol.rewind},
                       {"swap", pol.swap},
                       {"activity_tau_sec", pol.tau_sec},
                       {"len_gamma", pol.len_gamma},
                       {"keep_floor", pol.keep_floor},
                       {"sim_floor", pol.sim_floor},
                       {"align_tokens", g_engine.kv_align()}};
  // 命中率与省下的工作量：hit/req 就是这套分页的真实效果，reused_tokens 是省下的 prefill token
  resp["stats"] = {{"requests", st.req},
                   {"hits", st.hit},
                   {"hits_partial", st.hit_rewind},
                   {"misses", st.miss},
                   {"hit_rate", st.req > 0 ? (double)st.hit / (double)st.req : 0.0},
                   {"reused_tokens", st.reused_tokens},
                   {"reprefill_tokens", st.reprefill_tokens},
                   {"images_saved", st.img_saved},
                   {"images_loaded", st.img_loaded},
                   {"images_dropped", st.img_dropped},
                   {"images_wasted", st.img_wasted},
                   {"swap_attempts", st.swap_attempts},
                   {"truncate_fail", st.truncate_fail},
                   {"session_resets", st.session_resets},
                   {"reuse_retry", st.reuse_retry},
                   {"save_ms_total", st.save_ms},
                   {"load_ms_total", st.load_ms}};
  resp["kv_dir"] = g_slots.dir();
  resp["image_bytes_total"] = g_slots.image_bytes();
  ordered_json arr = ordered_json::array();
  if (snap.empty()) {
    ordered_json slot;
    slot["id"] = 0;
    slot["n_ctx"] = g_engine.model_max_ctx();
    slot["state"] = g_m.active.load() > 0 ? "running" : "idle";
    arr.push_back(slot);
  } else {
    for (size_t i = 0; i < snap.size(); ++i) {
      const SlotState& s = snap[i];
      ordered_json slot;
      slot["id"] = s.id;
      slot["n_ctx"] = g_engine.model_max_ctx();
      slot["state"] = s.resident ? (g_m.active.load() > 0 ? "running" : "resident") : (s.saved ? "swapped" : "empty");
      slot["prompt_tokens"] = s.prompt_tokens;
      slot["gen_tokens"] = s.gen_tokens;
      slot["kv_tokens_last_call"] = s.kv_tokens;  // runtime 单次报告的口径（不是这段 KV 的真实长度）
      slot["kv_len_tokens"] = s.kv_len;           // 这段 KV 真实缓存的 token 数
      slot["turns"] = s.turns;
      slot["hits"] = s.hits;
      slot["hits_partial"] = s.hits_rewind;
      slot["saved_tokens"] = s.saved_tokens;      // 这段缓存替后来请求省下的 prefill token
      slot["activity"] = s.act;                   // 衰减后的活跃度（保留权重的时间项）
      slot["score"] = s.score;                    // 此刻的保留权重；驱逐时按它排序
      slot["last_used"] = s.last_used;
      slot["image_saved"] = s.saved;
      slot["image_bytes"] = s.saved_bytes;
      slot["path"] = s.path;
      slot["save_ms"] = s.save_ms;
      slot["load_ms"] = s.load_ms;
      slot["rewind_points"] = (int)s.rws.size();
      arr.push_back(slot);
    }
  }
  resp["data"] = arr;
  w.write_full(200, safe_dump(resp), "application/json");
}

// /slots/{id}/{action}
static void do_slot_action(const HttpRequest& rq, ResponseWriter& w) {
  // path: /slots/{id}/pause|resume|interrupt 或 /slots/{id}/kvcache/save|load
  std::vector<std::string> parts;
  {
    std::string seg;
    for (size_t k = 1; k < rq.path.size(); ++k) {
      if (rq.path[k] == '/') {
        if (!seg.empty()) {
          parts.push_back(seg);
        }
        seg.clear();
      } else {
        seg += rq.path[k];
      }
    }
    if (!seg.empty()) {
      parts.push_back(seg);
    }
  }
  std::string action = parts.empty() ? "" : parts.back();
  if (action != "pause" && action != "resume" && action != "interrupt" && action != "save" && action != "load") {
    err_json(w, 404, "unknown slot action", "not_found_error", "");
    return;
  }
  json body;
  if (!rq.body.empty()) {
    try {
      body = json::parse(rq.body);
    } catch (...) {
      body = json::object();
    }
  }
  int ret = -1;
  json out;
  out["id_slot"] = 0;
  {
    FifoGuard guard(g_engine_gate);
    if (action == "pause") {
      ret = g_engine.pause_session();
      out["state"] = "paused";
    } else if (action == "resume") {
      ret = g_engine.resume_session();
      out["state"] = "resumed";
    } else if (action == "interrupt") {
      ret = g_engine.stop_generation();
      out["state"] = "idle";
    } else if (action == "save") {
      std::string path = body.value("path", g_cfg.kvcache_dir + "/slot0.kv");
      ret = g_engine.save_kvcache(path);
      out["path"] = path;
      g_slots.reset(g_engine);  // 手工存盘后槽位记录不再可信
    } else {
      std::string path = body.value("path", std::string(""));
      if (path.empty()) {
        err_json(w, 400, "'path' is required", "invalid_request_error", "");
        return;
      }
      ret = g_engine.load_kvcache(path);
      out["path"] = path;
      g_slots.reset(g_engine);
    }
  }
  if (ret != 0) {
    err_json(w, 500, action + " failed ret=" + std::to_string(ret), "server_error", "");
    return;
  }
  out["success"] = true;
  w.write_full(200, safe_dump(out), "application/json");
}

// ------------------------------------------------------------------ /v1/responses
static std::string responses_text(const json& content) {
  if (content.is_string()) {
    return content.get<std::string>();
  }
  if (content.is_array()) {
    std::string out;
    for (size_t i = 0; i < content.size(); ++i) {
      const json& p = content[i];
      if (p.is_string()) {
        out += p.get<std::string>();
      } else if (p.is_object() && p.contains("text") && p["text"].is_string()) {
        out += p["text"].get<std::string>();
      }
    }
    return out;
  }
  if (content.is_object() && content.contains("text") && content["text"].is_string()) {
    return content["text"].get<std::string>();
  }
  return "";
}

static bool responses_input_to_messages(const json& input, ordered_json& messages, std::string& err) {
  messages = ordered_json::array();
  if (input.is_string()) {
    messages.push_back(ordered_json{{"role", "user"}, {"content", input.get<std::string>()}});
    return true;
  }
  if (input.is_null()) {
    return true;
  }
  if (!input.is_array()) {
    err = "'input' must be a string or an array of items";
    return false;
  }
  for (size_t i = 0; i < input.size(); ++i) {
    const json& it = input[i];
    if (it.is_string()) {
      messages.push_back(ordered_json{{"role", "user"}, {"content", it.get<std::string>()}});
      continue;
    }
    if (!it.is_object()) {
      continue;
    }
    std::string type = it.value("type", std::string(""));
    if (type == "function_call") {
      std::string call_id = it.value("call_id", it.value("id", std::string("call_" + rand_hex(12))));
      std::string name = it.value("name", std::string(""));
      std::string args = it.contains("arguments")
                             ? (it["arguments"].is_string() ? it["arguments"].get<std::string>()
                                                            : safe_dump(it["arguments"]))
                             : std::string("{}");
      ordered_json call;
      call["id"] = call_id;
      call["type"] = "function";
      call["function"]["name"] = name;
      call["function"]["arguments"] = args;
      if (!messages.empty() && messages.back().value("role", std::string()) == "assistant" &&
          messages.back().contains("tool_calls")) {
        messages.back()["tool_calls"].push_back(call);
      } else {
        messages.push_back(ordered_json{
            {"role", "assistant"}, {"content", ""}, {"tool_calls", ordered_json::array({call})}});
      }
    } else if (type == "function_call_output") {
      std::string call_id = it.value("call_id", std::string(""));
      std::string out = responses_text(it.contains("output") ? it["output"] : json());
      messages.push_back(ordered_json{{"role", "tool"}, {"tool_call_id", call_id}, {"content", out}});
    } else if (type == "reasoning") {
      continue;  // 推理项不回放（模型侧已由思考通道重新生成）
    } else if (it.contains("role")) {
      std::string role = it["role"].get<std::string>();
      json content = it.contains("content") ? it["content"] : json("");
      if (content.is_array()) {
        std::string text;
        for (size_t k = 0; k < content.size(); ++k) {
          text += responses_text(content[k]);
        }
        messages.push_back(ordered_json{{"role", role}, {"content", text}});
      } else {
        messages.push_back(ordered_json{{"role", role}, {"content", responses_text(content)}});
      }
    } else if (type == "input_text" || type == "text") {
      messages.push_back(ordered_json{{"role", "user"}, {"content", responses_text(it)}});
    }
  }
  return true;
}

static ordered_json responses_tools_to_chat(const json& tools) {
  ordered_json out = ordered_json::array();
  if (!tools.is_array()) {
    return out;
  }
  for (size_t i = 0; i < tools.size(); ++i) {
    const json& t = tools[i];
    if (!t.is_object()) {
      continue;
    }
    if (t.value("type", std::string("")) != "function") {
      continue;  // 内置工具（web_search 等）不支持
    }
    ordered_json f;
    f["type"] = "function";
    f["function"]["name"] = t.value("name", t.value("function", json::object()).value("name", std::string("")));
    f["function"]["description"] = t.value("description", std::string(""));
    if (t.contains("parameters")) {
      f["function"]["parameters"] = t["parameters"];
    } else if (t.contains("function") && t["function"].is_object() && t["function"].contains("parameters")) {
      f["function"]["parameters"] = t["function"]["parameters"];
    } else {
      f["function"]["parameters"] = ordered_json{{"type", "object"}, {"properties", ordered_json::object()}};
    }
    out.push_back(f);
  }
  return out;
}

// Responses 请求 -> 等价 chat 请求（input/instructions/tools/text.format 全部转换）
static bool responses_to_chat(const json& body, json& cb, std::string& err) {
  ordered_json messages;
  if (!responses_input_to_messages(body.contains("input") ? body["input"] : json(), messages, err)) {
    return false;
  }
  if (body.contains("instructions") && body["instructions"].is_string() &&
      !body["instructions"].get<std::string>().empty()) {
    ordered_json sys;
    sys["role"] = "system";
    sys["content"] = body["instructions"].get<std::string>();
    ordered_json with_sys = ordered_json::array();
    with_sys.push_back(sys);
    for (size_t i = 0; i < messages.size(); ++i) {
      with_sys.push_back(messages[i]);
    }
    messages = with_sys;
  }
  if (messages.empty()) {
    err = "'input' must contain at least one message";
    return false;
  }

  cb = json::object();
  cb["messages"] = messages;
  cb["model"] = body.value("model", g_cfg.model_alias);
  cb["stream"] = body.value("stream", false);
  if (body.contains("temperature")) cb["temperature"] = body["temperature"];
  if (body.contains("top_p")) cb["top_p"] = body["top_p"];
  if (body.contains("max_output_tokens") && body["max_output_tokens"].is_number()) {
    cb["max_tokens"] = body["max_output_tokens"];
  }
  if (body.contains("parallel_tool_calls")) cb["parallel_tool_calls"] = body["parallel_tool_calls"];
  if (body.contains("tool_choice")) {
    const json& tc = body["tool_choice"];
    if (tc.is_object() && tc.value("type", std::string("")) == "function" && tc.contains("name")) {
      cb["tool_choice"] = ordered_json{{"type", "function"}, {"function", ordered_json{{"name", tc["name"]}}}};
    } else {
      cb["tool_choice"] = tc;
    }
  }
  if (body.contains("tools")) cb["tools"] = responses_tools_to_chat(body["tools"]);
  if (body.contains("reasoning") && body["reasoning"].is_object()) {
    std::string effort = body["reasoning"].value("effort", std::string(""));
    if (!effort.empty()) cb["reasoning_effort"] = effort;
  }
  // Responses 的文本格式在 text.format；映射回 chat 的 response_format
  if (body.contains("text") && body["text"].is_object() && body["text"].contains("format") &&
      body["text"]["format"].is_object()) {
    const json& f = body["text"]["format"];
    std::string ft = f.value("type", std::string(""));
    if (ft == "json_object") {
      cb["response_format"] = ordered_json{{"type", "json_object"}};
    } else if (ft == "json_schema") {
      ordered_json rf;
      rf["type"] = "json_schema";
      rf["json_schema"]["schema"] = f.contains("schema") ? f["schema"] : json::object();
      if (f.contains("name")) rf["json_schema"]["name"] = f["name"];
      cb["response_format"] = rf;
    } else if (!ft.empty() && ft != "text") {
      err = "unsupported text.format.type: " + ft;
      return false;
    }
  }
  if (body.contains("metadata")) cb["metadata"] = body["metadata"];
  return true;
}

static void do_responses(const HttpRequest& rq, ResponseWriter& w) {
  json body;
  try {
    body = json::parse(rq.body);
  } catch (const std::exception& e) {
    err_json(w, 400, std::string("invalid json: ") + e.what(), "invalid_request_error", "");
    return;
  }

  json cb;
  std::string err;
  if (!responses_to_chat(body, cb, err)) {
    err_json(w, 400, err, "invalid_request_error", "");
    return;
  }

  PreparedChat pc;
  int status = 400;
  std::string msg, code;
  if (!prepare_chat(cb, false, pc, status, msg, code)) {
    err_json(w, status, msg, "invalid_request_error", code);
    return;
  }
  ChatParams& cp = pc.cp;
  GenRequest& gr = pc.gr;
  pc.id = "resp_" + rand_hex(24);
  const std::string& rid = pc.id;
  bool streaming = pc.streaming;
  bool split_reason = pc.split_reason;
  std::string model = body.contains("model") && body["model"].is_string() ? body["model"].get<std::string>()
                                                                         : g_cfg.model_alias;

  if (reject_if_queue_full(w)) {
    return;
  }

  long t0 = (long)getCurrentTimeUs();
  GenResult res;
  SlotPlan plan;
  int ret;

  if (streaming) {
    if (!w.write_sse_start()) {
      return;
    }
    ResponsesSse rsse(w, rid, model);
    rsse.emit_created();
    StreamParser parser(rsse, split_reason, cp.use_tools && g_cfg.stream_tool_parse);
    ret = run_core(pc.pp, gr, parser, res, plan);
    bool ok = (ret == RKNN3_SUCCESS);
    json usage = responses_usage(res);
    if (ok) {
      rsse.finish(usage, res.finish_reason == "length" ? "incomplete" : "completed");
    } else {
      rsse.fail("inference failed ret=" + std::to_string(ret));
    }
    g_m.record((double)((long)getCurrentTimeUs() - t0) / 1000.0, res.prompt_tokens, res.completion_tokens, ok,
               res.degeneration_guard, res.veto_hits, true, rsse.tool_count() > 0);
    LOGF("RESP %s stream prompt=%ld completion=%ld slot=%d tools=%d ret=%d", rid.c_str(), res.prompt_tokens,
         res.completion_tokens, plan.slot, rsse.tool_count(), ret);
    w.write_sse_end();
    return;
  }

  AccHandler acc;
  StreamParser parser(acc, split_reason, cp.use_tools);
  ret = run_core(pc.pp, gr, parser, res, plan);
  bool ok = (ret == RKNN3_SUCCESS);
  if (!ok) {
    err_json(w, 500, "inference failed ret=" + std::to_string(ret), "server_error", "");
    return;
  }
  std::string content = acc.text;
  std::string reasoning = acc.reasoning;
  if (!g_slots.enabled()) {
    trim_front(content);
    endswith_trim_special(content);
    trim_front(reasoning);
    if (reasoning.compare(0, strlen(TAG_THINK_OPEN), TAG_THINK_OPEN) == 0) {
      reasoning.erase(0, strlen(TAG_THINK_OPEN));
    }
  }
  g_m.record((double)((long)getCurrentTimeUs() - t0) / 1000.0, res.prompt_tokens, res.completion_tokens, ok,
             res.degeneration_guard, res.veto_hits, false, !acc.calls.empty());
  LOGF("RESP %s json prompt=%ld completion=%ld slot=%d tools=%d ret=%d", rid.c_str(), res.prompt_tokens,
       res.completion_tokens, plan.slot, (int)acc.calls.size(), ret);

  ordered_json output = ordered_json::array();
  if (!reasoning.empty()) {
    ordered_json item;
    item["type"] = "reasoning";
    item["id"] = "rs_" + rand_hex(16);
    item["status"] = "completed";
    item["summary"] = ordered_json::array();
    item["content"] = ordered_json::array({ordered_json{{"type", "reasoning_text"}, {"text", reasoning}}});
    output.push_back(item);
  }
  for (size_t i = 0; i < acc.calls.size(); ++i) {
    ordered_json item;
    item["type"] = "function_call";
    item["id"] = "fc_" + rand_hex(16);
    item["call_id"] = acc.calls[i].id;
    item["name"] = acc.calls[i].name;
    item["arguments"] = acc.calls[i].args.empty() ? std::string("{}") : acc.calls[i].args;
    item["status"] = "completed";
    output.push_back(item);
  }
  if (!content.empty() || acc.calls.empty()) {
    ordered_json item;
    item["type"] = "message";
    item["id"] = "msg_" + rand_hex(16);
    item["status"] = "completed";
    item["role"] = "assistant";
    item["content"] = ordered_json::array(
        {ordered_json{{"type", "output_text"}, {"text", content}, {"annotations", ordered_json::array()}}});
    output.push_back(item);
  }
  ordered_json resp;
  resp["id"] = rid;
  resp["object"] = "response";
  resp["created_at"] = (long)time(NULL);
  resp["status"] = res.finish_reason == "length" ? "incomplete" : "completed";
  if (res.finish_reason == "length") {
    resp["incomplete_details"] = ordered_json{{"reason", "max_output_tokens"}};
  }
  resp["model"] = model;
  resp["output"] = output;
  resp["system_fingerprint"] = g_fingerprint;
  resp["usage"] = responses_usage(res);
  resp["timings"] = timings_json(res);
  w.write_full(200, safe_dump(resp), "application/json");
}

// ------------------------------------------------------------------ Anthropic Messages API
static void do_anthropic_messages(const HttpRequest& rq, ResponseWriter& w) {
  json body;
  try {
    body = json::parse(rq.body);
  } catch (const std::exception& e) {
    anthropic_error(w, 400, "invalid_request_error", std::string("invalid json: ") + e.what());
    return;
  }
  ordered_json chat;
  std::string err;
  if (!anthropic_to_chat(body, chat, err)) {
    anthropic_error(w, 400, "invalid_request_error", err);
    return;
  }
  PreparedChat pc;
  int status = 400;
  std::string msg, code;
  if (!prepare_chat(chat, true, pc, status, msg, code)) {
    anthropic_error(w, status, "invalid_request_error", msg);
    return;
  }
  ChatParams& cp = pc.cp;
  GenRequest& gr = pc.gr;
  std::string model = body.value("model", g_cfg.model_alias);
  pc.id = "msg_" + rand_hex(24);
  const std::string& id = pc.id;

  if (queue_full()) {
    anthropic_error(w, 429, "rate_limit_error", "inference queue is full, retry later");
    return;
  }

  long t0 = (long)getCurrentTimeUs();
  GenResult res;
  SlotPlan plan;
  int ret;

  if (pc.streaming) {
    if (!w.write_sse_start()) {
      return;
    }
    AnthropicSse asse(w, id, model, pc.prompt_tokens);
    asse.start();
    StreamParser parser(asse, pc.split_reason, cp.use_tools && g_cfg.stream_tool_parse);
    ret = run_core(pc.pp, gr, parser, res, plan);
    bool ok = (ret == RKNN3_SUCCESS);
    std::string stop_sequence;
    std::string stop_reason = anthropic_stop_reason(res, asse.tool_count() > 0, stop_sequence);
    if (ok) {
      asse.finish(stop_reason, stop_sequence, res.completion_tokens);
    } else {
      asse.fail("inference failed ret=" + std::to_string(ret));
    }
    g_m.record((double)((long)getCurrentTimeUs() - t0) / 1000.0, res.prompt_tokens, res.completion_tokens, ok,
               res.degeneration_guard, res.veto_hits, true, asse.tool_count() > 0);
    LOGF("ANTH %s stream prompt=%ld completion=%ld stop=%s slot=%d tools=%d ret=%d", id.c_str(), res.prompt_tokens,
         res.completion_tokens, stop_reason.c_str(), plan.slot, asse.tool_count(), ret);
    // Anthropic 的流以 message_stop 收尾，没有 OpenAI 的 [DONE] 哨兵
    return;
  }

  AccHandler acc;
  StreamParser parser(acc, pc.split_reason, cp.use_tools);
  ret = run_core(pc.pp, gr, parser, res, plan);
  if (ret != RKNN3_SUCCESS) {
    anthropic_error(w, 500, "api_error", "inference failed ret=" + std::to_string(ret));
    return;
  }
  std::string content = acc.text;
  std::string reasoning = acc.reasoning;
  // 槽位续接依赖客户端回放的内容与原始生成文本逐字相同；开槽位时不做裁剪
  if (!g_slots.enabled()) {
    trim_front(content);
    endswith_trim_special(content);
    trim_front(reasoning);
    if (reasoning.compare(0, strlen(TAG_THINK_OPEN), TAG_THINK_OPEN) == 0) {
      reasoning.erase(0, strlen(TAG_THINK_OPEN));
    }
  }
  AccHandler cleaned = acc;
  cleaned.text = content;
  cleaned.reasoning = reasoning;
  g_m.record((double)((long)getCurrentTimeUs() - t0) / 1000.0, res.prompt_tokens, res.completion_tokens, true,
             res.degeneration_guard, res.veto_hits, false, !acc.calls.empty());
  ordered_json out = anthropic_message(id, model, cleaned, res);
  LOGF("ANTH %s json prompt=%ld completion=%ld slot=%d tools=%d ret=%d", id.c_str(), res.prompt_tokens,
       res.completion_tokens, plan.slot, (int)acc.calls.size(), ret);
  w.write_full(200, safe_dump(out), "application/json");
}

static void do_anthropic_count_tokens(const HttpRequest& rq, ResponseWriter& w) {
  json body;
  try {
    body = json::parse(rq.body);
  } catch (const std::exception& e) {
    anthropic_error(w, 400, "invalid_request_error", std::string("invalid json: ") + e.what());
    return;
  }
  ordered_json chat;
  std::string err;
  if (!anthropic_to_chat(body, chat, err)) {
    anthropic_error(w, 400, "invalid_request_error", err);
    return;
  }
  PreparedChat pc;
  int status = 400;
  std::string msg, code;
  if (!prepare_chat(chat, true, pc, status, msg, code)) {
    anthropic_error(w, status, "invalid_request_error", msg);
    return;
  }
  ordered_json out;
  out["input_tokens"] = pc.prompt_tokens;
  w.write_full(200, safe_dump(out), "application/json");
}

// ------------------------------------------------------------------ token 计数（llama.cpp 兼容）
static void do_chat_input_tokens(const HttpRequest& rq, ResponseWriter& w) {
  json body;
  try {
    body = json::parse(rq.body);
  } catch (const std::exception& e) {
    err_json(w, 400, std::string("invalid json: ") + e.what(), "invalid_request_error", "");
    return;
  }
  PreparedChat pc;
  int status = 400;
  std::string msg, code;
  if (!prepare_chat(body, false, pc, status, msg, code)) {
    err_json(w, status, msg, "invalid_request_error", code);
    return;
  }
  ordered_json out;
  out["input_tokens"] = pc.prompt_tokens;
  w.write_full(200, safe_dump(out), "application/json");
}

static void do_responses_input_tokens(const HttpRequest& rq, ResponseWriter& w) {
  json body;
  try {
    body = json::parse(rq.body);
  } catch (const std::exception& e) {
    err_json(w, 400, std::string("invalid json: ") + e.what(), "invalid_request_error", "");
    return;
  }
  json cb;
  std::string err;
  if (!responses_to_chat(body, cb, err)) {
    err_json(w, 400, err, "invalid_request_error", "");
    return;
  }
  PreparedChat pc;
  int status = 400;
  std::string msg, code;
  if (!prepare_chat(cb, false, pc, status, msg, code)) {
    err_json(w, status, msg, "invalid_request_error", code);
    return;
  }
  ordered_json out;
  out["object"] = "response.input_tokens";
  out["input_tokens"] = pc.prompt_tokens;
  w.write_full(200, safe_dump(out), "application/json");
}

// ------------------------------------------------------------------ /props、/tokenize、/detokenize
static void do_props(ResponseWriter& w) {
  ordered_json p;
  p["version"] = SPARK_SERVER_VERSION;
  p["model_path"] = g_cfg.eng.model_path;
  p["model_alias"] = g_cfg.model_alias;
  p["n_ctx"] = g_engine.model_max_ctx();
  p["n_vocab"] = g_engine.vocab_size();
  p["total_slots"] = g_slots.enabled() ? g_slots.max_slots() : 1;
  p["build_info"] = g_fingerprint;
  p["system_prompt"] = g_cfg.system_prompt;
  p["modalities"] = ordered_json{{"vision", false}, {"video", false}, {"audio", false}};
  p["endpoint_slots"] = true;
  p["endpoint_props"] = true;
  p["endpoint_metrics"] = true;
  p["is_sleeping"] = false;
  p["kv_slots"] = g_cfg.kv_slots;
  // KV 槽位：能力位（启动自检得到）+ 保留策略参数。/v1/slots 里有实时的命中计量。
  {
    SlotCaps cp = g_slots.caps();
    SlotPolicy pl = g_slots.policy();
    p["kv_caps"] = ordered_json{{"tail", cp.tail},
                                {"swap", cp.swap},
                                {"rewind", cp.rewind},
                                {"rewind_after_swap", cp.rewind_after_swap}};
    p["kv_policy"] = ordered_json{{"min_prefix_tokens", pl.min_prefix},
                                  {"rewind", pl.rewind},
                                  {"swap", pl.swap},
                                  {"activity_tau_sec", pl.tau_sec},
                                  {"len_gamma", pl.len_gamma},
                                  {"keep_floor", pl.keep_floor},
                                  {"sim_floor", pl.sim_floor},
                                  {"align_tokens", g_engine.kv_align()},
                                  {"max_image_mb", g_cfg.kv_slot_max_image_mb},
                                  {"max_total_mb", g_cfg.kv_slot_max_total_mb}};
    p["kv_reuse_probe"] = g_kv_probe;
  }
  // 思考段兜底：force_answer_close = 收尾前要不要补思考结束标记；thinking_budget = 默认思考段上限
  p["thinking_guard"] = ordered_json{{"force_answer_close", g_cfg.force_answer_close},
                                     {"thinking_budget", g_cfg.thinking_budget},
                                     {"close_token_id", g_engine.think_close_token_id()}};
  // token 计数口径：主机分词器 + runtime 补的模板标记（-1 = 还没标定过）
  {
    const char* names[4] = {"thinking_off_tools_off", "thinking_off_tools_on", "thinking_on_tools_off",
                            "thinking_on_tools_on"};
    ordered_json acc = ordered_json::object();
    for (int i = 0; i < 4; ++i) {
      // 差值兜底口径（-1 = 没标定过）；形状长度是真正用来估算的部分
      acc[std::string("overhead_") + names[i]] = g_engine.prompt_overhead(i);
      acc[std::string("shape_pre_bytes_") + names[i]] = (long)g_engine.prompt_shape_pre(i).size();
      acc[std::string("shape_post_bytes_") + names[i]] = (long)g_engine.prompt_shape_post(i).size();
      acc[std::string("shape_extra_") + names[i]] = g_engine.prompt_shape_extra(i);
    }
    p["prompt_accounting"] = acc;
  }
  ordered_json params;
  params["temperature"] = g_cfg.temperature;
  params["top_k"] = g_cfg.top_k;
  params["top_p"] = g_cfg.top_p;
  params["repeat_penalty"] = g_cfg.repeat_penalty;
  params["frequency_penalty"] = g_cfg.frequency_penalty;
  params["presence_penalty"] = g_cfg.presence_penalty;
  params["max_new_tokens"] = g_cfg.max_new_tokens;
  params["thinking"] = g_cfg.default_thinking;
  params["reasoning_format"] = g_cfg.reasoning_format;
  p["default_generation_settings"] = ordered_json{{"params", params}, {"n_ctx", g_engine.model_max_ctx()}};
  w.write_full(200, safe_dump(p), "application/json");
}

static void do_tokenize(const HttpRequest& rq, ResponseWriter& w) {
  json body;
  try {
    body = json::parse(rq.body);
  } catch (...) {
    err_json(w, 400, "invalid json", "invalid_request_error", "");
    return;
  }
  if (!body.contains("content") || !body["content"].is_string()) {
    err_json(w, 400, "'content' is required", "invalid_request_error", "");
    return;
  }
  std::vector<int32_t> ids;
  {
    FifoGuard guard(g_engine_gate);
    g_engine.encode_tokens(body["content"].get<std::string>(), ids);
  }
  ordered_json arr = ordered_json::array();
  for (size_t i = 0; i < ids.size(); ++i) {
    arr.push_back(ids[i]);
  }
  ordered_json out;
  out["tokens"] = arr;
  w.write_full(200, safe_dump(out), "application/json");
}

static void do_detokenize(const HttpRequest& rq, ResponseWriter& w) {
  json body;
  try {
    body = json::parse(rq.body);
  } catch (...) {
    err_json(w, 400, "invalid json", "invalid_request_error", "");
    return;
  }
  if (!body.contains("tokens") || !body["tokens"].is_array()) {
    err_json(w, 400, "'tokens' must be an array", "invalid_request_error", "");
    return;
  }
  std::vector<int32_t> ids;
  for (size_t i = 0; i < body["tokens"].size(); ++i) {
    if (body["tokens"][i].is_number()) {
      ids.push_back(body["tokens"][i].get<int32_t>());
    }
  }
  std::string text;
  {
    FifoGuard guard(g_engine_gate);
    text = g_engine.decode_range(ids, 0, (int)ids.size());
  }
  ordered_json out;
  out["content"] = text;
  w.write_full(200, safe_dump(out), "application/json");
}

// ------------------------------------------------------------------ /v1/embeddings
static void do_embeddings(const HttpRequest& rq, ResponseWriter& w) {
  if (!g_cfg.embeddings) {
    err_json(w, 404, "/v1/embeddings disabled", "invalid_request_error", "");
    return;
  }
  json body;
  try {
    body = json::parse(rq.body);
  } catch (...) {
    err_json(w, 400, "invalid json", "invalid_request_error", "");
    return;
  }
  if (!body.contains("input")) {
    err_json(w, 400, "'input' is required", "invalid_request_error", "");
    return;
  }
  std::vector<std::string> texts;
  if (body["input"].is_string()) {
    texts.push_back(body["input"].get<std::string>());
  } else if (body["input"].is_array()) {
    for (size_t i = 0; i < body["input"].size(); ++i) {
      if (body["input"][i].is_string()) {
        texts.push_back(body["input"][i].get<std::string>());
      }
    }
  }
  if (texts.empty()) {
    err_json(w, 400, "'input' must be a string or an array of strings", "invalid_request_error", "");
    return;
  }
  ordered_json data = ordered_json::array();
  long total_tokens = 0;
  for (size_t i = 0; i < texts.size(); ++i) {
    std::vector<float> vec;
    int ntok = 0;
    {
      FifoGuard guard(g_engine_gate);  // 词表在引擎里，读取时避免与生成/重载竞争
      ntok = g_engine.count_tokens(texts[i]);
      if (!g_engine.embed_mean(texts[i], vec)) {
        vec.clear();
      }
    }
    if (vec.empty()) {
      err_json(w, 400, "cannot embed input (empty text or tokenizer failure)", "invalid_request_error", "");
      return;
    }
    total_tokens += ntok;
    ordered_json item;
    item["object"] = "embedding";
    item["index"] = (int)i;
    ordered_json e = ordered_json::array();
    for (size_t k = 0; k < vec.size(); ++k) {
      e.push_back(vec[k]);
    }
    item["embedding"] = e;
    data.push_back(item);
  }
  ordered_json resp;
  resp["object"] = "list";
  resp["data"] = data;
  resp["model"] = g_cfg.model_alias + "-embed-mean";
  resp["usage"] = ordered_json{{"prompt_tokens", total_tokens}, {"total_tokens", total_tokens}};
  w.write_full(200, safe_dump(resp), "application/json");
}

// 常量时间比较：避免按字节提前返回泄露 key 前缀（长度不同仍会立刻返回，可接受）
static bool ct_equal(const std::string& a, const std::string& b) {
  if (a.size() != b.size()) {
    return false;
  }
  unsigned char diff = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    diff |= (unsigned char)(a[i] ^ b[i]);
  }
  return diff == 0;
}

// Authorization: Bearer <key>（scheme 不区分大小写）或 X-API-Key: <key>；key 必须完全一致
static bool api_key_ok(const HttpRequest& rq, const std::string& key) {
  if (ct_equal(hdr_of(rq, "x-api-key"), key)) {
    return true;
  }
  std::string auth = hdr_of(rq, "authorization");
  size_t sp = auth.find(' ');
  if (sp == std::string::npos) {
    return false;
  }
  std::string scheme = auth.substr(0, sp);
  std::transform(scheme.begin(), scheme.end(), scheme.begin(), ::tolower);
  return scheme == "bearer" && ct_equal(trim_copy(auth.substr(sp + 1)), key);
}

// ------------------------------------------------------------------ 路由
void dispatch(const HttpRequest& rq, ResponseWriter& w) {
  if (rq.method == "OPTIONS") {
    w.write_full(204, "", "text/plain");
    return;
  }
  // 健康检查不要求 api-key：外部的服务守护/容器探针拿不到密钥
  if ((rq.method == "GET" || rq.method == "HEAD") &&
      (rq.path == "/health" || rq.path == "/healthz" || rq.path == "/v1/health")) {
    do_health(w, rq.method == "HEAD");
    return;
  }
  if (!g_cfg.http.api_key.empty() && !api_key_ok(rq, g_cfg.http.api_key)) {
    err_json(w, 401, "missing or invalid api key", "authentication_error", "");
    return;
  }
  if (rq.method == "GET" && rq.path == "/props") {
    do_props(w);
    return;
  }
  if (rq.method == "POST" && rq.path == "/tokenize") {
    do_tokenize(rq, w);
    return;
  }
  if (rq.method == "POST" && rq.path == "/detokenize") {
    do_detokenize(rq, w);
    return;
  }
  if (rq.method == "GET" && rq.path.compare(0, 11, "/v1/models/") == 0) {
    std::string mid = rq.path.size() > 11 ? rq.path.substr(11) : std::string();
    do_models(w, mid);
    return;
  }
  if (rq.method == "GET" && rq.path == "/metrics") {
    do_metrics_text(w);
    return;
  }
  if (rq.method == "GET" && rq.path == "/stats") {
    do_metrics(w);
    return;
  }
  if (rq.method == "GET" && (rq.path == "/v1/models" || rq.path == "/models")) {
    do_models(w, "");
    return;
  }
  if (rq.method == "GET" && (rq.path == "/v1/slots" || rq.path == "/slots")) {
    do_slots(w);
    return;
  }
  if (rq.method == "POST" && (rq.path == "/v1/chat/completions" || rq.path == "/chat/completions" ||
                              rq.path == "/v1/chat")) {
    do_chat(rq, w);
    return;
  }
  if (rq.method == "POST" && (rq.path == "/v1/responses" || rq.path == "/responses")) {
    do_responses(rq, w);
    return;
  }
  if (rq.method == "POST" &&
      (rq.path == "/v1/chat/completions/input_tokens" || rq.path == "/chat/completions/input_tokens")) {
    do_chat_input_tokens(rq, w);
    return;
  }
  if (rq.method == "POST" &&
      (rq.path == "/v1/responses/input_tokens" || rq.path == "/responses/input_tokens")) {
    do_responses_input_tokens(rq, w);
    return;
  }
  // Anthropic Messages API（Claude Code / Anthropic SDK）
  if (rq.method == "POST" && rq.path == "/v1/messages") {
    do_anthropic_messages(rq, w);
    return;
  }
  if (rq.method == "POST" && rq.path == "/v1/messages/count_tokens") {
    do_anthropic_count_tokens(rq, w);
    return;
  }
  if (rq.method == "POST" && (rq.path == "/v1/embeddings" || rq.path == "/embeddings")) {
    do_embeddings(rq, w);
    return;
  }
  if (rq.method == "POST" && (rq.path == "/v1/completions" || rq.path == "/completions")) {
    if (!g_cfg.allow_raw_prompt) {
      err_json(w, 404, "/v1/completions disabled", "invalid_request_error", "");
      return;
    }
    do_completions(rq, w);
    return;
  }
  if (rq.method == "POST" && rq.path.size() > 6 && rq.path.compare(0, 6, "/slots") == 0) {
    do_slot_action(rq, w);
    return;
  }
  if (rq.method == "POST" && (rq.path == "/v1/kvcache/save" || rq.path == "/v1/kvcache/load")) {
    json body = json::object();
    if (!rq.body.empty()) {
      try {
        body = json::parse(rq.body);
      } catch (...) {
      }
    }
    std::string path = body.value("path", g_cfg.kvcache_dir + "/slot0.kv");
    int ret;
    {
      FifoGuard guard(g_engine_gate);
      ret = (rq.path == "/v1/kvcache/save") ? g_engine.save_kvcache(path) : g_engine.load_kvcache(path);
      g_slots.reset(g_engine);
    }
    if (ret != 0) {
      err_json(w, 500, "kvcache op failed ret=" + std::to_string(ret), "server_error", "");
      return;
    }
    json out;
    out["success"] = true;
    out["path"] = path;
    w.write_full(200, safe_dump(out), "application/json");
    return;
  }
  err_json(w, 404, "no route: " + rq.method + " " + rq.path, "not_found_error", "");
}
