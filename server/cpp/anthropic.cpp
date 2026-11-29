// SPDX-FileCopyrightText: 2026 yuunnn-w
// SPDX-License-Identifier: GPL-3.0-only
// 本文件属 RK1828-Spark-X2.6-4B 项目；许可证见 LICENSE（GPL-3.0）与 NOTICE（第三方部件）。
// anthropic.cpp — Anthropic Messages API 兼容层
#include "anthropic.h"

#include "openai.h"

// ---------------------------------------------------------------- 请求转换

static std::string block_text(const json& block) {
  if (block.is_string()) {
    return block.get<std::string>();
  }
  if (block.is_object() && block.contains("text") && block["text"].is_string()) {
    return block["text"].get<std::string>();
  }
  return std::string();
}

static std::string blocks_to_text(const json& content) {
  if (content.is_string()) {
    return content.get<std::string>();
  }
  if (content.is_array()) {
    std::string out;
    for (size_t i = 0; i < content.size(); ++i) {
      const json& b = content[i];
      std::string t = block_text(b);
      if (!t.empty()) {
        out += t;
      }
    }
    return out;
  }
  return block_text(content);
}

static bool anthropic_tool_use_to_call(const json& block, ordered_json& call) {
  if (!block.is_object()) {
    return false;
  }
  std::string name = block.value("name", std::string(""));
  if (name.empty()) {
    return false;
  }
  std::string id = block.value("id", std::string(""));
  if (id.empty()) {
    id = "call_" + rand_hex(12);
  }
  std::string args = "{}";
  if (block.contains("input")) {
    if (block["input"].is_string()) {
      args = block["input"].get<std::string>();
    } else {
      args = safe_dump(block["input"]);
    }
  }
  call = tool_call_json(id, name, args);
  return true;
}

bool anthropic_to_chat(const json& body, ordered_json& chat, std::string& err) {
  if (!body.is_object()) {
    err = "request body must be a JSON object";
    return false;
  }
  ordered_json messages = ordered_json::array();

  if (body.contains("system")) {
    const json& sys = body["system"];
    std::string text;
    if (sys.is_string()) {
      text = sys.get<std::string>();
    } else if (sys.is_array()) {
      for (size_t i = 0; i < sys.size(); ++i) {
        if (sys[i].is_object() && sys[i].value("type", std::string("")) == "text") {
          text += block_text(sys[i]);
        }
      }
    } else if (!sys.is_null()) {
      err = "'system' must be a string or an array of content blocks";
      return false;
    }
    if (!text.empty()) {
      messages.push_back(ordered_json{{"role", "system"}, {"content", text}});
    }
  }

  if (!body.contains("messages") || !body["messages"].is_array() || body["messages"].empty()) {
    err = "'messages' must be a non-empty array";
    return false;
  }

  const json& input = body["messages"];
  for (size_t i = 0; i < input.size(); ++i) {
    const json& m = input[i];
    if (!m.is_object()) {
      err = "each message must be an object";
      return false;
    }
    std::string role = m.value("role", std::string(""));
    if (role != "user" && role != "assistant") {
      err = "unsupported message role: '" + role + "'";
      return false;
    }
    if (!m.contains("content")) {
      if (role == "assistant") {
        continue;
      }
      err = "all non-assistant messages must contain 'content'";
      return false;
    }
    const json& content = m["content"];
    if (!content.is_array()) {
      messages.push_back(ordered_json{{"role", role}, {"content", blocks_to_text(content)}});
      continue;
    }

    if (role == "assistant") {
      std::string text, reasoning;
      ordered_json calls = ordered_json::array();
      for (size_t k = 0; k < content.size(); ++k) {
        const json& b = content[k];
        std::string type = b.is_object() ? b.value("type", std::string("")) : std::string("");
        if (type == "text") {
          text += block_text(b);
        } else if (type == "thinking") {
          reasoning += block_text(b);
        } else if (type == "tool_use") {
          ordered_json call;
          if (anthropic_tool_use_to_call(b, call)) {
            calls.push_back(call);
          }
        }
        // redacted_thinking / image 等块在纯文本模型上没有可用信息，忽略
      }
      if (text.empty() && reasoning.empty() && calls.empty()) {
        continue;
      }
      ordered_json msg;
      msg["role"] = "assistant";
      msg["content"] = text;
      if (!reasoning.empty()) {
        msg["reasoning_content"] = reasoning;
      }
      if (!calls.empty()) {
        msg["tool_calls"] = calls;
      }
      messages.push_back(msg);
      continue;
    }

    // user：tool_result 要拆成 role:"tool" 消息，普通文本留在 user 轮
    std::string text;
    ordered_json tool_msgs = ordered_json::array();
    for (size_t k = 0; k < content.size(); ++k) {
      const json& b = content[k];
      std::string type = b.is_object() ? b.value("type", std::string("")) : std::string("");
      if (type == "text") {
        text += block_text(b);
      } else if (type == "tool_result") {
        std::string id = b.value("tool_use_id", std::string(""));
        std::string out;
        if (b.contains("content")) {
          out = blocks_to_text(b["content"]);
        }
        ordered_json tm;
        tm["role"] = "tool";
        tm["tool_call_id"] = id;
        tm["content"] = out;
        tool_msgs.push_back(tm);
      } else if (type == "image" || type == "document") {
        text += "[media omitted]";
      }
    }
    for (size_t k = 0; k < tool_msgs.size(); ++k) {
      messages.push_back(tool_msgs[k]);
    }
    if (!text.empty() || tool_msgs.empty()) {
      messages.push_back(ordered_json{{"role", "user"}, {"content", text}});
    }
  }

  chat = ordered_json::object();
  chat["messages"] = messages;
  if (body.contains("model") && body["model"].is_string()) {
    chat["model"] = body["model"];
  }

  // 采样参数
  const char* nums[] = {"max_tokens", "temperature", "top_p", "top_k", nullptr};
  for (int i = 0; nums[i]; ++i) {
    if (body.contains(nums[i]) && body[nums[i]].is_number()) {
      chat[nums[i]] = body[nums[i]];
    }
  }
  if (body.contains("stop_sequences") && body["stop_sequences"].is_array()) {
    chat["stop"] = body["stop_sequences"];
  }
  if (body.contains("stream")) {
    chat["stream"] = body["stream"];
  }
  if (body.contains("metadata")) {
    chat["metadata"] = body["metadata"];
  }

  // thinking: {"type":"enabled"/"disabled","budget_tokens":N}
  if (body.contains("thinking") && body["thinking"].is_object()) {
    std::string t = body["thinking"].value("type", std::string(""));
    if (t == "disabled") {
      chat["thinking"] = false;
    } else if (t == "enabled") {
      chat["thinking"] = true;
      // budget_tokens：模型没有"思考长度"档位，但服务端可以在思考段到量时补上结束标记，
      // 语义上正好等于"思考不超过这些 token"。
      if (body["thinking"].contains("budget_tokens") && body["thinking"]["budget_tokens"].is_number()) {
        long bt = body["thinking"]["budget_tokens"].get<long>();
        if (bt > 0) {
          chat["thinking_budget"] = (bt > 1000000000L) ? 1000000000 : (int)bt;
        }
      }
    }
  }

  // tools：Anthropic 用 input_schema，OpenAI 用 function.parameters
  if (body.contains("tools")) {
    if (!body["tools"].is_array()) {
      err = "'tools' must be an array";
      return false;
    }
    ordered_json tools = ordered_json::array();
    for (size_t i = 0; i < body["tools"].size(); ++i) {
      const json& t = body["tools"][i];
      if (!t.is_object()) {
        continue;
      }
      std::string name = t.value("name", std::string(""));
      if (name.empty()) {
        continue;
      }
      ordered_json f;
      f["type"] = "function";
      f["function"]["name"] = name;
      f["function"]["description"] = t.value("description", std::string(""));
      f["function"]["parameters"] =
          t.contains("input_schema") ? t["input_schema"] : json{{"type", "object"}, {"properties", json::object()}};
      tools.push_back(f);
    }
    if (!tools.empty()) {
      chat["tools"] = tools;
    }
  }

  if (body.contains("tool_choice")) {
    const json& tc = body["tool_choice"];
    std::string type = tc.is_string() ? tc.get<std::string>() : tc.value("type", std::string("auto"));
    if (type == "auto") {
      chat["tool_choice"] = "auto";
    } else if (type == "any") {
      chat["tool_choice"] = "required";
    } else if (type == "none") {
      chat["tool_choice"] = "none";
    } else if (type == "tool") {
      std::string name = tc.value("name", std::string(""));
      if (name.empty()) {
        err = "tool_choice.type=tool requires 'name'";
        return false;
      }
      chat["tool_choice"] = ordered_json{{"type", "function"}, {"function", ordered_json{{"name", name}}}};
    } else {
      err = "unsupported tool_choice.type: '" + type + "'";
      return false;
    }
    if (tc.is_object() && tc.contains("disable_parallel_tool_use") && truthy(tc["disable_parallel_tool_use"], false)) {
      chat["parallel_tool_calls"] = false;
    }
  }

  return true;
}

void anthropic_error(ResponseWriter& w, int status, const std::string& type, const std::string& msg) {
  ordered_json e;
  e["type"] = "error";
  e["error"]["type"] = type;
  e["error"]["message"] = msg;
  w.write_full(status, safe_dump(e), "application/json");
}

// ---------------------------------------------------------------- 响应构造

static ordered_json tool_use_json(const AccHandler::Call& call) {
  ordered_json b;
  b["type"] = "tool_use";
  b["id"] = call.id;
  b["name"] = call.name;
  ordered_json input = ordered_json::object();
  if (!call.args.empty()) {
    try {
      json parsed = json::parse(call.args);
      if (parsed.is_object()) {
        input = parsed;
      }
    } catch (...) {
    }
  }
  b["input"] = input;
  return b;
}

std::string anthropic_stop_reason(const GenResult& res, bool has_tools, std::string& stop_sequence) {
  stop_sequence.clear();
  if (has_tools) {
    return "tool_use";
  }
  if (res.finish_reason == "length") {
    return "max_tokens";
  }
  if (!res.stop_string.empty()) {
    stop_sequence = res.stop_string;
    return "stop_sequence";
  }
  return "end_turn";
}

static ordered_json anthropic_usage(const GenResult& res) {
  long cached = res.reused_tokens > 0 ? res.reused_tokens : 0;
  long input = res.prompt_tokens - cached;
  if (input < 0) {
    input = 0;
  }
  ordered_json u;
  u["input_tokens"] = input;
  u["output_tokens"] = res.completion_tokens;
  u["cache_read_input_tokens"] = cached;
  return u;
}

ordered_json anthropic_message(const std::string& id, const std::string& model, const AccHandler& acc,
                               const GenResult& res) {
  ordered_json content = ordered_json::array();
  if (!acc.reasoning.empty()) {
    ordered_json b;
    b["type"] = "thinking";
    b["thinking"] = acc.reasoning;
    b["signature"] = "";
    content.push_back(b);
  }
  if (!acc.text.empty()) {
    ordered_json b;
    b["type"] = "text";
    b["text"] = acc.text;
    content.push_back(b);
  }
  for (size_t i = 0; i < acc.calls.size(); ++i) {
    content.push_back(tool_use_json(acc.calls[i]));
  }

  std::string stop_sequence;
  std::string stop_reason = anthropic_stop_reason(res, !acc.calls.empty(), stop_sequence);

  ordered_json msg;
  msg["id"] = id;
  msg["type"] = "message";
  msg["role"] = "assistant";
  msg["content"] = content;
  msg["model"] = model;
  msg["stop_reason"] = stop_reason;
  msg["stop_sequence"] = stop_sequence.empty() ? ordered_json(nullptr) : ordered_json(stop_sequence);
  msg["usage"] = anthropic_usage(res);
  return msg;
}

// ---------------------------------------------------------------- 流式出口

bool AnthropicSse::send(const std::string& event, const ordered_json& data) {
  if (m_gone) {
    return false;
  }
  if (!m_w.write_sse_event(event, safe_dump(data))) {
    m_gone = true;
    return false;
  }
  return true;
}

void AnthropicSse::start() {
  ordered_json msg;
  msg["id"] = m_id;
  msg["type"] = "message";
  msg["role"] = "assistant";
  msg["content"] = ordered_json::array();
  msg["model"] = m_model;
  msg["stop_reason"] = nullptr;
  msg["stop_sequence"] = nullptr;
  msg["usage"] = ordered_json{{"input_tokens", m_input_tokens}, {"output_tokens", 0}};
  ordered_json d;
  d["type"] = "message_start";
  d["message"] = msg;
  send("message_start", d);
}

bool AnthropicSse::open_thinking() {
  m_think_idx = m_next++;
  ordered_json cb;
  cb["type"] = "thinking";
  cb["thinking"] = "";
  ordered_json d;
  d["type"] = "content_block_start";
  d["index"] = m_think_idx;
  d["content_block"] = cb;
  m_think_open = true;
  return send("content_block_start", d);
}

bool AnthropicSse::close_thinking() {
  if (!m_think_open) {
    return true;
  }
  ordered_json d;
  d["type"] = "content_block_delta";
  d["index"] = m_think_idx;
  d["delta"] = ordered_json{{"type", "signature_delta"}, {"signature", ""}};
  if (!send("content_block_delta", d)) {
    return false;
  }
  ordered_json s;
  s["type"] = "content_block_stop";
  s["index"] = m_think_idx;
  m_think_open = false;
  return send("content_block_stop", s);
}

bool AnthropicSse::open_text() {
  m_text_idx = m_next++;
  ordered_json cb;
  cb["type"] = "text";
  cb["text"] = "";
  ordered_json d;
  d["type"] = "content_block_start";
  d["index"] = m_text_idx;
  d["content_block"] = cb;
  m_text_open = true;
  return send("content_block_start", d);
}

bool AnthropicSse::close_text() {
  if (!m_text_open) {
    return true;
  }
  ordered_json d;
  d["type"] = "content_block_stop";
  d["index"] = m_text_idx;
  m_text_open = false;
  return send("content_block_stop", d);
}

bool AnthropicSse::open_tool(const std::string& id, const std::string& name) {
  m_tool_idx = m_next++;
  ordered_json cb;
  cb["type"] = "tool_use";
  cb["id"] = id;
  cb["name"] = name;
  ordered_json d;
  d["type"] = "content_block_start";
  d["index"] = m_tool_idx;
  d["content_block"] = cb;
  m_tool_open = true;
  m_tools++;
  return send("content_block_start", d);
}

bool AnthropicSse::on_text(bool reasoning, const std::string& text) {
  if (m_gone || text.empty()) {
    return !m_gone;
  }
  if (reasoning) {
    if (m_text_open && !close_text()) {
      return false;
    }
    if (!m_think_open && !open_thinking()) {
      return false;
    }
    ordered_json d;
    d["type"] = "content_block_delta";
    d["index"] = m_think_idx;
    d["delta"] = ordered_json{{"type", "thinking_delta"}, {"thinking", text}};
    return send("content_block_delta", d);
  }
  if (m_think_open && !close_thinking()) {
    return false;
  }
  if (!m_text_open && !open_text()) {
    return false;
  }
  ordered_json d;
  d["type"] = "content_block_delta";
  d["index"] = m_text_idx;
  d["delta"] = ordered_json{{"type", "text_delta"}, {"text", text}};
  return send("content_block_delta", d);
}

bool AnthropicSse::on_tool_start(int index, const std::string& id, const std::string& name) {
  (void)index;
  if (m_gone) {
    return false;
  }
  if (!close_thinking() || !close_text()) {
    return false;
  }
  return open_tool(id, name);
}

bool AnthropicSse::on_tool_args(int index, const std::string& frag) {
  (void)index;
  if (m_gone || frag.empty() || !m_tool_open) {
    return !m_gone;
  }
  ordered_json d;
  d["type"] = "content_block_delta";
  d["index"] = m_tool_idx;
  d["delta"] = ordered_json{{"type", "input_json_delta"}, {"partial_json", frag}};
  return send("content_block_delta", d);
}

bool AnthropicSse::on_tool_end(int index, const std::string& args) {
  (void)index;
  (void)args;
  if (m_gone || !m_tool_open) {
    return !m_gone;
  }
  ordered_json d;
  d["type"] = "content_block_stop";
  d["index"] = m_tool_idx;
  m_tool_open = false;
  return send("content_block_stop", d);
}

bool AnthropicSse::finish(const std::string& stop_reason, const std::string& stop_sequence, long output_tokens) {
  if (!close_thinking() || !close_text()) {
    return false;
  }
  if (m_tool_open) {
    ordered_json d;
    d["type"] = "content_block_stop";
    d["index"] = m_tool_idx;
    m_tool_open = false;
    if (!send("content_block_stop", d)) {
      return false;
    }
  }
  ordered_json delta;
  delta["stop_reason"] = stop_reason;
  delta["stop_sequence"] = stop_sequence.empty() ? ordered_json(nullptr) : ordered_json(stop_sequence);
  ordered_json d;
  d["type"] = "message_delta";
  d["delta"] = delta;
  d["usage"] = ordered_json{{"output_tokens", output_tokens}};
  if (!send("message_delta", d)) {
    return false;
  }
  ordered_json s;
  s["type"] = "message_stop";
  return send("message_stop", s);
}

void AnthropicSse::fail(const std::string& msg) {
  ordered_json e;
  e["type"] = "error";
  e["error"] = ordered_json{{"type", "server_error"}, {"message", msg}};
  send("error", e);
}
