// SPDX-FileCopyrightText: 2026 yuunnn-w
// SPDX-License-Identifier: GPL-3.0-only
// 本文件属 RK1828-Spark-X2.6-4B 项目；许可证见 LICENSE（GPL-3.0）与 NOTICE（第三方部件）。
// sse.h — OpenAI 流式出口（chat.completion.chunk 与 Responses API 事件）
#ifndef _RKNN_SPARK_SSE_H_
#define _RKNN_SPARK_SSE_H_

#include <algorithm>
#include <utility>

#include "stream.h"

class ChatSse : public StreamHandler {
 public:
  ChatSse(ResponseWriter& w, const std::string& id, const std::string& model, bool stream_tools = true)
      : m_w(w), m_id(id), m_model(model), m_stream_tools(stream_tools) {}

  ordered_json base() const {
    ordered_json j;
    j["id"] = m_id;
    j["object"] = "chat.completion.chunk";
    j["created"] = (long)time(NULL);
    j["model"] = m_model;
    j["system_fingerprint"] = g_fingerprint;
    return j;
  }

  void emit_role(bool tools) {
    ordered_json delta;
    delta["role"] = "assistant";
    if (!tools) {
      delta["content"] = "";
    }
    emit_delta(delta);
  }

  bool on_text(bool reasoning, const std::string& text) override {
    ordered_json delta;
    delta[reasoning ? "reasoning_content" : "content"] = text;
    return emit_delta(delta);
  }

  bool on_tool_start(int index, const std::string& id, const std::string& name) override {
    ordered_json tc;
    tc["index"] = index;
    if (!m_stream_tools) {
      tc["id"] = id;
      tc["type"] = "function";
      tc["function"]["name"] = name;
      tc["function"]["arguments"] = "";
      m_cur = tc;
      return true;
    }
    tc["id"] = id;
    tc["type"] = "function";
    tc["function"]["name"] = name;
    tc["function"]["arguments"] = "";
    ordered_json delta;
    delta["tool_calls"] = ordered_json::array({tc});
    return emit_delta(delta);
  }

  bool on_tool_args(int index, const std::string& frag) override {
    if (!m_stream_tools) {
      if (m_cur.is_object() && m_cur.contains("function")) {
        std::string acc = m_cur["function"].value("arguments", std::string(""));
        m_cur["function"]["arguments"] = acc + frag;
      }
      return true;
    }
    ordered_json tc;
    tc["index"] = index;
    tc["function"]["arguments"] = frag;
    ordered_json delta;
    delta["tool_calls"] = ordered_json::array({tc});
    return emit_delta(delta);
  }

  bool on_tool_end(int index, const std::string& args) override {
    (void)index;
    (void)args;
    if (!m_stream_tools && m_cur.is_object()) {
      m_buf_calls.push_back(m_cur);
      m_cur = ordered_json::object();
    }
    return true;
  }

  bool emit_delta(const ordered_json& delta) {
    ordered_json j = base();
    ordered_json ch;
    ch["index"] = 0;
    ch["delta"] = delta;
    ch["finish_reason"] = nullptr;
    j["choices"] = ordered_json::array({ch});
    return m_w.write_sse_data(safe_dump(j));
  }

  bool emit_final(const std::string& finish, const json* usage, const json* timings = NULL) {
    if (!m_stream_tools && !m_buf_calls.empty()) {
      ordered_json delta;
      delta["tool_calls"] = m_buf_calls;
      if (!emit_delta(delta)) {
        return false;
      }
    }
    ordered_json j = base();
    ordered_json ch;
    ch["index"] = 0;
    ch["delta"] = ordered_json::object();
    ch["finish_reason"] = finish;
    j["choices"] = ordered_json::array({ch});
    if (timings) {
      j["timings"] = *timings;
    }
    if (!m_w.write_sse_data(safe_dump(j))) {
      return false;
    }
    if (usage) {
      ordered_json u = base();
      u["choices"] = ordered_json::array();
      u["usage"] = *usage;
      if (timings) {
        u["timings"] = *timings;
      }
      return m_w.write_sse_data(safe_dump(u));
    }
    return true;
  }

 private:
  ResponseWriter& m_w;
  std::string m_id, m_model;
  bool m_stream_tools = true;
  ordered_json m_cur = ordered_json::object();
  ordered_json m_buf_calls = ordered_json::array();
};

// ------------------------------------------------------------------ /v1/completions 的 text_completion.chunk 出口
// 这条路径没有 chat 模板，也没有通道分离：直接把生成片段按原样发出去
class CompletionSse : public TextSink {
 public:
  CompletionSse(ResponseWriter& w, const std::string& id, const std::string& model)
      : m_w(w), m_id(id), m_model(model) {}

  bool on_text(const std::string& piece) override {
    if (piece.empty()) {
      return true;
    }
    ordered_json ch;
    ch["text"] = piece;
    ch["index"] = 0;
    ch["logprobs"] = nullptr;
    ch["finish_reason"] = nullptr;
    return send(base(), ch, NULL);
  }

  bool emit_final(const std::string& finish, const json* usage, const json* timings) {
    ordered_json ch;
    ch["text"] = "";
    ch["index"] = 0;
    ch["logprobs"] = nullptr;
    ch["finish_reason"] = finish;
    if (!send(base(), ch, timings)) {
      return false;
    }
    if (usage) {
      ordered_json j = base();
      j["choices"] = ordered_json::array();
      j["usage"] = *usage;
      if (timings) {
        j["timings"] = *timings;
      }
      if (!m_w.write_sse_data(safe_dump(j))) {
        m_gone = true;
        return false;
      }
    }
    return true;
  }

 private:
  bool send(const ordered_json& head, const ordered_json& choice, const json* timings) {
    ordered_json j = head;
    j["choices"] = ordered_json::array({choice});
    if (timings) {
      j["timings"] = *timings;
    }
    if (!m_w.write_sse_data(safe_dump(j))) {
      m_gone = true;
      return false;
    }
    return true;
  }

  ordered_json base() const {
    ordered_json j;
    j["id"] = m_id;
    j["object"] = "text_completion";
    j["created"] = (long)time(NULL);
    j["model"] = m_model;
    j["system_fingerprint"] = g_fingerprint;
    return j;
  }

  ResponseWriter& m_w;
  std::string m_id, m_model;
  bool m_gone = false;
};

// ------------------------------------------------------------------ OpenAI Responses API 出口
class ResponsesSse : public StreamHandler {
 public:
  ResponsesSse(ResponseWriter& w, const std::string& id, const std::string& model)
      : m_w(w), m_id(id), m_model(model) {}

  void emit_created() {
    ordered_json r = basic("in_progress");
    ordered_json j;
    j["type"] = "response.created";
    j["response"] = r;
    send(j);
    j = ordered_json::object();
    j["type"] = "response.in_progress";
    j["response"] = r;
    send(j);
  }

  bool on_text(bool reasoning, const std::string& text) override {
    if (reasoning) {
      if (!ensure_reasoning()) {
        return false;
      }
      ordered_json j;
      j["type"] = "response.reasoning_text.delta";
      j["item_id"] = m_reasoning_id;
      j["output_index"] = m_reasoning_index;
      j["content_index"] = 0;
      j["delta"] = text;
      if (!send(j)) {
        return false;
      }
      m_reasoning += text;
      return true;
    }
    if (!ensure_message()) {
      return false;
    }
    if (!send_text_delta(text)) {
      return false;
    }
    m_text += text;
    return true;
  }

  bool on_tool_start(int index, const std::string& id, const std::string& name) override {
    (void)index;
    m_cur = Call();
    m_cur.id = "fc_" + rand_hex(16);
    m_cur.call_id = id;
    m_cur.name = name;
    m_cur.output_index = m_next_output++;
    ordered_json item;
    item["type"] = "function_call";
    item["id"] = m_cur.id;
    item["call_id"] = m_cur.call_id;
    item["name"] = m_cur.name;
    item["arguments"] = "";
    item["status"] = "in_progress";
    ordered_json j;
    j["type"] = "response.output_item.added";
    j["output_index"] = m_cur.output_index;
    j["item"] = item;
    return send(j);
  }

  bool on_tool_args(int index, const std::string& frag) override {
    (void)index;
    m_cur.args += frag;
    ordered_json j;
    j["type"] = "response.function_call_arguments.delta";
    j["item_id"] = m_cur.id;
    j["output_index"] = m_cur.output_index;
    j["delta"] = frag;
    return send(j);
  }

  bool on_tool_end(int index, const std::string& args) override {
    (void)index;
    if (m_cur.args.empty()) {
      m_cur.args = args.empty() ? "{}" : args;
    }
    ordered_json d;
    d["type"] = "response.function_call_arguments.done";
    d["item_id"] = m_cur.id;
    d["output_index"] = m_cur.output_index;
    d["arguments"] = m_cur.args;
    if (!send(d)) {
      return false;
    }
    ordered_json item = function_call_item(m_cur, "completed");
    ordered_json j;
    j["type"] = "response.output_item.done";
    j["output_index"] = m_cur.output_index;
    j["item"] = item;
    if (!send(j)) {
      return false;
    }
    m_out.push_back(Item(m_cur.output_index, item));
    m_tools++;
    m_cur = Call();
    return true;
  }

  void finish(const json& usage, const std::string& status) {
    if (m_reasoning_open) {
      ordered_json d;
      d["type"] = "response.reasoning_text.done";
      d["item_id"] = m_reasoning_id;
      d["output_index"] = m_reasoning_index;
      d["content_index"] = 0;
      d["text"] = m_reasoning;
      send(d);
      ordered_json item = reasoning_item("completed");
      item["content"] = ordered_json::array(
          {ordered_json{{"type", "reasoning_text"}, {"text", m_reasoning}}});
      ordered_json j;
      j["type"] = "response.output_item.done";
      j["output_index"] = m_reasoning_index;
      j["item"] = item;
      send(j);
      m_out.push_back(Item(m_reasoning_index, item));
    }
    if (m_msg_open) {
      ordered_json d;
      d["type"] = "response.output_text.done";
      d["item_id"] = m_msg_id;
      d["output_index"] = m_msg_index;
      d["content_index"] = 0;
      d["text"] = m_text;
      send(d);
      ordered_json item = message_item("completed");
      ordered_json j;
      j["type"] = "response.output_item.done";
      j["output_index"] = m_msg_index;
      j["item"] = item;
      send(j);
      m_out.push_back(Item(m_msg_index, item));
    }

    std::sort(m_out.begin(), m_out.end(), [](const Item& a, const Item& b) { return a.index < b.index; });
    ordered_json output = ordered_json::array();
    for (size_t i = 0; i < m_out.size(); ++i) {
      output.push_back(m_out[i].item);
    }

    ordered_json r = basic(status);
    r["output"] = output;
    r["usage"] = usage;
    if (status == "incomplete") {
      r["incomplete_details"] = ordered_json{{"reason", "max_output_tokens"}};
    }
    ordered_json j;
    j["type"] = "response.completed";
    j["response"] = r;
    send(j);
  }

  void fail(const std::string& msg) {
    ordered_json e;
    e["type"] = "error";
    e["error"] = ordered_json{{"type", "server_error"}, {"message", msg}};
    send(e);
  }

  int tool_count() const { return m_tools; }
  bool has_message() const { return m_msg_open; }
  const std::string& text() const { return m_text; }

 private:
  struct Call {
    std::string id, call_id, name, args;
    int output_index = 0;
  };
  struct Item {
    Item(int i, const ordered_json& j) : index(i), item(j) {}
    int index;
    ordered_json item;
  };

  bool send(const ordered_json& j) { return m_w.write_sse_data(safe_dump(j)); }

  ordered_json basic(const std::string& status) const {
    ordered_json r;
    r["id"] = m_id;
    r["object"] = "response";
    r["created_at"] = (long)time(NULL);
    r["status"] = status;
    r["model"] = m_model;
    r["output"] = ordered_json::array();
    return r;
  }

  ordered_json reasoning_item(const std::string& status) const {
    ordered_json item;
    item["type"] = "reasoning";
    item["id"] = m_reasoning_id;
    item["status"] = status;
    item["summary"] = ordered_json::array();
    item["content"] = ordered_json::array();
    item["encrypted_content"] = "";
    return item;
  }

  ordered_json message_item(const std::string& status) const {
    ordered_json item;
    item["type"] = "message";
    item["id"] = m_msg_id;
    item["status"] = status;
    item["role"] = "assistant";
    item["content"] = ordered_json::array(
        {ordered_json{{"type", "output_text"}, {"text", m_text}, {"annotations", ordered_json::array()}}});
    return item;
  }

  static ordered_json function_call_item(const Call& c, const std::string& status) {
    ordered_json item;
    item["type"] = "function_call";
    item["id"] = c.id;
    item["call_id"] = c.call_id;
    item["name"] = c.name;
    item["arguments"] = c.args;
    item["status"] = status;
    return item;
  }

  bool ensure_reasoning() {
    if (m_reasoning_open) {
      return true;
    }
    m_reasoning_open = true;
    m_reasoning_id = "rs_" + rand_hex(16);
    m_reasoning_index = m_next_output++;
    ordered_json item = reasoning_item("in_progress");
    ordered_json j;
    j["type"] = "response.output_item.added";
    j["output_index"] = m_reasoning_index;
    j["item"] = item;
    return send(j);
  }

  bool ensure_message() {
    if (m_msg_open) {
      return true;
    }
    m_msg_open = true;
    m_msg_id = "msg_" + rand_hex(16);
    m_msg_index = m_next_output++;
    ordered_json item = message_item("in_progress");
    item["content"] = ordered_json::array();
    ordered_json j;
    j["type"] = "response.output_item.added";
    j["output_index"] = m_msg_index;
    j["item"] = item;
    if (!send(j)) {
      return false;
    }
    ordered_json part;
    part["type"] = "output_text";
    part["text"] = "";
    part["annotations"] = ordered_json::array();
    ordered_json c;
    c["type"] = "response.content_part.added";
    c["item_id"] = m_msg_id;
    c["output_index"] = m_msg_index;
    c["content_index"] = 0;
    c["part"] = part;
    return send(c);
  }

  bool send_text_delta(const std::string& text) {
    ordered_json j;
    j["type"] = "response.output_text.delta";
    j["item_id"] = m_msg_id;
    j["output_index"] = m_msg_index;
    j["content_index"] = 0;
    j["delta"] = text;
    return send(j);
  }

  ResponseWriter& m_w;
  std::string m_id, m_model;
  bool m_reasoning_open = false;
  std::string m_reasoning_id;
  int m_reasoning_index = 0;
  std::string m_reasoning;
  bool m_msg_open = false;
  std::string m_msg_id;
  int m_msg_index = 0;
  std::string m_text;
  Call m_cur;
  std::vector<Item> m_out;
  int m_next_output = 0;
  int m_tools = 0;
};

#endif
