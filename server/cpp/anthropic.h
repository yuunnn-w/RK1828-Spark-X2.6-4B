// SPDX-FileCopyrightText: 2026 yuunnn-w
// SPDX-License-Identifier: GPL-3.0-only
// 本文件属 RK1828-Spark-X2.6-4B 项目；许可证见 LICENSE（GPL-3.0）与 NOTICE（第三方部件）。
// anthropic.h — Anthropic Messages API 兼容层（/v1/messages、/v1/messages/count_tokens）
#ifndef _RKNN_SPARK_ANTHROPIC_H_
#define _RKNN_SPARK_ANTHROPIC_H_

#include <string>

#include "app.h"
#include "stream.h"

// 把 Anthropic Messages 请求改写成等价的 OpenAI chat 请求，后续复用同一条生成链路。
bool anthropic_to_chat(const json& body, ordered_json& chat, std::string& err);

// Anthropic 的错误体：{"type":"error","error":{"type":...,"message":...}}
void anthropic_error(ResponseWriter& w, int status, const std::string& type, const std::string& msg);

// 非流式响应体
ordered_json anthropic_message(const std::string& id, const std::string& model, const AccHandler& acc,
                               const GenResult& res);

// OpenAI finish_reason -> Anthropic stop_reason；空 stop_sequence 表示没有命中停止串
std::string anthropic_stop_reason(const GenResult& res, bool has_tools, std::string& stop_sequence);

// 流式出口：message_start / content_block_* / message_delta / message_stop
class AnthropicSse : public StreamHandler {
 public:
  AnthropicSse(ResponseWriter& w, const std::string& id, const std::string& model, long input_tokens)
      : m_w(w), m_id(id), m_model(model), m_input_tokens(input_tokens) {}

  void start();
  bool on_text(bool reasoning, const std::string& text) override;
  bool on_tool_start(int index, const std::string& id, const std::string& name) override;
  bool on_tool_args(int index, const std::string& frag) override;
  bool on_tool_end(int index, const std::string& args) override;

  bool finish(const std::string& stop_reason, const std::string& stop_sequence, long output_tokens);
  void fail(const std::string& msg);
  int tool_count() const { return m_tools; }

 private:
  bool send(const std::string& event, const ordered_json& data);
  bool open_thinking();
  bool close_thinking();
  bool open_text();
  bool close_text();
  bool open_tool(const std::string& id, const std::string& name);

  ResponseWriter& m_w;
  std::string m_id, m_model;
  long m_input_tokens = 0;
  int m_next = 0;
  int m_think_idx = -1, m_text_idx = -1, m_tool_idx = -1;
  bool m_think_open = false, m_text_open = false, m_tool_open = false;
  bool m_gone = false;
  int m_tools = 0;
};

#endif
