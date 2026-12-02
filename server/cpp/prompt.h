// SPDX-FileCopyrightText: 2026 yuunnn-w
// SPDX-License-Identifier: GPL-3.0-only
// 本文件属 RK1828-Spark-X2.6-4B 项目；许可证见 LICENSE（GPL-3.0）与 NOTICE（第三方部件）。
// prompt.h — Spark-X2.6 的对话模板组装（system / 各轮标记 / 工具说明 / 生成引导）
#ifndef _RKNN_SPARK_PROMPT_H_
#define _RKNN_SPARK_PROMPT_H_

#include <string>
#include <vector>

#include <nlohmann/json.hpp>

using nlohmann::json;
using nlohmann::ordered_json;

struct PromptParts {
  std::string system;      // 完整 system 块（system_in_prompt=off 时交给 runtime）
  std::string prefix;      // 用户轮起始标记（system_in_prompt=off 时）
  std::string postfix;     // 生成引导（system_in_prompt=off 时）
  std::string text;        // 本轮文本（多轮历史已串在里面）
  std::string last_role;   // 最后一轮的角色（user/assistant/tool）
  // 每一轮在 text 里的起始字符下标（即"上一轮的结束标记"的位置），升序。
  // KV 槽位要靠它做"截到最近一轮边界"的部分复用：只有这种位置两边都是真正的
  // 结束/开始标记 token，截在那里不会把一个词切坏。只在 system_in_prompt=true
  // （生产默认，整段 ChatML 都在 text 里）时填，其它形状下坐标对不上，留空。
  std::vector<size_t> turn_seams;
  // 生成引导（<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|Bot|> + 思考标记）在 text 里的起点。
  // 它同样是一个轮次接缝：客户端只回放历史、不带上一轮思考时，
  // 能复用的最长前缀正好截止到这里，所以把它一起记进可截断点。
  size_t guide_offset = 0;
  bool guide_offset_valid = false;
  // 生成是从哪一段开始的：true = 末尾接的是思考开标记（模型先写思考，后写正文）
  bool gen_in_thinking = false;
  bool ok = true;
  std::string err;
};

// 按官方 chat_template 组装：默认 system + thinking_effort 说明 + 工具清单 + 首条 system，
// 之后是 Spark 的多轮标记。system_in_prompt=true 时整段（含 system 块）写进 text。
PromptParts compose_spark(const json& messages, bool thinking, const std::string& default_system, const json& tools,
                          const std::string& reasoning_effort, bool inject_effort, bool system_in_prompt,
                          const std::string& forced_tool, bool require_tool, bool single_tool);

#endif
