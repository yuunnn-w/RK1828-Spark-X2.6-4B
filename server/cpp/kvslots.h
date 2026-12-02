// SPDX-FileCopyrightText: 2026 yuunnn-w
// SPDX-License-Identifier: GPL-3.0-only
// 本文件属 RK1828-Spark-X2.6-4B 项目；许可证见 LICENSE（GPL-3.0）与 NOTICE（第三方部件）。
// kvslots.h — KV 槽位分页：主机内存里保存多个会话的 KV 镜像，卡上只放当前活跃的那一个
//
// 卡上只有一个会话槽（4B/64K 的 KV 已占满卡内存），但多个并发会话可以各自把 KV 存成主机侧镜像：
//   请求到达 → 在槽表里找"新提示词与本槽缓存共享最长前缀"的槽（同一会话的历史逐字相同的那一段）；
//   共享前缀正好是缓存末尾 → 只把新增的这一轮文本送给 runtime，前缀不重算（末端续接）；
//   共享前缀停在缓存中间（客户端不回放上一轮、改写了它、原样重放同一个请求）
//     → 把卡上的 KV 往回截到最近的一个"轮次接缝"再续写（部分命中，要靠启动自检确认运行时支持）；
//   命中但卡上是别的槽 → 先把卡上这个槽存成镜像，再把目标槽的镜像装回卡上（换入换出）；
//   没命中 → 槽数未满就新开一个，满了就按保留权重（score，见 kvslots.cpp 文件头的推导）驱逐。
// 生成结束后卡上的 KV 保持原样（keep_kv_after），所以同一会话连续对话不需要任何拷贝。
//
// 为什么用文本前缀而不是 token 前缀：compose_spark 是确定性的，同一会话下一轮的
// 完整提示词必然以"上一轮送进去的提示词"开头，逐字比较既便宜又不会误判。
// 部分复用只在轮次接缝处截断：<｜end▁of▁sentence｜><｜start▁of▁sentence｜> 这类控制标记的边界
// 两侧都是真实喂给模型的 token，截在那里不会把一个词切坏。这一点抄 llama.cpp：
// 它在 spans.is_user_start() 处建 context checkpoint，就是在轮次边界上留恢复点。
#ifndef _RKNN_SPARK_KVSLOTS_H_
#define _RKNN_SPARK_KVSLOTS_H_

#include <stdint.h>

#include <mutex>
#include <string>
#include <vector>

class Engine;
struct GenResult;
struct GenRequest;
struct PromptParts;

// 一个可以安全截断的位置。ch 是 kv_text 里的字符下标（从这里起要重新送进去），
// tok_raw 是 ids 里对应的 token 下标，tok 是按网格对齐之后的下标（两者之间那几个 token 的
// 文本会用 piece 拼出来一起送回去）。
struct RewindPoint {
  long ch = 0;
  long tok = 0;
  long tok_raw = 0;
};

struct SlotState {
  int id = -1;
  bool resident = false;         // 卡上的 KV 现在就是这个槽
  std::string prompt_text;       // 上次送进 runtime 的完整提示词（KV 里已经包含这段）
  long prompt_tokens = 0;        // 上面这段提示词的 token 数（runtime 口径）
  std::string gen_text;          // 上次生成的原始文本（拼 kv_text 用）
  long gen_tokens = 0;
  long kv_tokens = 0;            // runtime 单次报告的 n_total_tokens（本轮口径，只作诊断）
  std::string kv_text;           // 卡上 KV 对应的完整文本 = 提示词 + 生成文本
  std::vector<int32_t> ids;      // 这段 KV 的完整 token 序列（runtime 自己的 id）
  bool ids_exact = false;        // ids 是否完整可信（不完整就不做截断，只做末端续接）
  // ids 解码后的字符坐标：char_at[i] = ids[0..i+1) 解码出来的字符数；
  // text_at = 我们的提示词文本在解码串里的起始字符位置（两个锚点验证过才可信）。
  // 有了这张表，"文本上的分歧位置"就能换算成"真实的 token 边界"，而不是靠估。
  std::vector<uint32_t> char_at;
  long text_at = -1;
  bool map_ok = false;
  long ckpt_hi = 0;              // 确实被整段 prefill 覆盖过（或被换入）的最大位置：截断点不能越过它
  std::vector<RewindPoint> rws;  // 可截断的接缝，按 ch 升序
  long kv_len = 0;               // 这段 KV 真实缓存的 token 数（多轮累加）
  long turns = 0;                // 这个会话服务过多少轮
  double act = 0.0;              // 衰减活跃度（指数衰减计数器）
  long saved_tokens = 0;         // 累计替后续请求省下的 prefill token（实测，不是估算）
  long last_used = 0;            // 秒级时间戳（/v1/slots 展示）
  long last_used_us = 0;         // 微秒时间戳（活跃度衰减用）
  long hits = 0;                 // 命中次数
  long hits_rewind = 0;          // 其中走"截到公共前缀"的次数
  bool saved = false;            // 主机侧是否存在与上面状态对应的镜像
  long saved_bytes = 0;
  std::string path;              // 主机侧镜像文件
  long save_ms = 0;              // 最近一次 save 耗时
  long load_ms = 0;              // 最近一次 load 耗时
  double score = 0;              // 只在 snapshot() 里填：此刻的保留权重（观察与调参用）
};

struct SlotPlan {
  int slot = -1;               // 选用的槽（<0 = 未启用槽位）
  int prefix_tokens = 0;       // 卡上已缓存、本次可以直接复用的前缀 token 数
  long keep_tokens = 0;        // 同上，long 口径
  long new_tokens = 0;         // 本次仍需重新 prefill 的 token 数（估算，命中率计量用）
  std::string send_text;       // 命中时本次要送给 runtime 的文本（截断后的尾巴 + 新的一轮）
  bool reused = false;         // 是否命中并沿用了已有 KV
  bool rewound = false;        // 命中但把 KV 往回截到了接缝（部分命中）
  bool loaded = false;         // 是否做了 存旧镜像 + 装新镜像
  long save_ms = 0;
  long load_ms = 0;
};

// 槽位策略。默认值即生产配置，全部可命令行覆盖（见 main.cpp）。
struct SlotPolicy {
  int max_slots = 0;
  // 前缀短于此 token 数就不建镜像（拷贝一段短 KV 比重新 prefill 还贵）。
  // 它只约束"换入/换出镜像"：卡上本来就有的 KV 复用是免费的，不受这个门槛限制。
  int min_prefix = 1024;
  long max_image_bytes = 0;   // 单个镜像上限（超出就丢弃该槽镜像）
  long max_total_bytes = 0;   // 所有镜像总预算（超出按 score/bytes 淘汰）
  bool rewind = true;         // 允许"截到最长公共前缀"的部分命中（是否真能用靠启动自检）
  bool swap = true;           // 允许把不活跃的会话存成主机镜像再换回卡上（同上）
  double tau_sec = 1800;      // 活跃度衰减时间常数 τ（半衰期 = τ·ln2）
  double len_gamma = 1.0;     // 长度权重指数：0=纯 LRU，1=期望省下的 prefill token
  double keep_floor = 0.25;   // 公共前缀占这段缓存的比例下限（llama.cpp 的 f_keep）
  double sim_floor = 0.10;    // 公共前缀占新提示词的比例下限（llama.cpp 的 f_sim）
  int align = -1;             // 截断点对齐：-1=用引擎的 kv_align，0=不对齐
};

// 启动自检得到的能力位。没验证过的能力一律不用（默认全 false）。
struct SlotCaps {
  bool tail = false;         // 卡上 KV 原样保留，下一轮只送新增文本
  bool swap = false;         // save→clear→load 之后仍能在镜像末尾续接
  bool rewind = false;       // 把卡上（驻留）的 KV 往回截到接缝后仍能续接
  bool rewind_after_swap = false;  // 换入镜像之后再截断续接（两个能力叠加，单独验一次）
};

// 缓存效果的累计计量（/metrics、/v1/slots）。命中率 = hit / req。
struct SlotStats {
  long req = 0;               // 走过槽位判断的请求数
  long hit = 0;               // 复用了已有 KV 的请求数（含部分命中）
  long hit_rewind = 0;        // 其中部分命中
  long miss = 0;              // 冷启动
  long reused_tokens = 0;     // 累计省下的 prefill token
  long reprefill_tokens = 0;  // 命中但仍要重算的那一段（接缝之后）
  long img_saved = 0, img_loaded = 0, img_dropped = 0, img_wasted = 0;
  long save_ms = 0, load_ms = 0;
  long swap_attempts = 0;     // 试图换入镜像的次数（区分"没换入"与"换入失败"）
  long truncate_fail = 0;     // 截断/续接失败次数（会让 rewind 能力关掉）
  long reuse_retry = 0;       // 命中后生成失败 -> 退回整段重算的次数（保证一次命中不会变成一次 500）
  long session_resets = 0;    // 因会话级设置改动而主动放弃命中的次数（放弃是真的会丢上下文）
  // 续接的落点核对：让 runtime 从第 keep 个 token 往后重新数一遍，它数出来的应当就是原来那段。
  // 对不上不代表结果错（runtime 也可能自己补了模板标记），但它是一次免费的正误旁证。
  long seam_checked = 0, seam_mismatch = 0;
};

class KvSlots {
 public:
  void configure(const SlotPolicy& policy, const std::string& dir);
  bool enabled() const { return m_max > 0; }
  int max_slots() const { return m_max; }
  int min_prefix() const { return m_min_prefix; }
  const std::string& dir() const { return m_dir; }
  SlotPolicy policy() const;
  SlotCaps caps() const;
  void set_caps(const SlotCaps& c);
  SlotStats stats() const;

  // 用真实请求走一遍"末端续接 / 截到接缝 / 换出换回"，逐语义检查模型还看不看得见上下文，
  // 得到能力位。判据不用 runtime 的 n_reuse_tokens（实测这条路径它恒为 0）。
  SlotCaps selftest(Engine& eng);

  // 选出本次请求要用的槽，必要时把它的 KV 装回卡上并对齐前缀。调用方保证串行。
  // prompt_text = 本次的完整提示词文本；gr = 参数已定好的生成请求（只读，用来判断这次请求
  // 会不会改动 runtime 的会话级设置 —— 那会让卡上的 KV 被顺手清掉，命中就成了假的）；
  // new_tokens_est = 本次提示词的 token 估算（用于 f_sim 门槛与计量；<=0 时本函数自己数）。
  SlotPlan acquire(Engine& eng, const std::string& prompt_text, const GenRequest& gr, long new_tokens_est);

  // 生成结束：记录这个槽当前的提示词与生成结果，让它成为卡上的活跃槽，并算出下一轮可用的截断点
  void commit(Engine& eng, int slot_id, const PromptParts& pp, const GenResult& res, long claimed_prefix);

  // 生成失败：卡上状态不可信，清掉 KV 并丢弃该槽
  void invalidate(Engine& eng, int slot_id);

  // 命中路径失败、调用方要整段重算：清掉这个槽（卡上那段 KV 已经不可信），并记一次数
  void note_failed_reuse(int slot_id);

  // 清空所有槽记录与镜像（模型重载、槽配置变化、服务退出时用）
  void reset(Engine& eng);

  std::vector<SlotState> snapshot() const;
  long image_bytes() const;
  long resident_id() const;

 private:
  bool save_image(Engine& eng, SlotState& s, bool force = false);
  bool load_image(Engine& eng, SlotState& s);
  void drop_image(SlotState& s);
  SlotState* pick_victim(const SlotState* avoid);
  long total_bytes_unlocked() const;
  void enforce_budget(SlotState* keep);
  void reset_unlocked(Engine& eng);

  // 保留权重：期望未来省下的 prefill 工作量 = 衰减活跃度 × 长度权重（推导见 kvslots.cpp 文件头）
  double score_unlocked(const SlotState& s) const;
  bool image_worthwhile_unlocked(const SlotState& s) const;
  double swap_cost_tokens_unlocked(const SlotState& s) const;
  int align_tokens(const Engine& eng) const;

  // 部分复用：新提示词与本槽缓存的最长公共前缀落到一个真实 token 边界上。
  // 返回可复用的 token 数（0 = 不成立）；cut->ch 是"要从新提示词的第几个字符起重送"，
  // cut->tok 是对齐后的 token 下标（两者由同一张字符表换算出来，所以一定对应同一个位置）。
  long match_rewind(const Engine& eng, const SlotState& s, const std::string& prompt_text, RewindPoint* cut) const;

  // 用本次生成把 ids/char_at 这两张表续上，并验证"我们的文本在解码串里的起点"（锚点）。
  // 只有在允许部分复用时才建（要解码整段 ids，是有代价的）。
  void build_char_map(Engine& eng, SlotState& s, const std::string& prompt_text, long claimed_prefix);
  // 文本字符位置（原文坐标）-> token 下标：先换算成"去掉标记"的坐标再查字符表，
  // 必须正好落在 token 边界上，否则返回 -1
  long tok_for_char(const SlotState& s, const std::string& text, long ch) const;

  // piece 坐标 <-> 原文坐标 的两个方向
  long plain_for_tok(const SlotState& s, long tok) const;
  long raw_for_plain(const SlotState& s, const std::string& text, long plain) const;

  // 记下一轮可以截断的接缝（轮次起点、生成引导起点、整段提示词末尾）
  void build_rewind_points(SlotState& s, const PromptParts& pp);

  int m_max = 0;
  int m_min_prefix = 1024;
  long m_max_image_bytes = 0;
  long m_max_total_bytes = 0;
  SlotPolicy m_pol;
  SlotCaps m_caps;
  SlotStats m_st;
  // 从真实请求里学的单价：prefill 每 token 多少毫秒、存/取镜像每 token 多少毫秒。
  // 只用来把"换入换出的时间"折算成 token，不参与正确性判断。
  double m_pf_ms_per_tok = 0.0;
  double m_save_ms_per_tok = 0.0;
  double m_load_ms_per_tok = 0.0;
  mutable bool m_map_warned = false;  // 建表/找不到截断点这类话只说一次，别刷屏
  mutable long m_cut_warned_at = 0;
  std::string m_dir;
  std::vector<SlotState> m_slots;
  mutable std::mutex m_mu;
};

#endif
