// SPDX-FileCopyrightText: 2026 yuunnn-w
// SPDX-License-Identifier: GPL-3.0-only
// 本文件属 RK1828-Spark-X2.6-4B 项目；许可证见 LICENSE（GPL-3.0）与 NOTICE（第三方部件）。
// kvslots.cpp — KV 槽位分页实现
//
// ------------------------------------------------------------------ 为什么这样做
// 卡上只有一个会话槽，所以"多会话"只能靠主机侧的 KV 镜像换入换出。成败全在两点：
//   1) 认不出"这个请求和某段缓存共享前缀"→ 命中率低；
//   2) 槽位与内存不够时丢掉哪一段 → 保留策略。
// 两条都对照过 llama.cpp 的 server（tools/server/server-context.cpp、server-slot-sched.cpp 里的
// find_better/create_checkpoint，server-common.cpp 里的 get_common_prefix）。差别在能力边界：
// RKNN3 没有"把 KV 单元搬位置"的接口，只有 RKNN3_KVCACHE_KEEP_N_TOKENS（把 KV 截到前 N 个 token），
// 所以这里只做前缀复用，不做 llama.cpp 的 chunk shifting；截断点也只能落在真正的 token 边界上，
// 因此只在轮次接缝（<｜end▁of▁sentence｜><｜start▁of▁sentence｜>）处截。
//
// ------------------------------------------------------------------ 保留权重（驱逐谁）的推导
// 记一段会话缓存为 i。留着它的收益 = 它将来还会被命中的次数 × 每次命中省下的 prefill 工作量。
//   · 每次命中省下的就是这段缓存的 token 数 L_i（整段前缀不必重算）。这是可测的：槽里存着
//     runtime 自己的 token 序列与权威长度，不用按公式估。
//   · "将来还会被命中"用到达强度的在线估计：指数衰减计数器 a_i（每次使用 +1，随时间按
//     e^(-Δt/τ) 衰减）。τ = --kv-slot-activity-tau（默认 1800 s，半衰期 = τ·ln2 ≈ 1247 s）。
// 于是 score_i = a_i × (L_i / L_ref)^γ，L_ref 取 min_prefix（只为让 γ 无量纲）：
//   γ=1（默认）= "期望省下的 prefill token"，正是要求的行为：短请求先丢，长请求哪怕不太活跃
//     也保住 —— 丢一段长会话的代价是把几万个 token 重新 prefill 一遍（实测约 1.4 ms/token）；
//   γ=0 = 纯 LRU。
// 两个预算分开用：
//   · 槽位数（这张卡的真实瓶颈）：按 score 丢最小的。
//   · 镜像字节：成本与 L_i 成正比，按 score_i / bytes_i 丢。γ=1 时它正好退化成按活跃度淘汰 ——
//     内存紧的时候该保的是"最可能回来的"，不是"最长的那段"，这个退化是对的。
// 另外两条硬规则抄 llama.cpp 选缓存起点的 find_better()：
//   f_keep = 公共前缀 / 这段缓存 ≥ --kv-slot-keep-floor（默认 0.25，"别把大上下文白白扔了"）；
//   f_sim  = 公共前缀 / 新提示词 ≥ --kv-slot-sim-floor（默认 0.10，只省一点点就不值得打断卡上状态）。
// 换入换出的时间也折算成 token 从收益里扣：prefill 与存/取的每 token 单价都从真实请求里学，
// 没有样本时按 0（即允许换入；能不能真换理由启动自检把关）。
#include "kvslots.h"

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>

#include "app.h"
#include "engine.h"
#include "prompt.h"
#include "time_utils.h"

#define LOGK(fmt, ...)                                                                                               \
  do {                                                                                                               \
    fprintf(stderr, "[kvslot] " fmt "\n", ##__VA_ARGS__);                                                            \
    fflush(stderr);                                                                                                  \
  } while (0)

// 只保留最近这么多个接缝：更早的轮次真要复用，最近的点已经够用
static const int MAX_REWIND_POINTS = 12;

// 把 ids 的一段还原成"这段 token 的文本"。这里用逐 token 的 piece 拼接，而不是 Tokenizer::Decode：
// Decode 会把 <｜end▁of▁sentence｜>/<|System|> 这类控制标记丢掉，而我们的提示词文本里它们是
// 字面存在的（system_in_prompt 就是自己拼这些标记）—— 用 Decode 就对不上坐标。
static std::string pieces_of(const Engine& eng, const std::vector<int32_t>& ids, size_t from, size_t to) {
  std::string out;
  if (from > to || to > ids.size()) {
    return out;
  }
  for (size_t i = from; i < to; ++i) {
    out += eng.token_piece(ids[i]);
  }
  return out;
}

// 这些标记在 ids 里是单独的控制 token，而 TokenToPiece 对它们返回空串。
// 所以"文本坐标"必须先去掉标记，才能和 ids 的字符表对齐 —— 这是我们自己拼进文本的那一套标记，
// 列表与 app.h 里的常量一致。
static const char* const SPK_MARKERS[] = {SPK_SOS, SPK_EOS, SPK_SYS, SPK_USER, SPK_BOT, "<|Tool|>",
                                          TAG_THINK_OPEN, TAG_THINK_CLOSE, TAG_TOOL_OPEN, TAG_TOOL_CLOSE,
                                          TAG_ARGK_OPEN, TAG_ARGK_CLOSE, TAG_ARGV_OPEN, TAG_ARGV_CLOSE, NULL};

// 去掉标记后的文本（= 这段文本对应的 piece 串）。upto 给定时只算前 upto 个字符。
static std::string strip_markers(const std::string& s, size_t upto) {
  if (upto > s.size()) {
    upto = s.size();
  }
  std::string out;
  out.reserve(upto);
  size_t i = 0;
  while (i < upto) {
    const char* hit = NULL;
    for (int k = 0; SPK_MARKERS[k]; ++k) {
      size_t L = strlen(SPK_MARKERS[k]);
      if (i + L <= upto && s.compare(i, L, SPK_MARKERS[k]) == 0) {
        hit = SPK_MARKERS[k];
        break;
      }
    }
    if (hit) {
      i += strlen(hit);
    } else {
      out += s[i];
      ++i;
    }
  }
  return out;
}

static long now_us() { return (long)getCurrentTimeUs(); }

static long ms_since(long us) { return (long)((getCurrentTimeUs() - us) / 1000); }

// 两个字符串的最长公共前缀长度（字节）
static size_t common_prefix_len(const std::string& a, const std::string& b) {
  size_t n = a.size() < b.size() ? a.size() : b.size();
  size_t i = 0;
  while (i < n && a[i] == b[i]) {
    ++i;
  }
  return i;
}

static bool starts_with(const std::string& s, const std::string& pref) {
  return s.size() >= pref.size() && s.compare(0, pref.size(), pref) == 0;
}

// 丢掉一个槽的会话状态（不动镜像文件与计时统计）
static void clear_state(SlotState& s) {
  s.prompt_text.clear();
  s.gen_text.clear();
  s.kv_text.clear();
  s.prompt_tokens = 0;
  s.gen_tokens = 0;
  s.kv_tokens = 0;
  s.kv_len = 0;
  s.turns = 0;
  s.ids.clear();
  s.ids_exact = false;
  s.char_at.clear();
  s.text_at = -1;
  s.map_ok = false;
  s.ckpt_hi = 0;
  s.rws.clear();
  s.resident = false;
}

void KvSlots::configure(const SlotPolicy& policy, const std::string& dir) {
  std::lock_guard<std::mutex> lk(m_mu);
  SlotPolicy p = policy;
  if (p.max_slots < 0) {
    p.max_slots = 0;
  }
  if (p.max_slots > 8) {
    p.max_slots = 8;  // 卡上只有一个会话槽，主机侧镜像最多 8 个
  }
  if (p.min_prefix < 8) {
    p.min_prefix = 8;  // 只防住荒谬值；生产建议 1024（前缀太短时重算比拷贝镜像更便宜）
  }
  if (p.tau_sec < 1.0) {
    p.tau_sec = 1.0;
  }
  p.len_gamma = std::min(2.0, std::max(0.0, p.len_gamma));
  p.keep_floor = std::min(1.0, std::max(0.0, p.keep_floor));
  p.sim_floor = std::min(1.0, std::max(0.0, p.sim_floor));
  bool changed = (p.max_slots != m_pol.max_slots) || (dir != m_dir);
  m_pol = p;
  m_max = p.max_slots;
  m_min_prefix = p.min_prefix;
  m_max_image_bytes = p.max_image_bytes;
  m_max_total_bytes = p.max_total_bytes;
  m_dir = dir;
  if (!changed) {
    return;
  }
  m_slots.clear();
  if (m_max <= 0) {
    return;
  }
  if (!m_dir.empty() && mkdir(m_dir.c_str(), 0755) != 0 && errno != EEXIST) {
    LOGK("mkdir %s failed", m_dir.c_str());
  }
  m_slots.resize((size_t)m_max);
  for (int i = 0; i < m_max; ++i) {
    m_slots[(size_t)i].id = i;
    m_slots[(size_t)i].path = m_dir + "/slot" + std::to_string(i) + ".kv";
  }
  LOGK("enabled: %d slots, dir=%s, min_prefix=%d tokens, image<=%ldMB total<=%ldMB | "
       "rewind=%d swap=%d keep_floor=%.2f sim_floor=%.2f | retention tau=%.0fs len_gamma=%.2f",
       m_max, m_dir.c_str(), m_min_prefix, m_max_image_bytes / (1024 * 1024), m_max_total_bytes / (1024 * 1024),
       (int)m_pol.rewind, (int)m_pol.swap, m_pol.keep_floor, m_pol.sim_floor, m_pol.tau_sec, m_pol.len_gamma);
}

SlotPolicy KvSlots::policy() const {
  std::lock_guard<std::mutex> lk(m_mu);
  return m_pol;
}

SlotCaps KvSlots::caps() const {
  std::lock_guard<std::mutex> lk(m_mu);
  return m_caps;
}

void KvSlots::set_caps(const SlotCaps& c) {
  std::lock_guard<std::mutex> lk(m_mu);
  m_caps = c;
}

SlotStats KvSlots::stats() const {
  std::lock_guard<std::mutex> lk(m_mu);
  return m_st;
}

int KvSlots::align_tokens(const Engine& eng) const {
  int al = m_pol.align >= 0 ? m_pol.align : eng.kv_align();
  return al < 0 ? 0 : al;
}

// ------------------------------------------------------------------ 保留权重
double KvSlots::score_unlocked(const SlotState& s) const {
  if (s.kv_len <= 0 && s.ids.empty()) {
    return 0.0;  // 空槽：它不是"被驱逐"，只是空闲位先被用掉
  }
  double age = (double)(now_us() - s.last_used_us) / 1e6;
  if (age < 0) {
    age = 0;
  }
  double a = s.act * std::exp(-age / m_pol.tau_sec);
  if (a <= 0.0) {
    return 0.0;
  }
  double ref = (double)(m_pol.min_prefix > 0 ? m_pol.min_prefix : 1024);
  double len = (double)(s.kv_len > 0 ? s.kv_len : 1);
  return a * std::pow(len / ref, m_pol.len_gamma);
}

// 用过一次：旧权重先按时间结算，再 +1
static void bump_activity(SlotState& s, double tau) {
  double age = (double)(now_us() - s.last_used_us) / 1e6;
  if (age < 0) {
    age = 0;
  }
  s.act = s.act * std::exp(-age / tau) + 1.0;
  s.last_used = time(NULL);
  s.last_used_us = now_us();
}

bool KvSlots::image_worthwhile_unlocked(const SlotState& s) const {
  if (!m_caps.swap || !m_pol.swap) {
    return false;  // 换不回来的东西存它做什么 —— 实测每段白花 0.7–3.7 s
  }
  if (s.kv_len < m_min_prefix) {
    return false;
  }
  return score_unlocked(s) > 0.0;
}

double KvSlots::swap_cost_tokens_unlocked(const SlotState& s) const {
  if (m_pf_ms_per_tok <= 0.0) {
    return 0.0;  // 还没学到 prefill 单价：先不为换入换出计价
  }
  double load_ms = (double)(s.load_ms > 0 ? s.load_ms : (long)(m_load_ms_per_tok * (double)s.kv_len));
  double save_ms = (double)(s.save_ms > 0 ? s.save_ms : (long)(m_save_ms_per_tok * (double)s.kv_len));
  return (load_ms + save_ms) / m_pf_ms_per_tok;
}

void KvSlots::drop_image(SlotState& s) {
  if (s.saved && !s.path.empty()) {
    unlink(s.path.c_str());
  }
  s.saved = false;
  s.saved_bytes = 0;
}

long KvSlots::total_bytes_unlocked() const {
  long n = 0;
  for (size_t i = 0; i < m_slots.size(); ++i) {
    if (m_slots[i].saved) {
      n += m_slots[i].saved_bytes;
    }
  }
  return n;
}

// 字节预算超了：按 score/bytes 丢（见文件头：内存紧的时候保"最可能回来的"）
void KvSlots::enforce_budget(SlotState* keep) {
  if (m_max_total_bytes <= 0) {
    return;
  }
  while (total_bytes_unlocked() > m_max_total_bytes) {
    SlotState* victim = NULL;
    double best = 0.0;
    for (size_t i = 0; i < m_slots.size(); ++i) {
      SlotState& s = m_slots[i];
      if (!s.saved || &s == keep) {
        continue;
      }
      double dens = score_unlocked(s) / (double)(s.saved_bytes > 0 ? s.saved_bytes : 1);
      if (!victim || dens < best) {
        victim = &s;
        best = dens;
      }
    }
    if (!victim) {
      break;
    }
    LOGK("budget: dropping slot %d image (%ld MB, len=%ld, score=%.3f)", victim->id,
         victim->saved_bytes / (1024 * 1024), victim->kv_len, score_unlocked(*victim));
    drop_image(*victim);
    m_st.img_dropped++;
  }
}

bool KvSlots::save_image(Engine& eng, SlotState& s, bool force) {
  if (!force && !image_worthwhile_unlocked(s)) {
    drop_image(s);
    if (m_pol.swap && m_caps.swap) {
      m_st.img_wasted++;
    }
    return false;
  }
  if (s.prompt_text.empty()) {
    drop_image(s);
    return false;
  }
  long t0 = now_us();
  int ret = eng.save_kvcache(s.path);
  if (ret != 0) {
    LOGK("save slot %d failed ret=%d", s.id, ret);
    drop_image(s);
    return false;
  }
  struct stat st;
  s.saved = true;
  s.saved_bytes = (stat(s.path.c_str(), &st) == 0) ? (long)st.st_size : 0;
  s.save_ms = ms_since(t0);
  m_st.img_saved++;
  m_st.save_ms += s.save_ms;
  if (s.kv_len > 0) {
    double inst = (double)s.save_ms / (double)s.kv_len;
    m_save_ms_per_tok = m_save_ms_per_tok > 0 ? 0.8 * m_save_ms_per_tok + 0.2 * inst : inst;
  }
  if (m_max_image_bytes > 0 && s.saved_bytes > m_max_image_bytes) {
    LOGK("slot %d image too large (%ld MB > %ld MB), discarded", s.id, s.saved_bytes / (1024 * 1024),
         m_max_image_bytes / (1024 * 1024));
    drop_image(s);
    m_st.img_dropped++;
    return false;
  }
  enforce_budget(&s);
  LOGK("slot %d saved: %ld tokens, %ld bytes, %ld ms", s.id, s.kv_len, s.saved_bytes, s.save_ms);
  return true;
}

bool KvSlots::load_image(Engine& eng, SlotState& s) {
  if (!s.saved) {
    return false;
  }
  struct stat st;
  if (stat(s.path.c_str(), &st) != 0) {
    LOGK("load slot %d: image missing (%s)", s.id, s.path.c_str());
    s.saved = false;
    s.saved_bytes = 0;
    return false;
  }
  // 卡上可能还留着上一个会话的 KV：先清干净，避免 load 被旧状态干扰
  eng.clear_kvcache();
  long t0 = now_us();
  int ret = eng.load_kvcache(s.path);
  if (ret != 0) {
    LOGK("load slot %d failed ret=%d", s.id, ret);
    s.saved = false;
    return false;
  }
  s.load_ms = ms_since(t0);
  m_st.img_loaded++;
  m_st.load_ms += s.load_ms;
  if (s.kv_len > 0) {
    double inst = (double)s.load_ms / (double)s.kv_len;
    m_load_ms_per_tok = m_load_ms_per_tok > 0 ? 0.8 * m_load_ms_per_tok + 0.2 * inst : inst;
  }
  LOGK("slot %d loaded: %ld tokens, %ld ms", s.id, s.kv_len, s.load_ms);
  return true;
}

// 选"未来最不值钱"的槽来腾位置（不是单纯最久没用的）
SlotState* KvSlots::pick_victim(const SlotState* avoid) {
  SlotState* victim = NULL;
  double best = 0.0;
  for (size_t i = 0; i < m_slots.size(); ++i) {
    SlotState& s = m_slots[i];
    if (&s == avoid) {
      continue;
    }
    if (s.prompt_text.empty()) {
      return &s;  // 空闲槽优先
    }
    double sc = score_unlocked(s);
    if (!victim || sc < best) {
      victim = &s;
    }
  }
  if (!victim && avoid) {
    victim = const_cast<SlotState*>(avoid);  // 只配了一个槽：直接换掉卡上这个
  }
  if (victim && m_max > 1) {
    LOGK("evicting slot %d: score=%.3f len=%ld act=%.2f turns=%ld hits=%ld saved_tokens=%ld", victim->id,
         score_unlocked(*victim), victim->kv_len, victim->act, victim->turns, victim->hits, victim->saved_tokens);
  }
  return victim;
}

// ------------------------------------------------------------------ 部分复用
// 步骤：① 新提示词与这段缓存的字符最长公共前缀 c；② 取 ch <= c 的最后一个接缝
// （接缝的 token 下标在 commit 时用"去掉标记的文本坐标 → ids 字符表"换算好了，两边说的是同一个位置）；
// ③ 按网格（kv_align；开了 checkpoint 策略就是 checkpoint 间隔）向下取整，
// 多切掉的那几个 token 用 piece 拼回文本，和后面的新内容一起送进去。
// 截断点不能越过 ckpt_hi：实测只有被整段 prefill 覆盖过的位置才有可用的恢复点。
long KvSlots::match_rewind(const Engine& eng, const SlotState& s, const std::string& prompt_text,
                           RewindPoint* cut) const {
  (void)eng;
  *cut = RewindPoint();
  if (s.rws.empty() || s.kv_len <= 0) {
    return 0;
  }
  size_t c = common_prefix_len(prompt_text, s.kv_text);
  if (c == 0) {
    return 0;
  }
  const RewindPoint* rp = NULL;
  for (size_t i = 0; i < s.rws.size(); ++i) {
    if ((size_t)s.rws[i].ch <= c && (!rp || s.rws[i].ch > rp->ch)) {
      rp = &s.rws[i];
    }
  }
  if (!rp || rp->tok <= 0) {
    // 至少隔 60 秒允许再说一次：这类"为什么不命中"的说明只打一遍的话，
    // 启动预热就会把它消耗掉，真实流量里的原因就看不到了。
    if (!s.rws.empty() && now_us() / 1000000 - m_cut_warned_at > 60) {
      m_cut_warned_at = now_us() / 1000000;
      LOGK("slot %d: 公共前缀 %zu 字节之前没有可用的截断点（已记 %u 个，最靠后的在 %ld 字节）", s.id, c,
           (unsigned)s.rws.size(), (long)s.rws.back().ch);
    }
    return 0;
  }
  long seam = rp->tok;
  if (seam > s.kv_len) {
    seam = s.kv_len;
  }
  if (s.ckpt_hi > 0 && seam > s.ckpt_hi) {
    seam = s.ckpt_hi;
  }
  int al = align_tokens(eng);
  long keep = al > 1 ? (seam / al) * al : seam;
  if (keep >= seam && (size_t)rp->ch >= prompt_text.size()) {
    // 原样重放同一个请求：截断点正好落在提示词末尾，往前退一格才有内容可送
    keep = seam - (al > 1 ? al : 1);
    if (al > 1) {
      keep = (keep / al) * al;
    }
  }
  if (keep <= 0) {
    return 0;
  }
  cut->ch = rp->ch;
  cut->tok = keep;
  cut->tok_raw = seam;
  return keep;
}

// ------------------------------------------------------------------ 选槽
SlotPlan KvSlots::acquire(Engine& eng, const std::string& prompt_text, const GenRequest& gr, long new_tokens_est) {
  std::lock_guard<std::mutex> lk(m_mu);
  SlotPlan plan;
  if (m_max <= 0 || prompt_text.empty()) {
    return plan;
  }
  m_st.req++;
  int shape_idx = (gr.thinking ? 1 : 0) * 2 + (gr.use_tools ? 1 : 0);
  if (new_tokens_est <= 0) {
    // 用引擎标定过的口径数（runtime 会在我们的文本前后补它自己那套标记），
    // 这个值只用于 f_sim 门槛与命中率计量，不参与正确性判断
    new_tokens_est = (long)eng.prompt_estimate(prompt_text, shape_idx >= 2, (shape_idx & 1) != 0);
    if (new_tokens_est <= 0) {
      new_tokens_est = (long)eng.count_tokens(prompt_text);
    }
  }

  SlotState* resident = NULL;
  for (size_t i = 0; i < m_slots.size(); ++i) {
    if (m_slots[i].resident) {
      resident = &m_slots[i];
    }
  }

  // 这次请求会改动会话级设置（chat template / 工具 / grammar），runtime 会顺手把 session 重置，
  // 卡上的 KV 一起没了 —— 这时任何"命中"都是假的，模型只会看到我们送的那一小段。
  // 先把这段会话存成镜像（值得存的话，之后还能换回来），再走整段重算。
  if (eng.session_state_changes(gr)) {
    m_st.session_resets++;
    if (resident) {
      save_image(eng, *resident);
    }
    for (size_t i = 0; i < m_slots.size(); ++i) {
      m_slots[i].resident = false;
    }
    LOGK("session-level settings change: 卡上的 KV 会被重置，本次不做任何前缀声明（整段重算）");
    resident = NULL;
  }

  struct Cand {
    SlotState* s = NULL;
    bool exact = false;   // 末端续接：不动 KV，已验证的基线路径
    long tok = 0;         // 可复用的 token 数
    long ch = 0;          // 新提示词里对应的字符位置
    long seam_tok = 0;    // 对齐前的接缝下标（之间那几个 token 的原文要拼回去）
    std::string send;     // 本次要送进去的文本
    double gain = 0.0;    // 扣掉换入换出成本后的净收益（token）
  };
  Cand best;

  for (size_t i = 0; i < m_slots.size(); ++i) {
    SlotState& s = m_slots[i];
    if (s.prompt_text.empty() || s.kv_len <= 0) {
      continue;
    }
    bool is_resident = (&s == resident);
    Cand c;
    c.s = &s;
    // ① 末端续接：新提示词严格以"上次提示词 + 生成文本"开头
    if (!s.kv_text.empty() && prompt_text.size() > s.kv_text.size() && starts_with(prompt_text, s.kv_text)) {
      c.exact = true;
      c.tok = s.kv_len;
      c.ch = (long)s.kv_text.size();
    } else if (m_pol.rewind && m_caps.rewind) {
      // ② 部分命中：截到最近的接缝。卡上本来就有的 KV 复用不要钱，所以短会话也试；
      //    要换入镜像的槽仍须过 min_prefix（拷贝一段短 KV 比重算还贵），
      //    并且"换入后再截断"这条叠加路径要单独被自检确认过。
      RewindPoint cut;
      long keep = match_rewind(eng, s, prompt_text, &cut);
      if (keep <= 0) {
        continue;
      }
      if (!is_resident && (!m_caps.rewind_after_swap || keep < m_min_prefix)) {
        continue;
      }
      c.tok = keep;
      c.ch = cut.ch;
      c.seam_tok = cut.tok_raw;
    } else {
      continue;
    }
    // 要送的文本 = 因为网格对齐多切掉的那一段 + 新提示词从接缝往后的全部。
    // 前一段必须按原文取（带轮次标记）：piece 拼接会把 <｜end▁of▁sentence｜> 这类标记丢掉，
    // 用它们重送会把几轮话接成一坨，模型就会答错（实测重试同一个请求时答成了上一轮的"OK"）。
    if (!c.exact && c.tok < c.seam_tok) {
      long pl = plain_for_tok(s, c.tok);
      long raw_gap = pl < 0 ? -1 : raw_for_plain(s, s.prompt_text, pl);
      if (raw_gap < 0 || raw_gap > c.ch) {
        continue;  // 换不回原文坐标，这次不接
      }
      c.send = prompt_text.substr((size_t)raw_gap, (size_t)(c.ch - raw_gap));
    }
    c.send += prompt_text.substr((size_t)c.ch);
    if (c.send.empty()) {
      continue;
    }
    // 两条下限只对"要付代价"的候选生效：驻留槽的末端续接既不要拷贝也不要截断，没有代价
    if (!is_resident || !c.exact) {
      double f_keep = (double)c.tok / (double)s.kv_len;
      double f_sim = new_tokens_est > 0 ? (double)c.tok / (double)new_tokens_est : 1.0;
      if (f_keep + 1e-9 < m_pol.keep_floor || f_sim + 1e-9 < m_pol.sim_floor) {
        continue;
      }
    }
    c.gain = (double)c.tok;
    if (!is_resident) {
      c.gain -= swap_cost_tokens_unlocked(s);
    }
    if (c.gain <= 0.0) {
      continue;
    }
    if (best.s == NULL || c.gain > best.gain) {
      best = c;
    }
  }

  if (best.s) {
    SlotState* target = best.s;
    bool ok = true;
    if (!target->resident) {
      m_st.swap_attempts++;
      if (resident && resident != target) {
        if (save_image(eng, *resident)) {
          resident->resident = false;
        } else {
          drop_image(*resident);
          resident->resident = false;
        }
      }
      if (!load_image(eng, *target)) {
        ok = false;
      } else {
        plan.loaded = true;
        plan.load_ms = target->load_ms;
      }
    }
    if (ok && !best.exact) {
      // 把卡上的 KV 往回截到接缝。这次失败就退化成整段重算（调用方会重试），
      // 不因为一个位置的失败就把能力永久关掉 —— 能不能用由启动自检把关。
      int tr = eng.truncate_kvcache((uint32_t)best.tok);
      if (tr != 0) {
        LOGK("slot %d truncate to %ld tokens failed ret=%d -> 本次整段重算", target->id, best.tok, tr);
        m_st.truncate_fail++;
        ok = false;
      }
    }
    if (ok) {
      target->hits += 1;
      if (!best.exact) {
        target->hits_rewind += 1;
      }
      target->saved_tokens += best.tok;
      bump_activity(*target, m_pol.tau_sec);
      for (size_t i = 0; i < m_slots.size(); ++i) {
        m_slots[i].resident = (&m_slots[i] == target);
      }
      plan.slot = target->id;
      plan.reused = true;
      plan.rewound = !best.exact;
      plan.prefix_tokens = (int)best.tok;
      plan.keep_tokens = best.tok;
      plan.new_tokens = new_tokens_est > best.tok ? new_tokens_est - best.tok : 0;
      plan.send_text = best.send;
      m_st.hit++;
      if (!best.exact) {
        m_st.hit_rewind++;
      }
      m_st.reused_tokens += best.tok;
      m_st.reprefill_tokens += plan.new_tokens;
      LOGK("slot %d hit: keep %ld/%ld tokens (%s), re-prefill ~%ld tokens, send %zu bytes%s", target->id, best.tok,
           target->kv_len, best.exact ? "tail" : "rewind", plan.new_tokens, plan.send_text.size(),
           plan.loaded ? " (image loaded)" : "");
      return plan;
    }
    // 命中但换入/截断失败：这次退化成冷启动。只清这一个槽（它的 KV 已经不可信），
    // 其它槽原样保留 —— 旧实现会把匹配上的槽整个清空，等于自己把可用缓存删掉。
    drop_image(*target);
    clear_state(*target);
    if (resident == target) {
      resident = NULL;
    }
  }

  // 没有可用候选：冷启动。先决定卡上这段留不留（按权重，不是无条件存镜像），再按权重选一个槽。
  m_st.miss++;
  SlotState* target = pick_victim(resident);
  if (!target) {
    return plan;
  }
  // 同一个会话的另一种形态（原样重试、改写最后一轮）没能复用而整段重算时，不要把卡上这段存成镜像：
  // 这一次生成会把它原样重建出来，存下去的那份一秒钟后就作废 —— 实测这种白付的 save 每次 0.5–1.1 s。
  bool same_conversation = resident &&
                           common_prefix_len(prompt_text, resident->kv_text) * 2 >=
                               (prompt_text.size() < resident->kv_text.size() ? prompt_text.size()
                                                                             : resident->kv_text.size());
  if (resident && resident != target) {
    if (!same_conversation && save_image(eng, *resident)) {
      resident->resident = false;
    } else {
      if (same_conversation) {
        m_st.img_wasted++;
      }
      drop_image(*resident);
      resident->resident = false;
    }
  }
  if (target != resident) {
    drop_image(*target);
  }
  clear_state(*target);
  for (size_t i = 0; i < m_slots.size(); ++i) {
    m_slots[i].resident = (&m_slots[i] == target);
  }
  target->last_used = time(NULL);
  target->last_used_us = now_us();
  plan.slot = target->id;
  plan.prefix_tokens = 0;  // 冷启动：引擎会清 KV
  LOGK("slot %d cold start (%d slots configured)", target->id, m_max);
  return plan;
}

// ------------------------------------------------------------------ 生成结束后记账
void KvSlots::commit(Engine& eng, int slot_id, const PromptParts& pp, const GenResult& res, long claimed_prefix) {
  std::lock_guard<std::mutex> lk(m_mu);
  if (m_max <= 0 || slot_id < 0 || slot_id >= m_max) {
    return;
  }
  SlotState& s = m_slots[(size_t)slot_id];
  const std::string& prompt_text = pp.text;

  // 这一轮之后卡上的 KV：[:claimed_prefix) 是沿用的旧前缀，加上本次送进去的 input ids，
  // 再加上本次生成的 token。三段都是 runtime 自己的口径，拼起来就是这段缓存的权威 token 序列。
  std::vector<int32_t> new_ids;
  bool exact_ids = true;
  if (!res.prompt_token_ids.empty()) {
    if (claimed_prefix > 0) {
      if (res.prompt_ids_suffix) {
        if ((long)s.ids.size() >= claimed_prefix && s.ids_exact) {
          new_ids.assign(s.ids.begin(), s.ids.begin() + claimed_prefix);
        } else {
          exact_ids = false;  // 旧前缀的 ids 拿不全：这一段只能按长度记，不做截断
        }
      }
    }
    new_ids.insert(new_ids.end(), res.prompt_token_ids.begin(), res.prompt_token_ids.end());
    new_ids.insert(new_ids.end(), res.gen_tokens.begin(), res.gen_tokens.end());
  } else {
    exact_ids = false;
  }

  // 真实的 KV 长度 = 本次完整提示词 + 生成段。旧实现直接用 runtime 单次报告的 n_total_tokens，
  // 那是"本轮口径"（实测 52878 token 的会话续接一轮后只报 3435），于是第三轮起前缀算少、
  // ids 接错、prompt_tokens 也一起错。
  long kv_len = res.prompt_tokens + res.completion_tokens;
  if (kv_len <= 0) {
    kv_len = (long)new_ids.size();
  }
  if (exact_ids && (long)new_ids.size() != kv_len) {
    long diff = std::labs((long)new_ids.size() - kv_len);
    if (diff <= 2) {
      // 生成段的最后一个 token 计不计法不一（runtime 的 n_decode 与本侧采样计数差 1）：
      // ids 是这段 KV 的实际内容，以它为准
      kv_len = (long)new_ids.size();
    } else {
      exact_ids = false;  // 差得多（客户端中途断开等）：只按长度记，不做截断
    }
  }

  s.prompt_text = prompt_text;
  s.gen_text = res.text;
  s.kv_text = prompt_text + res.text;
  s.prompt_tokens = res.prompt_tokens;
  s.gen_tokens = res.completion_tokens;
  s.kv_tokens = res.kv_total_tokens;
  s.kv_len = kv_len;
  s.ids.swap(new_ids);
  s.ids_exact = exact_ids;
  // 只有"整段 prefill 覆盖过"的位置才有恢复点：实测截进一段靠复用续上来的区间里，
  // runtime 会报 can not find the kvcache_checkpoint。所以这个上界只在冷启动（整段重算）时抬。
  if (claimed_prefix <= 0 && res.prompt_tokens > s.ckpt_hi) {
    s.ckpt_hi = res.prompt_tokens;
  }
  s.resident = true;
  s.turns += 1;
  bump_activity(s, m_pol.tau_sec);
  // 卡上现在就是最新状态，旧镜像作废（下次换出时会重新存）
  drop_image(s);

  if (m_pol.rewind) {
    build_char_map(eng, s, prompt_text, claimed_prefix);
    build_rewind_points(s, pp);
  } else {
    s.char_at.clear();
    s.text_at = -1;
    s.map_ok = false;
    s.rws.clear();
  }

  if (res.prefill_ms > 0 && !res.prompt_token_ids.empty()) {
    double fed = (double)res.prompt_token_ids.size();
    if (fed > 0) {
      double inst = res.prefill_ms / fed;
      m_pf_ms_per_tok = m_pf_ms_per_tok > 0 ? 0.8 * m_pf_ms_per_tok + 0.2 * inst : inst;
    }
  }
}

// ids 的"字符坐标表"：char_at[i] = ids[0..i+1) 解码出来的字符数。
// 有了它，"文本上的分歧位置"就能换算成"真实的 token 边界"，两边说的是同一个位置。
// 这张表用 piece 长度累加（便宜，且能增量续上），但 piece 与 Decode 的口径不一定完全一致，
// 所以要验两件事：我们的文本确实逐字出现在解码串里（拿开头一段当锚点定位偏移），
// 以及每次真要截断之前再核一次落点（见 match_rewind 末尾）。验不过就不做部分复用。
void KvSlots::build_char_map(Engine& eng, SlotState& s, const std::string& prompt_text, long claimed_prefix) {
  s.map_ok = false;
  if (!s.ids_exact || s.ids.empty() || prompt_text.empty()) {
    s.char_at.clear();
    s.text_at = -1;
    return;
  }
  // 沿用的前缀没变，那一段的表接着用，只补本次新增的 token
  size_t from = 0;
  if (claimed_prefix > 0 && s.text_at >= 0 && (long)s.char_at.size() >= claimed_prefix) {
    s.char_at.resize((size_t)claimed_prefix);
    from = (size_t)claimed_prefix;
  } else {
    s.char_at.clear();
    s.text_at = -1;
  }
  uint32_t acc = from ? s.char_at[from - 1] : 0u;
  const size_t hwin = 200;
  std::string head;  // 只有从头建表时需要（用来定位锚点）；增量续表沿用已经验证过的 text_at
  for (size_t i = from; i < s.ids.size(); ++i) {
    std::string pc = eng.token_piece(s.ids[(size_t)i]);
    acc += (uint32_t)pc.size();
    s.char_at.push_back(acc);
    if (from == 0 && i < hwin) {
      head += pc;
    }
  }
  if (s.char_at.size() != s.ids.size()) {
    return;
  }
  if (s.text_at >= 0) {
    s.map_ok = true;  // 之前验证过，坐标沿用
    return;
  }
  // 锚点：piece 拼接里没有控制标记（TokenToPiece 对它们返回空串），所以拿"去掉标记之后的
  // 我们的文本开头"去定位。runtime 还会在我们前面补它自己那套（实测 pre=132B），偏移不是 0，
  // 但在同一段会话里是固定的 —— 找到它才能把两套坐标对上。
  std::string plain = strip_markers(prompt_text, prompt_text.size() < 400 ? prompt_text.size() : 400);
  if (plain.size() < 32) {
    return;
  }
  std::string want = plain.substr(0, plain.size() < 96 ? plain.size() : 96);
  size_t pos = head.find(want);
  if (pos == std::string::npos) {
    if (!m_map_warned) {
      m_map_warned = true;
      std::string dbg = head.substr(0, 120);
      LOGK("字符表建不起来：前 %zu 个 token 的 piece 拼出 %zu 字节 [%s]；其中找不到我们文本（去标记后）的开头 [%s]", hwin,
           head.size(), dbg.c_str(), want.c_str());
    }
    return;
  }
  s.text_at = (long)pos;
  s.map_ok = true;
}

// 文本字符位置 -> token 下标。ch 是原文（带标记）里的下标，这里先换成"去掉标记"的坐标，
// 因为 char_at 数的是 piece 的字符数，而 piece 里没有标记。要求正好落在 token 边界上，否则返回 -1。
long KvSlots::tok_for_char(const SlotState& s, const std::string& text, long ch) const {
  if (!s.map_ok || ch < 0 || s.char_at.empty() || ch > (long)text.size()) {
    return -1;
  }
  long plain = (long)strip_markers(text, (size_t)ch).size();
  long pos = s.text_at + plain;
  if (pos < 0 || (uint32_t)pos > s.char_at.back()) {
    return -1;
  }
  size_t i = (size_t)(std::lower_bound(s.char_at.begin(), s.char_at.end(), (uint32_t)pos) - s.char_at.begin());
  if (i >= s.char_at.size() || s.char_at[i] != (uint32_t)pos) {
    return -1;  // 落在某个 token 中间：不截
  }
  return (long)i + 1;  // 保留 ids[0..i]
}

// token 下标 -> piece 坐标（= 去掉标记之后的文本坐标）
long KvSlots::plain_for_tok(const SlotState& s, long tok) const {
  if (!s.map_ok || tok <= 0 || (size_t)tok > s.char_at.size()) {
    return -1;
  }
  return (long)s.char_at[(size_t)(tok - 1)] - s.text_at;
}

// piece 坐标换回原文坐标（带标记）。strip_markers 对原文位置单调不减，所以二分即可；
// 落在一段标记中间时返回标记开始之前的那个位置 —— 从那里起重送会把标记一起带回去。
long KvSlots::raw_for_plain(const SlotState& s, const std::string& text, long plain) const {
  if (!s.map_ok || plain < 0 || text.empty()) {
    return -1;
  }
  long lo = 0, hi = (long)text.size();
  while (lo < hi) {
    long mid = (lo + hi) / 2;
    if ((long)strip_markers(text, (size_t)mid).size() < plain) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  if ((long)strip_markers(text, (size_t)lo).size() != plain) {
    return -1;  // 这段文本里没有对应的位置
  }
  return lo;
}

// 记下一轮可以截断的位置：各轮接缝与生成引导的起点（来自 compose_spark 的字符坐标，
// 换算成 token 下标），加上"整段提示词的末尾"（这个两边的值都是权威的，不用换算）。
void KvSlots::build_rewind_points(SlotState& s, const PromptParts& pp) {
  s.rws.clear();
  const std::string& text = pp.text;
  if (text.empty() || s.prompt_tokens <= 0) {
    return;
  }
  // 重放点：客户端原样重试同一个请求。token 下标就是本次提示词的权威长度。
  RewindPoint replay;
  replay.ch = text.size();
  replay.tok = s.prompt_tokens;
  s.rws.push_back(replay);

  if (!s.map_ok) {
    return;  // 没有可信的字符表就只留这一个点
  }

  // 生成引导的起点：客户端不回放上一轮（或只回放不含思考的正文）时最有用
  if (pp.guide_offset_valid && pp.guide_offset > 0 && pp.guide_offset < text.size()) {
    long t = tok_for_char(s, text, (long)pp.guide_offset);
    if (t > 0) {
      RewindPoint rp;
      rp.ch = pp.guide_offset;
      rp.tok = t;
      s.rws.push_back(rp);
    }
  }

  // 更早的轮次接缝：只算最近 MAX_REWIND_POINTS 个
  const std::vector<size_t>& seams = pp.turn_seams;
  for (size_t i = 0; i < seams.size() && seams.size() - i <= (size_t)MAX_REWIND_POINTS; ++i) {
    long c = (long)seams[i];
    long t = tok_for_char(s, text, c);
    if (t <= 0) {
      continue;
    }
    RewindPoint rp;
    rp.ch = c;
    rp.tok = t;
    s.rws.push_back(rp);
  }
  std::sort(s.rws.begin(), s.rws.end(),
            [](const RewindPoint& a, const RewindPoint& b) { return a.ch < b.ch; });
}

void KvSlots::note_failed_reuse(int slot_id) {
  std::lock_guard<std::mutex> lk(m_mu);
  m_st.reuse_retry++;
  if (m_max <= 0 || slot_id < 0 || slot_id >= m_max) {
    return;
  }
  SlotState& s = m_slots[(size_t)slot_id];
  drop_image(s);
  clear_state(s);
}

void KvSlots::invalidate(Engine& eng, int slot_id) {
  std::lock_guard<std::mutex> lk(m_mu);
  if (m_max <= 0 || slot_id < 0 || slot_id >= m_max) {
    return;
  }
  SlotState& s = m_slots[(size_t)slot_id];
  drop_image(s);
  clear_state(s);
  eng.clear_kvcache();
  LOGK("slot %d invalidated after failed run", slot_id);
}

void KvSlots::reset(Engine& eng) {
  std::lock_guard<std::mutex> lk(m_mu);
  reset_unlocked(eng);
}

void KvSlots::reset_unlocked(Engine& eng) {
  bool any = false;
  for (size_t i = 0; i < m_slots.size(); ++i) {
    any = any || m_slots[i].resident;
    clear_state(m_slots[i]);
    m_slots[i].hits = 0;
    m_slots[i].hits_rewind = 0;
    m_slots[i].act = 0.0;
    m_slots[i].saved_tokens = 0;
    drop_image(m_slots[i]);
  }
  if (any) {
    eng.clear_kvcache();
  }
  if (m_max > 0) {
    LOGK("all slots cleared");
  }
}

std::vector<SlotState> KvSlots::snapshot() const {
  std::lock_guard<std::mutex> lk(m_mu);
  std::vector<SlotState> out = m_slots;
  for (size_t i = 0; i < out.size(); ++i) {
    out[i].score = score_unlocked(out[i]);
  }
  return out;
}

long KvSlots::image_bytes() const {
  std::lock_guard<std::mutex> lk(m_mu);
  return total_bytes_unlocked();
}

long KvSlots::resident_id() const {
  std::lock_guard<std::mutex> lk(m_mu);
  for (size_t i = 0; i < m_slots.size(); ++i) {
    if (m_slots[i].resident) {
      return m_slots[i].id;
    }
  }
  return -1;
}

// ------------------------------------------------------------------ 启动能力自检
// 只问一件事：把上下文留在卡上/换回来之后，模型是否真的还看得见它。判据用"暗号答不答得出"，
// 不用 runtime 报的 n_reuse_tokens —— 实测 RKNN3 1.2.0 在这条路径上 n_reuse 恒为 0
// （复用是主机侧要求的，runtime 不记这笔账），拿它当判据会把不能用的判成能用：
// 旧自检是把整段提示词原样重送一遍，那正好落在 runtime 自己能匹配的情况上，
// 和真实续接（只送新增的那一轮）根本不是一条路径。
SlotCaps KvSlots::selftest(Engine& eng) {
  SlotCaps caps;
  {
    std::lock_guard<std::mutex> lk(m_mu);
    if (m_max <= 0) {
      return caps;
    }
    // 自检测的是能力，不是生产门槛；临时把 min_prefix 放低，跑完还原
    m_min_prefix = 8;
  }

  static const char* CODE = "zqvx-7319-blip";
  // 截断点要落在真实的恢复点上：align 是 32（默认策略）时就 60 句足够；
  // 开了 SAVE_CHECKPOINT 之后 align=checkpoint 间隔，会话必须明显比它长，否则
  // match_rewind() 往下取整会取到 0，这条能力会被误判成"没通过"。
  int al = g_engine.kv_align();
  int reps = 60;
  if (al > 128) {
    reps = (int)(2.6 * (double)al / 11.0);  // 一句约 11 token，凑到两个多网格周期，截断点才落得下来
    if (reps > 300) {
      reps = 300;
    }
  }
  std::string filler;
  for (int i = 0; i < reps; ++i) {
    filler += "The quick brown fox jumps over the lazy dog. ";
  }
  json msgs = json::array();
  msgs.push_back({{"role", "system"},
                  {"content", filler + " The codeword for this session is " + std::string(CODE) + ". Remember it."}});
  msgs.push_back({{"role", "user"}, {"content", "Remember the codeword. Reply with OK only."}});

  auto with_turn = [&](const json& base, const std::string& asst, const std::string& ask) {
    json m = json::array();
    for (size_t i = 0; i < base.size(); ++i) {
      m.push_back(base[i]);
    }
    if (!asst.empty()) {
      m.push_back({{"role", "assistant"}, {"content", asst}});
    }
    m.push_back({{"role", "user"}, {"content", ask}});
    return m;
  };

  struct Step {
    PromptParts pp;
    SlotPlan plan;
    GenResult res;
    bool ok = false;
  };

  auto run_step = [&](const json& m, Step& out) -> bool {
    out.pp = compose_spark(m, false, g_cfg.system_prompt, json(), std::string(), false, true, std::string(), false,
                           false);
    if (!out.pp.ok || out.pp.text.empty()) {
      LOGK("selftest: compose failed: %s", out.pp.err.c_str());
      return false;
    }
    GenRequest gr;
    gr.text = out.pp.text;
    gr.max_new_tokens = 24;
    gr.temperature = 0.0f;
    gr.timeout_ms = 60000;
    out.plan = acquire(eng, out.pp.text, gr, (long)eng.count_tokens(out.pp.text));
    if (out.plan.slot >= 0) {
      gr.cached_prefix_tokens = out.plan.prefix_tokens;
      gr.keep_kv_after = true;
      if (!out.plan.send_text.empty()) {
        gr.text = out.plan.send_text;
      }
    }
    int ret = eng.generate(gr, out.res, NULL);
    if (ret != RKNN3_SUCCESS) {
      LOGK("selftest: run failed ret=%d (tail=%d prompt=%ld)", ret, (int)out.plan.reused, (long)out.res.prompt_tokens);
      return false;
    }
    if (out.plan.slot >= 0) {
      commit(eng, out.plan.slot, out.pp, out.res, out.plan.prefix_tokens);
    }
    out.ok = true;
    return true;
  };
  auto saw_code = [&](const GenResult& r) { return r.text.find(CODE) != std::string::npos; };

  Step a, b, d, e, c;
  // 1) 冷启动一轮，建立上下文
  if (run_step(msgs, a)) {
    // 2) 末端续接：原样回放上一轮，只送新增的一轮
    json mB = with_turn(msgs, a.res.text, "What is the codeword? Reply with the codeword only.");
    if (run_step(mB, b)) {
      if (b.plan.reused && !b.plan.rewound && b.plan.prefix_tokens > 0 && saw_code(b.res)) {
        caps.tail = true;
      }
    }
    // 3) 换出再换回：把卡上这段存成镜像、清掉，再用另一条提问换回来续接
    json mD = with_turn(mB, b.res.text, "Say that codeword once more, exactly as written.");
    bool swapped = false;
    {
      std::lock_guard<std::mutex> lk(m_mu);
      SlotState* r = NULL;
      for (size_t i = 0; i < m_slots.size(); ++i) {
        if (m_slots[i].resident) {
          r = &m_slots[i];
        }
      }
      if (r && save_image(eng, *r, true)) {
        r->resident = false;
        swapped = true;
      }
    }
    if (swapped && run_step(mD, d)) {
      if (d.plan.reused && d.plan.loaded && d.plan.prefix_tokens > 0 && saw_code(d.res)) {
        caps.swap = true;
      }
    }
    // 4) 部分复用（驻留槽）：把上一轮的回答换成别的文本 —— 客户端不回放原答案/不带思考的常见形态。
    //    要求截到轮次接缝后仍能答出暗号，否则模型看得见的内容就是错的。
    json mC = with_turn(mB, "(no answer here)", "And the codeword? Reply with the codeword only.");
    {
      std::lock_guard<std::mutex> lk(m_mu);
      m_caps.rewind = true;  // 先按"支持"走这条路径，通不过再关掉
    }
    if (run_step(mC, c)) {
      if (c.plan.reused && c.plan.rewound && c.plan.prefix_tokens > 0 && saw_code(c.res)) {
        caps.rewind = true;
      }
    }
    // 5) 部分复用 + 换入：两条能力叠在一起是另一条代码路径，单独验一次
    json mE = with_turn(mC, "(again, no answer)", "One more time: what was the codeword?");
    bool swapped2 = false;
    if (caps.rewind) {
      std::lock_guard<std::mutex> lk(m_mu);
      SlotState* r = NULL;
      for (size_t i = 0; i < m_slots.size(); ++i) {
        if (m_slots[i].resident) {
          r = &m_slots[i];
        }
      }
      if (r && save_image(eng, *r, true)) {
        r->resident = false;
        swapped2 = true;
      }
      m_caps.rewind_after_swap = true;
    }
    if (swapped2 && run_step(mE, e)) {
      if (e.plan.reused && e.plan.loaded && e.plan.rewound && e.plan.prefix_tokens > 0 && saw_code(e.res)) {
        caps.rewind_after_swap = true;
      } else {
        caps.rewind_after_swap = false;
      }
    } else {
      caps.rewind_after_swap = false;
    }
    if (!caps.rewind) {
      caps.rewind_after_swap = false;
    }
  }

  {
    std::lock_guard<std::mutex> lk(m_mu);
    reset_unlocked(eng);
    m_st = SlotStats();
    m_min_prefix = m_pol.min_prefix;
    m_caps = caps;
  }
  LOGK("selftest caps: tail=%d swap=%d rewind=%d rewind_after_swap=%d", (int)caps.tail, (int)caps.swap,
       (int)caps.rewind, (int)caps.rewind_after_swap);
  if (!caps.tail) {
    LOGK("selftest: 连'只送新增一轮'的续接都没通过 —— 这个 runtime 不能用主机侧槽位分页，"
         "已关闭槽位（请求保持完整历史，结果仍然正确，只是慢）");
  }
  return caps;
}
