/**
 * 最小 DOM 桩：执行 static/admin.html 的真实脚本，验证待审队列列表、详情、
 * 通过/驳回与评估趋势渲染。断言失败抛错、退出码非 0。
 */

import fs from "node:fs";
import vm from "node:vm";

const html = fs.readFileSync(
  new URL("../../static/admin.html", import.meta.url),
  "utf8",
);
const scriptMatch = html.match(/<script>([\s\S]*?)<\/script>/);
if (!scriptMatch) throw new Error("admin.html 里找不到 <script>");
const pageScript = scriptMatch[1];

class ClassList {
  constructor(el) { this.el = el; }
  get _classes() { return this.el._classes; }
  add(name) { if (!this._classes.includes(name)) this._classes.push(name); }
  remove(name) { this.el._classes = this._classes.filter((x) => x !== name); }
  contains(name) { return this._classes.includes(name); }
}

class El {
  constructor(tagName) {
    this.tagName = tagName;
    this._classes = [];
    this.classList = new ClassList(this);
    this.children = [];
    this.parentNode = null;
    this._text = "";
    this._innerHTML = "";
    this.style = {};
    this.disabled = false;
    this.value = "";
    this.id = "";
    this._listeners = {};
  }
  get className() { return this._classes.join(" "); }
  set className(value) { this._classes = String(value).split(/\s+/).filter(Boolean); }
  get textContent() {
    const parts = [];
    if (this._text) parts.push(this._text);
    for (const child of this.children) {
      const text = child.textContent;
      if (text) parts.push(text);
    }
    return parts.join(" ");
  }
  set textContent(value) { this.children = []; this._text = String(value); }
  get innerHTML() { return this._innerHTML; }
  set innerHTML(value) { this.children = []; this._innerHTML = String(value); }
  appendChild(child) { child.parentNode = this; this.children.push(child); return child; }
  replaceChildren(...nodes) {
    this.children = [];
    this._text = "";
    for (const n of nodes) this.appendChild(n);
  }
  addEventListener(type, handler) { (this._listeners[type] ||= []).push(handler); }
  click() {
    const handlers = this._listeners.click || [];
    return handlers.reduce(
      (p, h) => p.then(() => h.call(this, {})),
      Promise.resolve(),
    );
  }
  querySelectorAll(selector) {
    const out = [];
    const walk = (node) => {
      for (const child of node.children) {
        if (matches(child, selector)) out.push(child);
        walk(child);
      }
    };
    walk(this);
    return out;
  }
}

function matches(node, selector) {
  if (selector.startsWith(".")) return node.classList.contains(selector.slice(1));
  return node.tagName === selector;
}

const IDS = [
  "status-filter", "refresh-btn", "queue-msg", "queue-body",
  "detail-panel", "detail-title", "edit-question", "edit-answer",
  "approve-btn", "reject-btn", "detail-msg", "raw-list",
  "trend-empty", "trend-note", "trend-charts", "trend-body",
];
const ids = {};
for (const id of IDS) {
  ids[id] = new El(id.includes("edit") ? "textarea" : "div");
  ids[id].id = id;
}
ids["status-filter"].value = "待审";
ids["detail-panel"].classList.add("hidden");
ids["trend-empty"].classList.add("hidden");
ids["trend-note"].classList.add("hidden");

const document = {
  createElement: (tag) => new El(tag),
  getElementById: (id) => ids[id] || null,
};

const queueItems = [
  {
    id: 1,
    normalized_question: "支持货到付款吗？",
    ai_suggested_answer: "暂不支持货到付款。",
    occurrence_count: 2,
    review_status: "待审",
    approved_answer: null,
    created_at: "2026-12-18T10:00:00",
  },
];
const detail = {
  ...queueItems[0],
  raw_questions: [
    {
      id: 11,
      raw_question: "能货到付款吗",
      source: "retrieval_low_conf",
      reason: "evidence_confidence=0.200 < 阈值 0.410",
      retrieved_chunks: [
        {
          chunk_id: 3,
          section_path: "支付方式 > 货到付款",
          question: "支持货到付款吗",
          answer: "目前仅支持在线支付，暂不支持货到付款。",
          score: 0.2,
          rerank_score: 0.15,
        },
      ],
      created_at: "2026-12-18T09:59:00",
    },
    {
      id: 12,
      raw_question: "你好",
      source: "user_feedback",
      reason: "用户反馈未解决（👎）",
      retrieved_chunks: null,
      created_at: "2026-12-18T09:58:00",
    },
    {
      id: 13,
      raw_question: "不存在的问题",
      source: "self_check",
      reason: "自评不足",
      retrieved_chunks: [],
      created_at: "2026-12-18T09:57:00",
    },
  ],
};
const runs = [
  {
    id: 1,
    triggered_by: "手动",
    dataset_size: 40,
    metrics: {
      recall_at_1: 0.8, recall_at_3: 0.9, recall_at_5: 0.92,
      recall_at_10: 0.95, mrr_at_10: 0.85, faithfulness: 0.90,
    },
    created_at: "2026-12-17T10:00:00",
  },
  {
    id: 2,
    triggered_by: "定时",
    dataset_size: 40,
    metrics: {
      recall_at_1: 0.7, recall_at_3: 0.9, recall_at_5: 0.92,
      recall_at_10: 0.96, mrr_at_10: 0.80, faithfulness: 0.92,
    },
    created_at: "2026-12-18T10:00:00",
  },
];

const fetchCalls = [];
const context = vm.createContext({
  document,
  console,
  encodeURIComponent,
  fetch: async (url, init) => {
    fetchCalls.push({ url, init });
    const json = (data) => ({ ok: true, status: 200, json: async () => data });
    if (url.startsWith("/api/review/queue?status=")) return json({ items: queueItems });
    if (url === "/api/review/queue/1") return json(detail);
    if (url === "/api/review/queue/1/approve") return json({ id: 1, review_status: "通过", chunk_id: 99, vector_id: "99" });
    if (url === "/api/review/queue/1/reject") return json({ id: 1, review_status: "驳回" });
    if (url === "/api/eval/runs?limit=30") return json({ runs });
    return { ok: false, status: 404, statusText: "Not Found", json: async () => ({}) };
  },
});

vm.runInContext(pageScript, context, { filename: "static/admin.html" });
const flush = () => new Promise((resolve) => setTimeout(resolve, 0));
const assert = (cond, msg) => { if (!cond) throw new Error(msg); };
const findButtons = (root) => root.querySelectorAll("button");

await flush(); await flush();

// 1. 列表渲染
const bodyText = ids["queue-body"].textContent;
assert(bodyText.includes("支持货到付款吗？"), "应渲染标准化问题");
assert(bodyText.includes("2"), "应渲染出现次数");
assert(bodyText.includes("暂不支持货到付款。"), "应渲染示例答案");
assert(
  fetchCalls.some((c) => c.url === "/api/review/queue?status=%E5%BE%85%E5%AE%A1"),
  "初始应请求待审队列",
);

// 2. 点「查看/审核」→ 详情
const rowButtons = findButtons(ids["queue-body"]);
const viewBtn = rowButtons.find((b) => b.textContent === "查看/审核");
assert(viewBtn, "应有查看/审核按钮");
await viewBtn.click();
await flush(); await flush();
assert(!ids["detail-panel"].classList.contains("hidden"), "详情面板应展开");
assert(ids["edit-question"].value === "支持货到付款吗？", "应回填标准化问题");
assert(ids["edit-answer"].value === "暂不支持货到付款。", "应回填示例答案");
const rawText = ids["raw-list"].textContent;
assert(rawText.includes("能货到付款吗"), "应显示用户原话");
assert(rawText.includes("retrieval_low_conf"), "应显示来源");
assert(rawText.includes("支付方式 > 货到付款"), "应显示召回片段章节");
assert(rawText.includes("目前仅支持在线支付"), "应显示召回片段原文");
assert(rawText.includes("rerank_score=0.15"), "应显示召回得分");
assert(rawText.includes("该轮无检索快照"), "NULL 快照应提示无检索快照");
assert(rawText.includes("检索无命中"), "空数组快照应提示检索无命中");

// 3. 编辑后点通过 → POST approve 带编辑后的字段
ids["edit-question"].value = "到底支持货到付款吗？";
ids["edit-answer"].value = "暂不支持货到付款，仅支持在线支付。";
await ids["approve-btn"].click();
await flush(); await flush();
const approveCall = fetchCalls.find((c) => c.url === "/api/review/queue/1/approve");
assert(approveCall, "应发 approve 请求");
const approveBody = JSON.parse(approveCall.init.body);
assert(approveBody.normalized_question === "到底支持货到付款吗？", "approve 应带编辑后的问题");
assert(approveBody.approved_answer === "暂不支持货到付款，仅支持在线支付。", "approve 应带核准答案");
assert(ids["detail-msg"].textContent.includes("已通过"), "通过后应显示成功提示");

// 4. 趋势表与下滑标红
assert(ids["trend-charts"].innerHTML.includes("<svg"), "应渲染迷你折线 SVG");
assert(ids["trend-charts"].innerHTML.includes("<polyline"), "折线应有 polyline");
const trendText = ids["trend-body"].textContent;
assert(trendText.includes("Recall@1") || trendText.includes("2026-12-18"), "应渲染趋势行");
assert(trendText.includes("0.700"), "应渲染最新指标值");
const downs = ids["trend-body"].querySelectorAll(".down");
assert(downs.length >= 2, "下滑指标应带 down 标红标记（Recall@1/MRR）");
assert(downs[0].textContent.includes("▼"), "下滑应带 ▼ 字符");

// 5. 点表内驳回 → 调 reject 并刷新
const rejectButtons = findButtons(ids["queue-body"]).filter((b) => b.textContent === "驳回");
assert(rejectButtons.length >= 1, "应有表内驳回按钮");
await rejectButtons[0].click();
await flush();
assert(fetchCalls.some((c) => c.url === "/api/review/queue/1/reject"), "应发 reject 请求");

console.log("admin DOM check: all assertions passed");
