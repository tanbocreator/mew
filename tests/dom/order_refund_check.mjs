/**
 * 最小 DOM 桩：执行 static/index.html 的真实脚本，验证订单卡片与退款表单。
 *
 * 只实现页面用到的那一小撮 DOM API。断言失败抛错、进程退出码非 0；
 * tests/test_frontend_ch06.py 用 subprocess 跑它。
 */

import fs from "node:fs";
import vm from "node:vm";
import { randomUUID } from "node:crypto";

const html = fs.readFileSync(
  new URL("../../static/index.html", import.meta.url),
  "utf8",
);
const scriptMatch = html.match(/<script>([\s\S]*?)<\/script>/);
if (!scriptMatch) throw new Error("index.html 里找不到 <script>");
const pageScript = scriptMatch[1];

class ClassList {
  constructor(el) {
    this.el = el;
  }
  get _classes() {
    return this.el._classes;
  }
  add(name) {
    if (!this._classes.includes(name)) this._classes.push(name);
  }
  remove(name) {
    this.el._classes = this._classes.filter((item) => item !== name);
  }
  contains(name) {
    return this._classes.includes(name);
  }
}

class El {
  constructor(tagName) {
    this.tagName = tagName;
    this._classes = [];
    this.classList = new ClassList(this);
    this.children = [];
    this.parentNode = null;
    this._text = "";
    this.dataset = {};
    this.style = {};
    this.disabled = false;
    this.value = "";
    this.type = "";
    this.title = "";
    this.id = "";
    this.scrollTop = 0;
    this.scrollHeight = 0;
    this.clientHeight = 0;
    this._listeners = {};
  }
  get className() {
    return this._classes.join(" ");
  }
  set className(value) {
    this._classes = String(value).split(/\s+/).filter(Boolean);
  }
  get textContent() {
    if (this.tagName === "#text") return this._text;
    if (this.children.length === 0) return this._text;
    return this.children.map((child) => child.textContent).join("");
  }
  set textContent(value) {
    this.children = [];
    this._text = String(value);
  }
  set innerHTML(value) {
    this.children = [];
    this._text = String(value);
  }
  appendChild(child) {
    child.parentNode = this;
    this.children.push(child);
    return child;
  }
  replaceChildren(...nodes) {
    this.children = [];
    this._text = "";
    for (const node of nodes) this.appendChild(node);
  }
  remove() {
    if (!this.parentNode) return;
    const index = this.parentNode.children.indexOf(this);
    if (index >= 0) this.parentNode.children.splice(index, 1);
    this.parentNode = null;
  }
  get isConnected() {
    let node = this;
    while (node) {
      if (node === document.body) return true;
      node = node.parentNode;
    }
    return false;
  }
  addEventListener(type, handler) {
    (this._listeners[type] ||= []).push(handler);
  }
  click() {
    const handlers = this._listeners.click || [];
    return handlers.reduce(
      (promise, handler) => promise.then(() => handler.call(this, {})),
      Promise.resolve(),
    );
  }
  setAttribute(name, value) {
    this[name] = value;
  }
  focus() {}
  querySelectorAll(selector) {
    const matches = [];
    const walk = (node) => {
      for (const child of node.children) {
        if (child.matches(selector)) matches.push(child);
        walk(child);
      }
    };
    walk(this);
    return matches;
  }
  querySelector(selector) {
    return this.querySelectorAll(selector)[0] || null;
  }
  matches(selector) {
    if (selector.startsWith(".")) {
      return this.classList.contains(selector.slice(1));
    }
    if (selector.startsWith("#")) return this.id === selector.slice(1);
    return this.tagName === selector;
  }
}

const ids = {};
for (const id of ["log", "input", "send", "new", "sid"]) {
  ids[id] = new El(id === "input" ? "textarea" : "div");
  ids[id].id = id;
}

const document = {
  body: new El("body"),
  createElement: (tagName) => new El(tagName),
  createElementNS: (_ns, tagName) => new El(tagName),
  createTextNode: (text) => {
    const node = new El("#text");
    node._text = String(text);
    return node;
  },
  getElementById: (id) => ids[id] || null,
};
document.body.appendChild(ids.log);
document.body.appendChild(ids.input);
document.body.appendChild(ids.send);
document.body.appendChild(ids.new);

const encoder = new TextEncoder();

function sseResponse(text) {
  let sent = false;
  return {
    ok: true,
    body: {
      getReader() {
        return {
          async read() {
            if (sent) return { done: true };
            sent = true;
            return { done: false, value: encoder.encode(text) };
          },
        };
      },
    },
  };
}

const fetchCalls = [];
const localStorage = {
  getItem: () => null,
  setItem: () => {},
};
const context = vm.createContext({
  document,
  localStorage,
  crypto: { randomUUID },
  console,
  TextEncoder,
  TextDecoder,
  fetch: async (url, init) => {
    fetchCalls.push({ url, init });
    if (url === "/api/chat") {
      return sseResponse(
        'event: token\ndata: {"text":"好"}\n\nevent: done\ndata: {"session_id":"s1"}\n\n',
      );
    }
    if (url === "/api/actions/refund") {
      return {
        ok: true,
        json: async () => ({ message: "退款申请已提交：T123" }),
      };
    }
    return { ok: false, json: async () => ({}) };
  },
});

vm.runInContext(pageScript, context, { filename: "static/index.html" });

function assert(condition, message) {
  if (!condition) throw new Error(message);
}

function rowByClass(name) {
  return ids.log.children.find((child) => child.classList.contains(name));
}

function hasText(text) {
  return ids.log.children.some((child) => child.textContent.includes(text));
}

// 1. 初始没有卡片/表单
assert(rowByClass("orders") === undefined, "初始不应有订单卡片");
assert(rowByClass("refund") === undefined, "初始不应有退款表单");

const turn = {
  el: new El("div"),
  caret: new El("span"),
  thinking: new El("div"),
  chip: null,
  text: "",
  citations: null,
  renderedDone: false,
  errored: false,
  question: "我要退款",
  turnId: "turn-1",
  actions: null,
  actionRow: null,
  actionButtons: new Map(),
  orderRow: null,
  orderButtons: null,
  orderChosen: false,
  orderIntent: null,
  refundRow: null,
};
turn.el.appendChild(turn.caret);
document.body.appendChild(turn.el);
ids.log.appendChild(turn.thinking);

const orderPayload = {
  items: [
    {
      order_id: "SO111111",
      product: "全价冻干猫粮",
      status: "已签收",
      amount: 99.0,
      created_at: "2026-11-20",
      signed_at: "2026-11-22",
    },
    {
      order_id: "SO222222",
      product: "豆腐猫砂 原味",
      status: "运输中",
      amount: 39.9,
      created_at: "2026-11-23",
      signed_at: null,
    },
    {
      order_id: "SO333333",
      product: "宠物自动饮水机",
      status: "已发货",
      amount: 129.0,
      created_at: "2026-11-24",
      signed_at: null,
    },
  ],
  intent: "退款退货",
  question: "我要退款",
};

// 2. order_select 渲染 3 张卡片，本身不发请求
context.handle("order_select", JSON.stringify(orderPayload), turn);
const orderRow = rowByClass("orders");
assert(orderRow !== undefined, "order_select 应渲染卡片行");
assert(orderRow.children.length === 3, "应该有三张订单卡片");
assert(fetchCalls.length === 0, "渲染卡片不应发请求");
assert(orderRow.children[0].textContent.includes("SO111111"), "卡片应显示订单号");

// 3. 点第一张卡片：只发一次 /api/chat，body 带 selected_order_id，同组全禁用
await orderRow.children[0].click();
assert(fetchCalls.length === 1, "点卡片应只发一次 /api/chat");
assert(fetchCalls[0].url === "/api/chat", "请求路径错误");
const chatBody = JSON.parse(fetchCalls[0].init.body);
assert(chatBody.selected_order_id === "SO111111", "应带 selected_order_id");
assert(chatBody.message.includes("SO111111"), "合成消息应含订单号");
assert(orderRow.children.every((card) => card.disabled), "同组卡片应全部禁用");
assert(hasText("已选择订单 SO111111"), "应显示已选择订单");

// 4. refund_form 渲染固定类目下拉与提交按钮
context.handle(
  "refund_form",
  JSON.stringify({
    order_id: "SO111111",
    reasons: ["质量问题", "七天无理由", "其他"],
    note: "提交后由人工审核，最终结果以审核为准。",
  }),
  turn,
);
const refundRow = rowByClass("refund");
assert(refundRow !== undefined, "refund_form 应渲染表单");
const select = refundRow.querySelector("select");
assert(select !== null, "表单应有下拉");
assert(select.children.length === 3, "下拉选项应来自 reasons");
select.value = "七天无理由";
const submit = refundRow.querySelector("button");
await submit.click();
assert(fetchCalls.length === 2, "提交应只发一次 /api/actions/refund");
assert(fetchCalls[1].url === "/api/actions/refund", "提交路径错误");
const refundBody = JSON.parse(fetchCalls[1].init.body);
assert(refundBody.order_id === "SO111111", "提交应带订单号");
assert(refundBody.reason === "七天无理由", "提交应带选中的原因");
assert(submit.disabled, "提交成功后应禁用按钮");
assert(hasText("退款申请已提交：T123"), "应显示提交结果");

// 5. done 重绘气泡后，卡片与表单行仍在
turn.text = "好";
context.handle("done", JSON.stringify({ session_id: "s1" }), turn);
assert(rowByClass("orders") !== undefined, "done 不应擦掉订单卡片");
assert(rowByClass("refund") !== undefined, "done 不应擦掉退款表单");

console.log("order/refund DOM check: all assertions passed");
