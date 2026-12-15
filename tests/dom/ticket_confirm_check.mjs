/**
 * 最小 DOM 桩：执行 static/index.html 的真实脚本，验证工单预览卡与
 * 确认/取消交互（ch08）。断言失败抛错、退出码非 0；
 * tests/test_frontend_ch08.py 用 subprocess 跑它。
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
document.body.appendChild(ids.sid);

const encoder = new TextEncoder();

function sseResponse(frames) {
  let sent = false;
  return {
    ok: true,
    body: {
      getReader() {
        return {
          async read() {
            if (sent) return { done: true };
            sent = true;
            return { done: false, value: encoder.encode(frames) };
          },
        };
      },
    },
  };
}

let failNextResume = false;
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
    if (url === "/api/chat/resume") {
      if (failNextResume) {
        failNextResume = false;
        return {
          ok: false,
          status: 400,
          statusText: "Bad Request",
          json: async () => ({ detail: "没有待确认的操作" }),
        };
      }
      const body = JSON.parse(init.body);
      const text =
        body.decision === "confirm"
          ? "工单已创建，编号 T20261210001"
          : "好的，已取消建单。";
      return sseResponse(
        `event: token\ndata: ${JSON.stringify({ text })}\n\n` +
          `event: done\ndata: {"session_id":"s1","conversation_id":7,"interrupted":false}\n\n`,
      );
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

function makeTurn(question) {
  const el = new El("div");
  const caret = new El("span");
  const thinking = new El("div");
  el.appendChild(caret);
  document.body.appendChild(el);
  ids.log.appendChild(thinking);
  return {
    el,
    caret,
    thinking,
    chip: null,
    text: "",
    citations: null,
    renderedDone: false,
    errored: false,
    question,
    turnId: "turn-" + question,
    actions: null,
    actionRow: null,
    actionButtons: new Map(),
    orderRow: null,
    orderButtons: null,
    orderChosen: false,
    orderIntent: null,
    refundRow: null,
    ticketRow: null,
    ticketCard: null,
    ticketButtons: null,
    ticketStatus: null,
    ticketDecided: false,
  };
}

const payload = {
  tool_call_id: "c1",
  ticket_type: "售后",
  description: "屏幕坏了",
};

// 1. ticket_preview 渲染预览卡，不发请求
const turn1 = makeTurn("帮我建个工单");
context.handle("ticket_preview", JSON.stringify(payload), turn1);
const ticketRow = rowByClass("ticket");
assert(ticketRow !== undefined, "ticket_preview 应渲染工单预览卡");
assert(ticketRow.textContent.includes("工单预览"), "卡片应有标题");
assert(ticketRow.textContent.includes("售后"), "卡片应显示工单类型");
assert(ticketRow.textContent.includes("屏幕坏了"), "卡片应显示问题描述");
const buttons1 = ticketRow.querySelectorAll("button");
assert(buttons1.length === 2, "卡片应有两个按钮");
assert(buttons1[0].textContent === "确认提交", "第一个按钮应是确认提交");
assert(buttons1[1].textContent === "取消", "第二个按钮应是取消");
assert(fetchCalls.length === 0, "渲染卡片不应发请求");

// 2. 点确认提交：POST /api/chat/resume，decision=confirm，回复进新气泡
await buttons1[0].click();
assert(fetchCalls.length === 1, "确认应发一次 resume 请求");
assert(fetchCalls[0].url === "/api/chat/resume", "确认请求路径错误");
const confirmBody = JSON.parse(fetchCalls[0].init.body);
assert(confirmBody.decision === "confirm", "应带 decision=confirm");
assert(confirmBody.session_id && confirmBody.user_id, "应带会话/用户");
assert(hasText("工单已创建，编号 T20261210001"), "token 应渲进回复气泡");
assert(ticketRow.textContent.includes("已提交"), "卡片应标已提交");
assert(buttons1.every((b) => b.disabled), "点完后两个按钮都应禁用");

// 3. 点取消：decision=cancel，卡片标已取消
const turn2 = makeTurn("帮我建个工单");
context.handle("ticket_preview", JSON.stringify(payload), turn2);
const ticketRow2 = ids.log.children.filter((c) => c.classList.contains("ticket")).pop();
const buttons2 = ticketRow2.querySelectorAll("button");
await buttons2[1].click();
const cancelBody = JSON.parse(fetchCalls[1].init.body);
assert(fetchCalls[1].url === "/api/chat/resume", "取消请求路径错误");
assert(cancelBody.decision === "cancel", "应带 decision=cancel");
assert(hasText("好的，已取消建单。"), "取消后的回复应渲染");
assert(ticketRow2.textContent.includes("已取消"), "卡片应标已取消");

// 4. 请求失败：显示系统提示、恢复按钮
failNextResume = true;
const turn3 = makeTurn("帮我建个工单");
context.handle("ticket_preview", JSON.stringify(payload), turn3);
const ticketRow3 = ids.log.children.filter((c) => c.classList.contains("ticket")).pop();
const buttons3 = ticketRow3.querySelectorAll("button");
await buttons3[0].click();
assert(hasText("提交失败：没有待确认的操作"), "失败应显示系统提示");
assert(buttons3.every((b) => !b.disabled), "失败后按钮应恢复可点");

// 5. done 重绘不擦掉卡片
turn1.text = "工单已创建，编号 T20261210001";
context.handle("done", JSON.stringify({ session_id: "s1", conversation_id: 7 }), turn1);
assert(rowByClass("ticket") !== undefined, "done 不应擦掉工单预览卡");

console.log("ticket DOM check: all assertions passed");
