/**
 * 最小 DOM 桩：执行 static/index.html 的真实脚本，验证聊天页 👎 接线：落 /api/feedback、本地台账与锁定、失败静默（ch09）。断言失败抛错、退出码非 0；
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

const fetchCalls = [];
const storage = {};
let failFeedback = false;
const localStorage = {
  getItem: (key) => (key in storage ? storage[key] : null),
  setItem: (key, value) => { storage[key] = String(value); },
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
    if (url.startsWith("/api/conversations?user_id=")) {
      return { ok: true, json: async () => ({ items: [] }) };
    }
    if (url === "/api/feedback") {
      if (failFeedback) throw new Error("network down");
      return { ok: true, json: async () => ({ recorded: true, pool_id: 1 }) };
    }
    return { ok: false, json: async () => ({}) };
  },
});

vm.runInContext(pageScript, context, { filename: "static/index.html" });

const assert = (cond, msg) => { if (!cond) throw new Error(msg); };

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
    text: "暂不支持货到付款。",
    citations: [],
    renderedDone: false,
    errored: false,
    question,
    turnId: "turn-" + question,
    serverTurnId: null,
  };
}

const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

// 1. done 带 turn_id → 重绘反馈条并记下 serverTurnId
const turn = makeTurn("能货到付款吗");
context.handle(
  "done",
  JSON.stringify({ session_id: "s1", conversation_id: 5, turn_id: "srv-turn-1" }),
  turn,
);
const feedbackRow = turn.el.querySelector(".feedback");
assert(feedbackRow, "done 后应渲染反馈条");
assert(turn.serverTurnId === "srv-turn-1", "应保存服务端 turn_id");
const buttons = feedbackRow.querySelectorAll("button");
assert(buttons.length === 2, "应有 👍/👎 两个按钮");
assert(buttons[1].textContent === "👎 没帮助", "第二个按钮应是 👎");

// 2. 点 👎：发 /api/feedback 且写本地台账、锁定按钮
await buttons[1].click();
await flush();
const fbCalls = fetchCalls.filter((c) => c.url === "/api/feedback");
assert(fbCalls.length === 1, "点 👎 应发一次 /api/feedback");
const fbBody = JSON.parse(fbCalls[0].init.body);
assert(fbBody.conversation_id === 5, "应带 conversation_id");
assert(fbBody.user_id, "应带 user_id");
assert(fbBody.turn_id === "srv-turn-1", "应带服务端 turn_id");
assert(fbBody.rating === "down", "rating 应为 down");
assert(fbBody.question === "能货到付款吗", "应带用户问题");
assert(buttons[0].disabled && buttons[1].disabled, "点完两个按钮都应锁定");
assert(storage["mew.feedback.v1"].includes('"rating":"down"'), "本地台账应仍记录");

// 3. 👍 不调后端
const turn2 = makeTurn("怎么退货");
context.handle(
  "done",
  JSON.stringify({ session_id: "s1", conversation_id: 5, turn_id: "srv-turn-2" }),
  turn2,
);
const row2 = turn2.el.querySelector(".feedback");
const buttons2 = row2.querySelectorAll("button");
await buttons2[0].click();
await flush();
assert(
  fetchCalls.filter((c) => c.url === "/api/feedback").length === 1,
  "👍 不应调用后端",
);

// 4. 请求失败静默：页面仍锁定、本地台账仍记录、不抛错
failFeedback = true;
const turn3 = makeTurn("能便宜点吗");
context.handle(
  "done",
  JSON.stringify({ session_id: "s1", conversation_id: 5, turn_id: "srv-turn-3" }),
  turn3,
);
const row3 = turn3.el.querySelector(".feedback");
const buttons3 = row3.querySelectorAll("button");
await buttons3[1].click();
await flush();
assert(
  fetchCalls.filter((c) => c.url === "/api/feedback").length === 2,
  "失败时仍应尝试发请求",
);
assert(buttons3[1].disabled, "请求失败后按钮仍应锁定");
assert(storage["mew.feedback.v1"].includes("能便宜点吗"), "本地台账仍记录");

console.log("feedback DOM check: all assertions passed");
