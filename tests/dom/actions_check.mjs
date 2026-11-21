/**
 * 最小 DOM 桩：直接执行 static/index.html 里的真实脚本，验证 actions 交互。
 *
 * 只实现页面用到的那一小撮 DOM API。断言失败时抛错、进程退出码非 0；
 * `tests/test_frontend_actions.py` 用 subprocess 跑它。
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
    if (selector.startsWith(".")) return this.classList.contains(selector.slice(1));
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
  fetch: async (url, init) => {
    fetchCalls.push({ url, init });
    return {
      ok: true,
      json: async () => ({ message: "工单已创建：编号 T123" }),
    };
  },
});

vm.runInContext(pageScript, context, { filename: "static/index.html" });

function assert(condition, message) {
  if (!condition) throw new Error(message);
}

function actionRow() {
  return ids.log.children.find((child) =>
    child.classList.contains("actions"),
  );
}

function hasText(text) {
  return ids.log.children.some((child) => child.textContent.includes(text));
}

// 1. 没有 actions 事件时不应有按钮
assert(actionRow() === undefined, "初始页面不应有动作按钮");

const turn = {
  el: new El("div"),
  caret: new El("span"),
  thinking: new El("div"),
  chip: null,
  text: "",
  citations: null,
  renderedDone: false,
  errored: false,
  question: "我要投诉",
  turnId: "turn-1",
  actions: null,
  actionRow: null,
};
document.body.appendChild(turn.el);
ids.log.appendChild(turn.thinking);

context.handle(
  "actions",
  JSON.stringify({
    items: [
      { id: "transfer_human", label: "转人工" },
      { id: "create_ticket", label: "建工单", ticket_type: "投诉" },
    ],
  }),
  turn,
);

// 2. 两个独立按钮；渲染本身不发请求
const row = actionRow();
assert(row !== undefined, "actions 事件应渲染按钮行");
assert(row.children.length === 2, "应该有两个按钮");
assert(fetchCalls.length === 0, "渲染按钮不应发请求");
const [transfer, create] = row.children;

// 3. 建工单：发一次 POST，成功后只禁用自己
await create.click();
assert(fetchCalls.length === 1, "点建工单应发一次请求");
const body = JSON.parse(fetchCalls[0].init.body);
assert(fetchCalls[0].url === "/api/actions/ticket", "请求路径错误");
assert(body.session_id && body.user_id, "请求缺 session/user");
assert(body.description === "我要投诉", "description 应为用户原话");
assert(body.ticket_type === "投诉", "ticket_type 应原样带上");
assert(create.disabled, "建工单成功后应禁用自己");
assert(!transfer.disabled, "建工单不应禁用转人工");
assert(hasText("工单已创建：编号 T123"), "应显示建单结果");

// 4. 转人工：不发请求，显示两段本地文案，且不影响另一个按钮
await transfer.click();
assert(fetchCalls.length === 1, "转人工不应发请求");
assert(hasText("已转接人工客服"), "应显示已转接人工客服");
assert(hasText("您好，我是客服小猫，请问有什么可以帮您的"), "应出现小猫问候");
assert(transfer.disabled, "转人工点击后应禁用自己");

// 5. 未点击时不产生任何后端动作
assert(fetchCalls.length === 1, "整体只应有一次建单请求");

console.log("actions DOM check: all assertions passed");
