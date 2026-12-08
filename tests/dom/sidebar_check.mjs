/**
 * 会话侧栏 DOM 桩：执行 static/index.html 真实脚本，验证列表、切换回载、
 * 新对话、发送带 conversation_id、列表失败静默降级。
 *
 * tests/test_frontend_sidebar.py 用 subprocess 跑它。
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
for (const id of ["log", "input", "send", "new", "sid", "conv-list"]) {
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
for (const id of ["log", "input", "send", "new", "sid", "conv-list"]) {
  document.body.appendChild(ids[id]);
}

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

function jsonResponse(data) {
  return { ok: true, json: async () => data };
}

const conversations = [
  {
    id: 2,
    preview: "第二个问题",
    updated_at: "2026-12-08T10:00:00",
    summarized: true,
    status: "进行中",
  },
  {
    id: 1,
    preview: "第一个问题",
    updated_at: "2026-12-08T09:00:00",
    summarized: false,
    status: "进行中",
  },
];

const messages = {
  2: [
    { id: 21, role: "user", content: "第二个问题" },
    { id: 22, role: "assistant", content: "第二个回答" },
    { id: 23, role: "tool", content: "工具秘密" },
    { id: 24, role: "assistant", content: "" },
  ],
  1: [
    { id: 11, role: "user", content: "第一个问题" },
    { id: 12, role: "assistant", content: "第一个回答" },
  ],
};

let failList = false;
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
    if (url.startsWith("/api/conversations?user_id=")) {
      if (failList) {
        return { ok: false, status: 500, json: async () => ({}) };
      }
      return jsonResponse({ items: conversations });
    }
    const match = url.match(/^\/api\/conversations\/(\d+)\/messages/);
    if (match) {
      return jsonResponse({ items: messages[Number(match[1])] || [] });
    }
    if (url === "/api/chat") {
      return sseResponse(
        'event: token\ndata: {"text":"好"}\n\n' +
          'event: done\ndata: {"session_id":"s1","conversation_id":3}\n\n',
      );
    }
    return { ok: false, status: 404, json: async () => ({}) };
  },
});

vm.runInContext(pageScript, context, { filename: "static/index.html" });

const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

function assert(condition, message) {
  if (!condition) throw new Error(message);
}

// 1. 页面加载后侧栏列出两个会话（新在前），有已摘要徽章
await flush();
await flush();
const list = ids["conv-list"];
assert(list.children.length === 2, "侧栏应渲染两个会话");
assert(
  list.children[0].textContent.includes("第二个问题"),
  "第一个应是最新会话",
);
assert(
  list.children[0].textContent.includes("已摘要"),
  "最新会话应有已摘要徽章",
);
assert(
  list.children[1].textContent.includes("第一个问题"),
  "第二个应是旧会话",
);
assert(!list.children[0].classList.contains("active"), "初始无选中会话");

// 2. 点旧会话：回载 user/assistant 正文，跳过 tool/空 assistant
await list.children[0].click();
await flush();
await flush();
assert(ids.sid.textContent === "2", "切换后 sid 应显示 conversation id");
assert(list.children[0].classList.contains("active"), "当前会话应高亮");
const logText = ids.log.textContent;
assert(logText.includes("第二个问题"), "应回载用户消息");
assert(logText.includes("第二个回答"), "应回载客服回答");
assert(!logText.includes("工具秘密"), "不应回载工具结果");

// 3. 在旧会话里发送：请求体带 conversation_id
const beforeSend = fetchCalls.filter((call) => call.url === "/api/chat").length;
ids.input.value = "继续问";
await context.send();
await flush();
const chatCalls = fetchCalls.filter((call) => call.url === "/api/chat");
assert(chatCalls.length === beforeSend + 1, "应发一次 /api/chat");
assert(
  JSON.parse(chatCalls[chatCalls.length - 1].init.body).conversation_id === 2,
  "续聊请求应带 conversation_id",
);

// 4. 新对话：清空界面、换 session，发送不带 conversation_id
await ids.new.click();
assert(ids.log.children.length === 0, "新对话应清空聊天区");
assert(ids.sid.textContent !== "2", "新对话应换 session 展示");
ids.input.value = "新话题";
await context.send();
await flush();
const latestChat = fetchCalls.filter((call) => call.url === "/api/chat").pop();
const latestBody = JSON.parse(latestChat.init.body);
assert(
  latestBody.conversation_id === undefined,
  "新对话发送不应带 conversation_id",
);

// 5. 列表接口失败静默：不抛、不清空已有侧栏，聊天仍可发
failList = true;
await context.loadConversations();
assert(list.children.length === 2, "失败时不应清空已有侧栏");
ids.input.value = "失败也能聊";
const beforeFailure = fetchCalls.filter(
  (call) => call.url === "/api/chat",
).length;
await context.send();
assert(
  fetchCalls.filter((call) => call.url === "/api/chat").length ===
    beforeFailure + 1,
  "侧栏失败不应影响聊天",
);

console.log("sidebar DOM check: all assertions passed");
