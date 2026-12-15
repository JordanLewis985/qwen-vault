"""The single page served by web.py (HTML + CSS + JS, no external files or CDNs)."""

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>qwen-vault</title>
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'><circle cx='8' cy='8' r='7' fill='%23c2622d'/></svg>">
<style>
:root {
  --bg: #faf9f7; --panel: #f1efea; --text: #1f1e1c; --muted: #6b6862; --line: #e2dfd8;
  --user: #e9e6df; --accent: #c2622d; --code: #f4f2ee; --log: #8a867e;
}
@media (prefers-color-scheme: dark) {
  :root { --bg: #1e1d1b; --panel: #262522; --text: #ecebe8; --muted: #a29f98; --line: #3a3834;
          --user: #33312d; --accent: #e08a55; --code: #2b2a27; --log: #8f8b83; }
}
* { box-sizing: border-box; }
html, body { margin: 0; height: 100%; background: var(--bg); color: var(--text);
  font: 15px/1.6 system-ui, -apple-system, "Segoe UI", sans-serif; }
#app { display: flex; height: 100%; }
aside { width: 270px; background: var(--panel); border-right: 1px solid var(--line); display: flex;
  flex-direction: column; padding: 12px; gap: 10px; }
aside h2 { font-size: 12px; text-transform: uppercase; letter-spacing: .05em; color: var(--muted); margin: 8px 4px 0; }
button { font: inherit; cursor: pointer; border-radius: 8px; border: 1px solid var(--line); background: var(--bg);
  color: var(--text); padding: 7px 12px; }
button:hover { border-color: var(--accent); }
button.primary { background: var(--accent); color: #fff; border-color: var(--accent); }
button:disabled { opacity: .5; cursor: default; }
input[type=search] { font: inherit; width: 100%; padding: 7px 10px; border-radius: 8px; border: 1px solid var(--line);
  background: var(--bg); color: var(--text); }
.list { overflow-y: auto; flex: 1; display: flex; flex-direction: column; gap: 2px; }
.item { padding: 6px 8px; border-radius: 6px; cursor: pointer; font-size: 13.5px; }
.item:hover { background: var(--user); }
.item small { display: block; color: var(--muted); font-size: 12px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
#status { font-size: 12px; color: var(--muted); padding: 0 4px; }
main { flex: 1; display: flex; flex-direction: column; min-width: 0; }
#messages { flex: 1; overflow-y: auto; padding: 24px 16px 8px; }
.wrap { max-width: 780px; margin: 0 auto; }
.msg { margin: 0 0 18px; }
.bubble { overflow-wrap: anywhere; }
.msg.user .bubble { background: var(--user); border-radius: 14px; padding: 10px 14px; margin-left: auto;
  max-width: 85%; width: fit-content; white-space: pre-wrap; }
.msg.assistant .bubble { padding: 2px 2px; }
.msg.note .bubble { border: 1px solid var(--line); border-radius: 10px; padding: 10px 14px; background: var(--panel); }
.msg.note .title { font-size: 12px; color: var(--muted); margin-bottom: 4px; }
.logs { font-size: 12.5px; color: var(--log); margin: 4px 0 6px; font-family: ui-monospace, Consolas, monospace; }
.logs div { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.logs div.big { color: var(--accent); }
.thinking { color: var(--muted); font-size: 14px; }
.thinking::after { content: "…"; animation: blink 1.2s infinite; }
@keyframes blink { 50% { opacity: .2; } }
.error { color: #c0392b; }
.bubble p { margin: 0 0 10px; } .bubble p:last-child { margin-bottom: 0; }
.bubble pre { background: var(--code); border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px; overflow-x: auto;
  font: 13px/1.5 ui-monospace, Consolas, monospace; position: relative; }
.bubble code { font: 13px ui-monospace, Consolas, monospace; background: var(--code); padding: 1px 4px; border-radius: 4px; }
.bubble pre code { background: none; padding: 0; }
.bubble pre button.copy { position: absolute; top: 6px; right: 6px; font-size: 11px; padding: 2px 8px; }
.bubble h1, .bubble h2, .bubble h3 { font-size: 1.05em; margin: 14px 0 6px; }
.bubble ul, .bubble ol { margin: 0 0 10px; padding-left: 22px; }
.bubble a { color: var(--accent); }
.bubble .wikilink { color: var(--accent); cursor: pointer; text-decoration: underline dotted; }
.bubble blockquote { margin: 0 0 10px; padding-left: 12px; border-left: 3px solid var(--line); color: var(--muted); }
footer { padding: 10px 16px 18px; }
#form { display: flex; gap: 8px; align-items: flex-end; border: 1px solid var(--line); border-radius: 14px;
  padding: 8px; background: var(--panel); }
#input { flex: 1; resize: none; border: 0; outline: 0; background: transparent; color: var(--text);
  font: inherit; max-height: 220px; padding: 6px 8px; }
#empty { text-align: center; color: var(--muted); margin-top: 18vh; }
#empty h1 { font-weight: 500; font-size: 26px; color: var(--text); margin-bottom: 6px; }
@media (max-width: 760px) { aside { display: none; } }
</style>
</head>
<body>
<div id="app">
  <aside>
    <button class="primary" id="newchat">+ New chat</button>
    <input type="search" id="search" placeholder="Search memory…">
    <h2 id="listtitle">Past sessions</h2>
    <div class="list" id="list"></div>
    <div id="status">connecting…</div>
  </aside>
  <main>
    <div id="messages"><div class="wrap" id="thread">
      <div id="empty"><h1>qwen-vault</h1><div>Chat with your local Qwen. Memory carries over between chats.</div></div>
    </div></div>
    <footer><div class="wrap">
      <form id="form">
        <textarea id="input" rows="1" placeholder="Message Qwen…  (Enter to send, Shift+Enter for a new line)"></textarea>
        <button class="primary" id="send" type="submit">Send</button>
      </form>
    </div></footer>
  </main>
</div>
<script>
let conversation = null, busy = false;
const $ = id => document.getElementById(id);
const thread = $("thread"), input = $("input"), sendBtn = $("send");

// ---------- tiny markdown renderer (escapes everything first) ----------
function esc(s) { return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;"); }
function inline(s) {
  const codes = [];
  s = s.replace(/`([^`\n]+)`/g, (_, c) => { codes.push(c); return "\u0000" + (codes.length - 1) + "\u0000"; });
  s = esc(s)
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>")
    .replace(/\[\[([^\]|]+)(?:\|([^\]]+))?\]\]/g, (_, n, l) => `<span class="wikilink" data-note="${n}">${l || n}</span>`)
    .replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  return s.replace(/\u0000(\d+)\u0000/g, (_, i) => "<code>" + esc(codes[+i]) + "</code>");
}
function md(src) {
  const out = [], lines = src.replace(/\r/g, "").split("\n");
  let i = 0, para = [];
  const flush = () => { if (para.length) { out.push("<p>" + inline(para.join("\n")).replace(/\n/g, "<br>") + "</p>"); para = []; } };
  while (i < lines.length) {
    const l = lines[i];
    const fence = l.match(/^\s*```\s*([\w+-]*)/);
    if (fence) {
      flush(); const buf = []; i++;
      while (i < lines.length && !/^\s*```/.test(lines[i])) buf.push(lines[i++]);
      i++; out.push('<pre><button class="copy">copy</button><code>' + esc(buf.join("\n")) + "</code></pre>"); continue;
    }
    const h = l.match(/^(#{1,6})\s+(.*)/);
    if (h) { flush(); const n = Math.min(h[1].length + 1, 3); out.push(`<h${n}>${inline(h[2])}</h${n}>`); i++; continue; }
    if (/^\s*([-*+]|\d+[.)])\s+/.test(l)) {
      flush(); const ordered = /^\s*\d/.test(l), items = [];
      while (i < lines.length && /^\s*([-*+]|\d+[.)])\s+/.test(lines[i])) items.push(lines[i++].replace(/^\s*([-*+]|\d+[.)])\s+/, ""));
      const tag = ordered ? "ol" : "ul";
      out.push(`<${tag}>` + items.map(t => "<li>" + inline(t) + "</li>").join("") + `</${tag}>`); continue;
    }
    if (/^>\s?/.test(l)) {
      flush(); const q = [];
      while (i < lines.length && /^>\s?/.test(lines[i])) q.push(lines[i++].replace(/^>\s?/, ""));
      out.push("<blockquote>" + inline(q.join("\n")).replace(/\n/g, "<br>") + "</blockquote>"); continue;
    }
    if (!l.trim()) { flush(); i++; continue; }
    para.push(l); i++;
  }
  flush();
  return out.join("");
}

// ---------- rendering ----------
function scrollDown() { const m = $("messages"); m.scrollTop = m.scrollHeight; }
function addMsg(role, html, title) {
  $("empty")?.remove();
  const d = document.createElement("div"); d.className = "msg " + role;
  d.innerHTML = (title ? `<div class="title">${esc(title)}</div>` : "") + '<div class="logs"></div><div class="bubble"></div>';
  d.querySelector(".bubble").innerHTML = html;
  thread.appendChild(d); scrollDown(); return d;
}
thread.addEventListener("click", e => {
  const c = e.target.closest("button.copy");
  if (c) { navigator.clipboard.writeText(c.nextElementSibling.textContent); c.textContent = "copied"; setTimeout(() => c.textContent = "copy", 1200); }
  const w = e.target.closest(".wikilink"); if (w) openNote(w.dataset.note);
});

// ---------- chat ----------
async function send(text) {
  busy = true; sendBtn.disabled = true;
  addMsg("user", esc(text));
  const box = addMsg("assistant", '<span class="thinking">Thinking</span>');
  const logs = box.querySelector(".logs"), bubble = box.querySelector(".bubble");
  try {
    const r = await fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ conversation, message: text }) });
    if (!r.ok) { bubble.innerHTML = '<span class="error">' + esc((await r.json()).error || r.statusText) + "</span>"; return; }
    const reader = r.body.getReader(), dec = new TextDecoder(); let buf = "";
    for (;;) {
      const { value, done } = await reader.read(); if (done) break;
      buf += dec.decode(value, { stream: true });
      let k;
      while ((k = buf.indexOf("\n\n")) >= 0) {
        const chunk = buf.slice(0, k); buf = buf.slice(k + 2);
        if (!chunk.startsWith("data: ")) continue;
        const ev = JSON.parse(chunk.slice(6));
        if (ev.type === "conversation") conversation = ev.id;
        else if (ev.type === "log") {
          const d = document.createElement("div");
          d.textContent = ev.text.replace(/^\[[^\]]+\]\s*/, "");
          if (/context full|cut off|compacted|Forgot/.test(ev.text)) d.className = "big";
          d.title = ev.text; logs.appendChild(d); scrollDown();
        } else if (ev.type === "reply") { bubble.innerHTML = md(ev.text || "(empty reply)"); loadSessions(); }
        else if (ev.type === "error") bubble.innerHTML = '<span class="error">' + esc(ev.text) + "</span>";
        scrollDown();
      }
    }
  } catch (e) {
    bubble.innerHTML = '<span class="error">Lost connection to the qwen-vault server: ' + esc(String(e)) + "</span>";
  } finally { busy = false; sendBtn.disabled = false; input.focus(); }
}
$("form").addEventListener("submit", e => {
  e.preventDefault(); const t = input.value.trim(); if (!t || busy) return;
  input.value = ""; grow(); send(t);
});
input.addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("form").requestSubmit(); } });
function grow() { input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, 220) + "px"; }
input.addEventListener("input", grow);
$("newchat").addEventListener("click", async () => {
  if (busy) return;
  const r = await fetch("/api/new", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
  conversation = (await r.json()).id;
  thread.innerHTML = '<div id="empty"><h1>New chat</h1><div>Fresh context. Your memory is still there.</div></div>';
  input.focus();
});

// ---------- sidebar: sessions, memory search, notes ----------
async function openNote(name) {
  const r = await fetch("/api/note?name=" + encodeURIComponent(name));
  if (!r.ok) { addMsg("note", '<span class="error">No note named ' + esc(name) + "</span>"); return; }
  const n = await r.json();
  addMsg("note", md(n.body), "Note: " + n.name + " (read only, not sent to Qwen)");
}
function fill(items, sub) {
  const list = $("list"); list.innerHTML = "";
  if (!items.length) { list.innerHTML = '<div class="item"><small>Nothing yet</small></div>'; return; }
  for (const it of items) {
    const d = document.createElement("div"); d.className = "item";
    d.innerHTML = esc(it.name) + "<small>" + esc(sub(it)) + "</small>";
    d.onclick = () => openNote(it.name); list.appendChild(d);
  }
}
async function loadSessions() {
  if ($("search").value.trim()) return;
  $("listtitle").textContent = "Past sessions";
  fill(await (await fetch("/api/sessions")).json(), s => s.updated.replace("T", " "));
}
let st;
$("search").addEventListener("input", () => {
  clearTimeout(st);
  st = setTimeout(async () => {
    const q = $("search").value.trim();
    if (!q) return loadSessions();
    $("listtitle").textContent = "Memory matches";
    fill(await (await fetch("/api/search?q=" + encodeURIComponent(q))).json(), h => h.summary);
  }, 250);
});
fetch("/api/status").then(r => r.json()).then(s => {
  $("status").textContent = `${s.model} · ${s.notes} notes · ${s.context_tokens.toLocaleString()} token window`;
}).catch(() => $("status").textContent = "server not reachable");
loadSessions(); input.focus();
</script>
</body>
</html>
"""
