(() => {
  "use strict";

  const PROMPT_POOL = [
    "Write a Python LRU cache without using functools",
    "Explain how FlashAttention avoids materializing the attention matrix",
    "Derive the closed-form sum of the first n squares",
    "Compare rotary positional embeddings with sinusoidal encodings",
    "Refactor a recursive DFS in Python to be iterative",
    "Why does RMSNorm drop mean-centering compared to LayerNorm?",
    "Write a bash one-liner to find the 10 largest files in a repo",
    "Explain speculative decoding and why it stays lossless",
    "Implement a minimal token-bucket rate limiter in Python",
    "Walk through how KV cache paging eliminates memory fragmentation",
    "Summarize the tradeoffs between FP8 and E2M1 FP4 quantization",
    "Write a SQL query to find the second highest salary per department",
    "Explain how load balancing works in Mixture-of-Experts models",
    "Convert a nested JSON tree into flattened dot-notation keys",
    "What is the difference between reverse-KL and forward-KL distillation?",
    "Write a clean Dockerfile for a minimal Python FastAPI service",
    "Explain why cosine and 1-sqrt learning rate decay behave differently",
    "Build a regex that validates semantic version strings",
    "How does Direct Preference Optimization remove the reward model?",
    "Write a short proof that there are infinitely many prime numbers",
    "Debug a subtle race condition in an async producer-consumer queue",
    "Explain sliding-window attention and its memory complexity",
    "Write a TypeScript debounce helper with proper generic types",
    "Give three concise mental models for debugging gradient explosions",
  ];

  const STORAGE_KEY = "mini_llm_chats_v1";
  const SIDEBAR_KEY = "mini_llm_sidebar_v1";

  const COPY_SVG = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>`;
  const REGEN_SVG = `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a9 9 0 1 1-2.64-6.36"/><polyline points="21 3 21 9 15 9"/></svg>`;
  const AVATAR_SVG = `<svg width="11" height="11" viewBox="0 0 12 12" fill="none"><circle cx="3.7" cy="6" r="1.5" fill="#fff"/><circle cx="8.3" cy="6" r="1.5" fill="#fff"/></svg>`;
  const CHEVRON_SVG = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="m9 18 6-6-6-6"/></svg>`;

  const $ = (id) => document.getElementById(id);
  const el = (tag, cls, text) => {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  };

  function loadJson(key, fallback) {
    try { return JSON.parse(localStorage.getItem(key) || "null") ?? fallback; } catch { return fallback; }
  }
  const loadChats = () => { const v = loadJson(STORAGE_KEY, []); return Array.isArray(v) ? v : []; };
  const saveChats = () => { try { localStorage.setItem(STORAGE_KEY, JSON.stringify(state.chats.slice(0, 60))); } catch {} };
  const loadSidebarPref = () => { try { const v = localStorage.getItem(SIDEBAR_KEY); return v === null ? true : v === "1"; } catch { return true; } };
  const saveSidebarPref = () => { try { localStorage.setItem(SIDEBAR_KEY, state.sidebarOpen ? "1" : "0"); } catch {} };

  const initialChats = loadChats();
  const state = {
    chats: initialChats,
    activeId: null,
    sidebarOpen: initialChats.length > 0 ? loadSidebarPref() : false,
    streaming: false,
    abortCtrl: null,
    thinking: true,
    temp: 0.7,
    topP: 0.95,
    maxTokens: 512,
    modelName: document.body.dataset.model || "mini-llm",
    autoScroll: true,
  };

  const appEl = $("app");
  const sidebarEl = $("sidebar");
  const sidebarToggleBtn = $("sidebarToggleBtn");
  const historyListEl = $("historyList");
  const examplesListEl = $("examplesList");
  const chatScrollEl = $("chatScroll");
  const chatColEl = $("chatCol");
  const scrollBottomBtn = $("scrollBottomBtn");
  const landingSlot = $("landingComposerSlot");
  const chatSlot = $("chatComposerSlot");
  const composerCard = $("composerCard");
  const promptInput = $("promptInput");
  const sendBtn = $("sendBtn");
  const sendIcon = $("sendIcon");
  const thinkToggleBtn = $("thinkToggleBtn");
  const modelPillBtn = $("modelPillBtn");
  const paramsPopover = $("paramsPopover");
  const tempInput = $("tempInput");
  const toppInput = $("toppInput");
  const maxTokInput = $("maxTokInput");
  const searchWrap = $("searchWrap");
  const searchInput = $("searchInput");

  const escapeHtml = (s) =>
    String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  async function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      try { await navigator.clipboard.writeText(text); return true; } catch {}
    }
    const ta = el("textarea");
    ta.value = text;
    ta.style.cssText = "position:fixed;opacity:0";
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try { ok = document.execCommand("copy"); } catch {}
    ta.remove();
    return ok;
  }

  function flashCopied(btn) {
    const span = btn.querySelector("span");
    span.textContent = "Copied";
    setTimeout(() => { span.textContent = "Copy"; }, 1400);
  }

  const activeChat = () => state.chats.find((c) => c.id === state.activeId) || null;
  const isNearBottom = () => chatScrollEl.scrollHeight - chatScrollEl.scrollTop - chatScrollEl.clientHeight < 80;
  const updateScrollButton = () => scrollBottomBtn.classList.toggle("visible", Boolean(activeChat()) && !isNearBottom());

  function scrollToBottom(smooth = false) {
    chatScrollEl.scrollTo({ top: chatScrollEl.scrollHeight, behavior: smooth ? "smooth" : "auto" });
    state.autoScroll = true;
    scrollBottomBtn.classList.remove("visible");
  }

  function setSidebarOpen(open, persist = true) {
    state.sidebarOpen = Boolean(open);
    if (persist) saveSidebarPref();
    sidebarEl.classList.toggle("hidden", !state.sidebarOpen);
    appEl.classList.toggle("sidebar-visible", state.sidebarOpen);
    sidebarToggleBtn.setAttribute("aria-expanded", String(state.sidebarOpen));
    sidebarToggleBtn.title = state.sidebarOpen ? "Close sidebar (⌘B)" : "Open sidebar (⌘B)";
  }

  // ---- Examples ----
  function renderExamples() {
    const pool = [...PROMPT_POOL];
    for (let i = pool.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [pool[i], pool[j]] = [pool[j], pool[i]];
    }
    examplesListEl.innerHTML = "";
    for (const text of pool.slice(0, 4)) {
      const btn = el("button", "example-chip");
      btn.type = "button";
      btn.innerHTML = `<span>${escapeHtml(text)}</span>${CHEVRON_SVG}`;
      btn.addEventListener("click", () => {
        promptInput.value = text;
        updateSendEnabled();
        submitMessage();
      });
      examplesListEl.appendChild(btn);
    }
  }

  // ---- Layout & History ----
  function syncLayout() {
    const inChat = Boolean(activeChat());
    appEl.classList.toggle("chat-mode", inChat);
    appEl.classList.toggle("has-chats", state.chats.length > 0);
    const targetSlot = inChat ? chatSlot : landingSlot;
    if (composerCard.parentElement !== targetSlot) targetSlot.appendChild(composerCard);
    setSidebarOpen(inChat && state.sidebarOpen, false);
    renderHistory();
    renderMessages();
    updateScrollButton();
  }

  function startNewChat() {
    if (state.streaming && state.abortCtrl) state.abortCtrl.abort();
    state.activeId = null;
    promptInput.value = "";
    autoResize();
    updateSendEnabled();
    renderExamples();
    syncLayout();
    promptInput.focus();
  }

  function dayBucket(ts) {
    const now = new Date();
    const startToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
    if (ts >= startToday) return "Today";
    if (ts >= startToday - 86400000) return "Yesterday";
    return "Previous";
  }

  function beginRename(chat, titleEl) {
    const input = el("input", "history-rename");
    input.type = "text";
    input.value = chat.title || "New chat";
    titleEl.replaceWith(input);
    input.focus();
    input.select();

    let done = false;
    const commit = (save) => {
      if (done) return;
      done = true;
      if (save && input.value.trim()) {
        chat.title = input.value.trim().slice(0, 80);
        saveChats();
      }
      renderHistory();
    };
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") { e.preventDefault(); commit(true); }
      else if (e.key === "Escape") { e.preventDefault(); commit(false); }
    });
    input.addEventListener("blur", () => commit(true));
    input.addEventListener("click", (e) => e.stopPropagation());
  }

  function deleteChat(chatId) {
    const wasActive = state.activeId === chatId;
    if (wasActive && state.streaming && state.abortCtrl) state.abortCtrl.abort();
    state.chats = state.chats.filter((x) => x.id !== chatId);
    saveChats();
    if (wasActive) {
      state.activeId = null;
      renderExamples();
      syncLayout();
      promptInput.focus();
    } else {
      // Keep sidebar open and active chat undisturbed when deleting another chat.
      appEl.classList.toggle("has-chats", state.chats.length > 0);
      renderHistory();
    }
  }

  function renderHistory() {
    const q = searchInput.value.trim().toLowerCase();
    const filtered = state.chats.filter((c) => !q || (c.title || "").toLowerCase().includes(q));
    historyListEl.innerHTML = "";
    if (!filtered.length) {
      historyListEl.appendChild(el("div", "history-empty", q ? "No matching chats" : "No conversations yet"));
      return;
    }

    const groups = { Today: [], Yesterday: [], Previous: [] };
    for (const c of filtered) groups[dayBucket(c.updatedAt)].push(c);

    for (const label of ["Today", "Yesterday", "Previous"]) {
      if (!groups[label].length) continue;
      historyListEl.appendChild(el("div", "history-group-label", label));
      for (const c of groups[label]) {
        const row = el("div", "history-item" + (c.id === state.activeId ? " active" : ""));
        const title = el("span", "history-title", c.title || "New chat");
        title.title = "Double-click to rename";
        title.addEventListener("dblclick", (e) => { e.stopPropagation(); beginRename(c, title); });

        const del = el("button", "history-del", "×");
        del.type = "button";
        del.title = "Delete chat";
        del.setAttribute("aria-label", "Delete chat");
        del.addEventListener("click", (e) => { e.stopPropagation(); deleteChat(c.id); });

        row.addEventListener("click", () => {
          if (state.activeId === c.id) return;
          if (state.streaming && state.abortCtrl) state.abortCtrl.abort();
          state.activeId = c.id;
          state.autoScroll = true;
          if (window.innerWidth <= 768) setSidebarOpen(false, false);
          syncLayout();
        });
        row.append(title, del);
        historyListEl.appendChild(row);
      }
    }
  }

  // ---- Markdown ----
  function formatInline(s) {
    return escapeHtml(s)
      .replace(/`([^`]+)`/g, '<code class="inline-code">$1</code>')
      .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>')
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\*([^*]+)\*/g, "<em>$1</em>");
  }

  function mdInlineBlocks(src) {
    const lines = src.split("\n");
    let html = "", listTag = "";
    const closeList = () => { if (listTag) { html += `</${listTag}>`; listTag = ""; } };
    const parseRow = (r) => r.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].trimEnd(), trimmed = line.trim();
      if (!trimmed) { closeList(); continue; }

      if (trimmed.includes("|") && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])) {
        closeList();
        html += "<table><thead><tr>" + parseRow(line).map((c) => `<th>${formatInline(c)}</th>`).join("") + "</tr></thead><tbody>";
        for (i += 2; i < lines.length && lines[i].trim() && lines[i].includes("|"); i++) {
          html += "<tr>" + parseRow(lines[i]).map((c) => `<td>${formatInline(c)}</td>`).join("") + "</tr>";
        }
        i--;
        html += "</tbody></table>";
        continue;
      }
      if (/^---+$/.test(trimmed)) { closeList(); html += "<hr/>"; continue; }
      const h = line.match(/^(#{1,4})\s+(.*)$/);
      if (h) { closeList(); html += `<h${h[1].length}>${formatInline(h[2])}</h${h[1].length}>`; continue; }
      const bq = line.match(/^>\s?(.*)$/);
      if (bq) { closeList(); html += `<blockquote>${formatInline(bq[1])}</blockquote>`; continue; }
      const li = line.match(/^([-*]|\d+\.)\s+(.*)$/);
      if (li) {
        const tag = /^\d+\.$/.test(li[1]) ? "ol" : "ul";
        if (listTag !== tag) { closeList(); html += `<${tag}>`; listTag = tag; }
        html += `<li>${formatInline(li[2])}</li>`;
        continue;
      }
      closeList();
      html += `<p>${formatInline(line)}</p>`;
    }
    closeList();
    return html;
  }

  function renderMarkdown(text) {
    const blocks = [], fenceRe = /```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```/g;
    let last = 0, m;
    while ((m = fenceRe.exec(text)) !== null) {
      if (m.index > last) blocks.push({ type: "md", text: text.slice(last, m.index) });
      blocks.push({ type: "code", lang: m[1] || "text", code: m[2].replace(/\n$/, "") });
      last = fenceRe.lastIndex;
    }
    if (last < text.length) {
      const tail = text.slice(last);
      const open = tail.match(/^([\s\S]*?)```([a-zA-Z0-9_+-]*)\n?([\s\S]*)$/);
      if (open) {
        if (open[1]) blocks.push({ type: "md", text: open[1] });
        blocks.push({ type: "code", lang: open[2] || "text", code: open[3] });
      } else {
        blocks.push({ type: "md", text: tail });
      }
    }

    const frag = document.createDocumentFragment();
    for (const blk of blocks) {
      if (blk.type === "code") {
        const wrap = el("div", "code-block");
        const head = el("div", "code-header");
        const copy = el("button", "copy-btn");
        copy.type = "button";
        copy.innerHTML = `${COPY_SVG}<span>Copy</span>`;
        copy.addEventListener("click", async () => { await copyText(blk.code); flashCopied(copy); });
        head.append(el("span", "", blk.lang), copy);
        const pre = el("pre");
        pre.appendChild(el("code", "", blk.code));
        wrap.append(head, pre);
        frag.appendChild(wrap);
      } else {
        const div = el("div");
        div.innerHTML = mdInlineBlocks(blk.text);
        frag.appendChild(div);
      }
    }
    return frag;
  }

  // ---- Messages ----
  function populateAssistantBody(container, msg, isStreaming) {
    container.innerHTML = "";
    let raw = msg.content || "", think = msg.thinking || "";
    if (!think && (raw.includes("<think>") || raw.includes("</think>"))) {
      const s = raw.includes("<think>") ? raw : "<think>" + raw;
      const open = s.indexOf("<think>"), close = s.indexOf("</think>", open + 7);
      if (close === -1) { think = s.slice(open + 7); raw = s.slice(0, open); }
      else { think = s.slice(open + 7, close); raw = (s.slice(0, open) + s.slice(close + 8)).trimStart(); }
    }
    if (think.trim()) {
      const det = el("details", "think-block");
      if (isStreaming && !raw.trim()) det.open = true;
      det.append(el("summary", "", isStreaming && !raw.trim() ? "Thinking…" : "Thought process"), el("div", "think-content", think.trim()));
      container.appendChild(det);
    }

    const toolRe = /<tool_call>([\s\S]*?)<\/tool_call>/g;
    const matches = [...raw.matchAll(toolRe)];
    const cleaned = matches.length ? raw.replace(toolRe, "").trim() : raw;
    for (const tm of matches) {
      const card = el("div", "tool-card");
      card.innerHTML = `<div class="tool-card-title">Tool Call</div>${escapeHtml(tm[1].trim())}`;
      container.appendChild(card);
    }
    if (cleaned) container.appendChild(renderMarkdown(cleaned));
    if (isStreaming) container.appendChild(el("span", "cursor-dot"));
  }

  function buildMessageActions(msg, isLast) {
    const bar = el("div", "msg-actions");
    const copyBtn = el("button", "msg-action-btn");
    copyBtn.type = "button";
    copyBtn.innerHTML = `${COPY_SVG}<span>Copy</span>`;
    copyBtn.addEventListener("click", async () => { await copyText(msg.content || ""); flashCopied(copyBtn); });
    bar.appendChild(copyBtn);
    if (isLast) {
      const regenBtn = el("button", "msg-action-btn");
      regenBtn.type = "button";
      regenBtn.innerHTML = `${REGEN_SVG}<span>Regenerate</span>`;
      regenBtn.addEventListener("click", regenerateLast);
      bar.appendChild(regenBtn);
    }
    return bar;
  }

  function renderMessages() {
    const chat = activeChat();
    chatColEl.innerHTML = "";
    if (!chat) return;
    chat.messages.forEach((m, idx) => {
      const isLast = idx === chat.messages.length - 1;
      const row = el("div", "msg-row " + m.role + (isLast ? " is-last" : ""));
      if (m.role === "user") {
        row.appendChild(el("div", "user-bubble", m.content));
      } else {
        const av = el("span", "assistant-avatar");
        av.innerHTML = AVATAR_SVG;
        const wrap = el("div", "assistant-wrap");
        const body = el("div", "assistant-body");
        const isLastStreaming = state.streaming && isLast;
        populateAssistantBody(body, m, isLastStreaming);
        wrap.appendChild(body);
        if (!isLastStreaming && (m.content || m.thinking)) wrap.appendChild(buildMessageActions(m, isLast));
        row.append(av, wrap);
      }
      chatColEl.appendChild(row);
    });
    state.autoScroll ? scrollToBottom(false) : updateScrollButton();
  }

  // ---- Streaming ----
  function updateSendEnabled() { sendBtn.disabled = state.streaming ? false : !promptInput.value.trim(); }
  function autoResize() { promptInput.style.height = "auto"; promptInput.style.height = Math.min(promptInput.scrollHeight, 180) + "px"; }

  function setStreamingUI(active) {
    state.streaming = active;
    sendBtn.title = active ? "Stop generating" : "Send";
    sendBtn.setAttribute("aria-label", active ? "Stop generating" : "Send message");
    sendIcon.innerHTML = active
      ? `<rect x="6" y="6" width="12" height="12" rx="2" fill="currentColor" stroke="none"/>`
      : `<path d="M12 19V5"/><path d="m5 12 7-7 7 7"/>`;
    updateSendEnabled();
  }

  async function streamAssistantReply(chat, assistantMsg) {
    setStreamingUI(true);
    state.autoScroll = true;
    syncLayout();
    state.abortCtrl = new AbortController();

    try {
      const resp = await fetch("/v1/chat/completions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: state.abortCtrl.signal,
        body: JSON.stringify({
          model: state.modelName,
          messages: chat.messages.slice(0, -1).map(({ role, content }) => ({ role, content })),
          temperature: state.temp,
          top_p: state.topP,
          max_tokens: state.maxTokens,
          enable_thinking: state.thinking,
          stream: true,
        }),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const reader = resp.body.getReader(), decoder = new TextDecoder();
      const lastBody = chatColEl.lastElementChild?.querySelector(".assistant-body");
      let buf = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop();
        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          const payload = line.slice(6).trim();
          if (payload === "[DONE]") break;
          const d = JSON.parse(payload).choices?.[0]?.delta || {};
          if (d.reasoning_content) assistantMsg.thinking += d.reasoning_content;
          if (d.content) assistantMsg.content += d.content;
          if (lastBody) {
            populateAssistantBody(lastBody, assistantMsg, true);
            if (state.autoScroll) chatScrollEl.scrollTop = chatScrollEl.scrollHeight;
            else updateScrollButton();
          }
        }
      }
    } catch (err) {
      if (err.name !== "AbortError") {
        assistantMsg.content += (assistantMsg.content ? "\n\n" : "") + `Error: ${err.message}`;
      }
    } finally {
      chat.updatedAt = Date.now();
      saveChats();
      setStreamingUI(false);
      renderMessages();
      renderHistory();
      promptInput.focus();
    }
  }

  async function submitMessage() {
    if (state.streaming) { state.abortCtrl?.abort(); return; }
    const text = promptInput.value.trim();
    if (!text) return;
    let chat = activeChat();
    if (!chat) {
      const wasFirst = state.chats.length === 0;
      chat = { id: "c_" + Date.now() + "_" + Math.random().toString(36).slice(2, 7), title: text.slice(0, 48), updatedAt: Date.now(), messages: [] };
      state.chats.unshift(chat);
      state.activeId = chat.id;
      if (wasFirst && window.innerWidth > 768) state.sidebarOpen = loadSidebarPref();
    }
    chat.messages.push({ role: "user", content: text });
    const assistantMsg = { role: "assistant", content: "", thinking: "" };
    chat.messages.push(assistantMsg);
    chat.updatedAt = Date.now();
    saveChats();
    promptInput.value = "";
    autoResize();
    await streamAssistantReply(chat, assistantMsg);
  }

  async function _unused_regen() {
    if (state.streaming) return;
    const chat = activeChat();
    if (!chat || chat.messages.length < 2) return;
    if (chat.messages[chat.messages.length - 1].role === "assistant") chat.messages.pop();
    const assistantMsg = { role: "assistant", content: "", thinking: "" };
    chat.messages.push(assistantMsg);
    await streamAssistantReply(chat, assistantMsg);
  }

  // ---- Events & Init ----
  promptInput.addEventListener("input", () => { autoResize(); updateSendEnabled(); });
  promptInput.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); submitMessage(); } });
  sendBtn.addEventListener("click", submitMessage);
  thinkToggleBtn.addEventListener("click", () => {
    state.thinking = !state.thinking;
    thinkToggleBtn.classList.toggle("active", state.thinking);
    thinkToggleBtn.setAttribute("aria-pressed", String(state.thinking));
  });
  modelPillBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    modelPillBtn.setAttribute("aria-expanded", String(paramsPopover.classList.toggle("open")));
  });
  document.addEventListener("click", (e) => {
    if (!paramsPopover.contains(e.target) && !modelPillBtn.contains(e.target)) {
      paramsPopover.classList.remove("open");
      modelPillBtn.setAttribute("aria-expanded", "false");
    }
  });
  tempInput.addEventListener("input", () => { state.temp = parseFloat(tempInput.value); $("tempVal").textContent = state.temp.toFixed(2); });
  toppInput.addEventListener("input", () => { state.topP = parseFloat(toppInput.value); $("toppVal").textContent = state.topP.toFixed(2); });
  maxTokInput.addEventListener("change", () => { state.maxTokens = Math.max(1, parseInt(maxTokInput.value, 10) || 512); maxTokInput.value = String(state.maxTokens); });

  ["newChatBtn", "sidebarBrand", "topbarBrand"].forEach((id) => $(id).addEventListener("click", startNewChat));
  sidebarToggleBtn.addEventListener("click", () => setSidebarOpen(!state.sidebarOpen, true));
  $("sidebarScrim").addEventListener("click", () => setSidebarOpen(false, false));
  $("searchToggleBtn").addEventListener("click", () => {
    if (searchWrap.classList.toggle("open")) searchInput.focus();
    else { searchInput.value = ""; renderHistory(); }
  });
  searchInput.addEventListener("input", renderHistory);
  chatScrollEl.addEventListener("scroll", () => { state.autoScroll = isNearBottom(); updateScrollButton(); });
  scrollBottomBtn.addEventListener("click", () => scrollToBottom(true));

  document.addEventListener("keydown", (e) => {
    const mod = e.metaKey || e.ctrlKey;
    if (mod && e.key.toLowerCase() === "k") { e.preventDefault(); startNewChat(); }
    else if (mod && (e.key.toLowerCase() === "b" || e.key === "\\")) { e.preventDefault(); setSidebarOpen(!state.sidebarOpen, true); }
    else if (e.key === "Escape") {
      if (paramsPopover.classList.contains("open")) { paramsPopover.classList.remove("open"); modelPillBtn.setAttribute("aria-expanded", "false"); }
      else if (searchWrap.classList.contains("open")) { searchWrap.classList.remove("open"); searchInput.value = ""; renderHistory(); }
      else if (state.streaming) state.abortCtrl?.abort();
    }
  });

  (async function init() {
    try {
      const h = await (await fetch("/health")).json();
      if (h.model) {
        state.modelName = h.model;
        document.title = h.model;
        $("modelPillText").textContent = h.model;
        document.querySelectorAll(".brand-name").forEach((n) => { n.textContent = h.model; });
      }
    } catch {}
    renderExamples();
    syncLayout();
    promptInput.focus();
  })();
})();
