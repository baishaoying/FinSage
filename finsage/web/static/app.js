/* FinSage 前端：原生 JS，无构建依赖。对话（SSE 流式 + 引用 + Agent 轨迹）、评测看板、运维指标。 */
(function () {
  "use strict";

  const $ = (sel, root) => (root || document).querySelector(sel);
  const el = (tag, cls, html) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (html !== undefined) n.innerHTML = html;
    return n;
  };
  const esc = (s) => String(s == null ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
  const pct = (v) => (v == null || isNaN(v)) ? "—" : (Number(v) * 100).toFixed(1) + "%";
  const num = (v, d) => (v == null || isNaN(v)) ? "—" : Number(v).toFixed(d == null ? 1 : d);

  const state = {
    sessionId: newSessionId(),
    apiKey: localStorage.getItem("finsage_api_key") || "",
    health: null,
    busy: false,
  };

  function newSessionId() {
    return "s-" + Math.random().toString(36).slice(2, 10) + Date.now().toString(36).slice(-4);
  }

  // ---------- 网络 ----------
  function headers(extra) {
    const h = Object.assign({ "Content-Type": "application/json" }, extra || {});
    if (state.apiKey) h["X-API-Key"] = state.apiKey;
    return h;
  }

  async function api(path, opts) {
    const res = await fetch(path, Object.assign({ headers: headers() }, opts || {}));
    if (res.status === 401) {
      showKeyInput(true);
      throw new Error("需要 API Key：请在右上角输入 FINSAGE_API_KEY");
    }
    if (!res.ok) {
      let detail = res.statusText;
      try { detail = (await res.json()).detail || detail; } catch (e) { /* ignore */ }
      throw new Error(detail);
    }
    return res.json();
  }

  function showKeyInput(show) {
    const input = $("#api-key");
    input.classList.toggle("hidden", !show);
    if (show) input.focus();
  }

  // ---------- 顶栏 / 健康检查 ----------
  async function loadHealth() {
    const pill = $("#health-pill");
    try {
      const h = await fetch("/health").then((r) => r.json());
      state.health = h;
      pill.textContent = `v${h.version} · ${h.documents} 份文档 · ${h.chunks} 切片`;
      pill.className = "pill " + (h.status === "ok" ? "ok" : "warn");
      pill.title = `LLM: ${h.llm_enabled ? "已启用" : "未启用"} | 鉴权: ${h.auth_required ? "开启" : "关闭"} | 会话存储: ${h.session_store}`;
      if (h.auth_required && !state.apiKey) showKeyInput(true);
      const info = $("#corpus-info");
      info.innerHTML = "";
      const rows = [
        ["版本", h.version], ["文档", h.documents], ["公司", h.companies], ["切片", h.chunks],
        ["LLM", h.llm_enabled ? "已启用" : "未启用（抽取式）"], ["会话存储", h.session_store === "sqlite" ? "SQLite" : "内存"],
      ];
      rows.forEach(([k, v]) => {
        info.appendChild(el("span", "k", esc(k)));
        info.appendChild(el("span", "v", esc(v)));
      });
      const agentBox = $("#opt-agent");
      if (!h.agent_available) {
        agentBox.checked = false;
        agentBox.disabled = true;
        $("#agent-hint").textContent = "未启用 LLM，Agent 模式不可用；当前为确定性抽取式流式问答。可在右上角「LLM 设置」中启用。";
      } else {
        agentBox.disabled = false;
        $("#agent-hint").textContent = "未开启：抽取式 / LLM 流式直答；开启：Agent 工具调用（多轮 + 并行）。";
      }
    } catch (e) {
      pill.textContent = "服务不可用";
      pill.className = "pill err";
    }
  }

  // ---------- LLM 设置弹窗 ----------
  function llmMsg(text, cls) {
    const box = $("#llm-msg");
    box.textContent = text || "";
    box.className = "modal-msg" + (cls ? " " + cls : "");
  }

  function renderLlmForm(cfg) {
    $("#llm-enabled").checked = !!cfg.enabled;
    $("#llm-base-url").value = cfg.base_url || "";
    $("#llm-model").value = cfg.model || "";
    const keyInput = $("#llm-api-key");
    keyInput.value = "";
    keyInput.placeholder = cfg.configured
      ? "已保存 " + (cfg.api_key_masked || "****") + "，留空表示不修改"
      : "sk-...";
    $("#llm-key-hint").textContent = cfg.configured
      ? "已配置：" + (cfg.api_key_masked || "****") + "（出于安全不回显明文）"
      : "未配置。填写并保存后才会真正调用 LLM。";
    const pkg = $("#llm-pkg-hint");
    const miss = [];
    if (cfg.llm_package === false) miss.push("openai");
    if (cfg.agent_package === false) miss.push("langgraph");
    pkg.className = "hint" + (miss.length ? " warn" : "");
    pkg.textContent = miss.length
      ? "当前环境缺少依赖：" + miss.join(" / ") + "，启用后无法调用 LLM，请执行 pip install -e \".[llm]\" 后重启服务。"
      : "";
  }

  async function openLlmSettings() {
    $("#llm-modal").classList.remove("hidden");
    llmMsg("");
    renderLlmForm({ enabled: false, configured: false, base_url: "", model: "", llm_package: true, agent_package: true });
    try {
      const cfg = await api("/api/settings/llm");
      renderLlmForm(cfg);
      $("#llm-api-key").focus();
    } catch (e) {
      llmMsg("读取设置失败：" + (e.message || e), "err");
    }
  }

  function closeLlmSettings() {
    $("#llm-modal").classList.add("hidden");
  }

  async function saveLlmSettings(ev) {
    if (ev) ev.preventDefault();
    const key = $("#llm-api-key").value.trim();
    const payload = {
      enabled: $("#llm-enabled").checked,
      api_key: key || null,
      base_url: $("#llm-base-url").value.trim(),
      model: $("#llm-model").value.trim(),
    };
    const btn = $("#btn-llm-save");
    btn.disabled = true;
    llmMsg("正在保存并应用…");
    try {
      const cfg = await api("/api/settings/llm", { method: "POST", body: JSON.stringify(payload) });
      renderLlmForm(cfg);
      await loadHealth();
      if (cfg.enabled && !cfg.active) {
        llmMsg("已保存，但 LLM 未生效（缺少依赖或索引不可用），请查看上方提示。", "err");
      } else {
        llmMsg(cfg.enabled ? "已保存并启用 LLM。" : "已保存，LLM 已关闭，当前为抽取式问答。", "ok");
        setTimeout(closeLlmSettings, 600);
      }
    } catch (e) {
      llmMsg("保存失败：" + (e.message || e), "err");
    } finally {
      btn.disabled = false;
    }
  }

  async function clearLlmKey() {
    if (!window.confirm("确定清除已保存的 LLM API Key 吗？清除后 LLM 将被关闭。")) return;
    try {
      const cfg = await api("/api/settings/llm", { method: "POST", body: JSON.stringify({ enabled: false, clear_api_key: true }) });
      renderLlmForm(cfg);
      await loadHealth();
      llmMsg("已清除 API Key 并关闭 LLM。", "ok");
    } catch (e) {
      llmMsg("清除失败：" + (e.message || e), "err");
    }
  }

  // ---------- 视图切换 ----------
  function switchView(name) {
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.view === name));
    document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === "view-" + name));
    if (name === "evals") loadEvals();
    if (name === "ops") loadOps();
  }

  // ---------- 对话 ----------
  const EXAMPLES = [
    "贵州茅台2025年营业收入是多少？",
    "美的集团2025年归属于上市公司股东的净利润同比增长率是多少？",
    "招商银行2024年归母净利润占营业收入的比例是多少？",
    "宁德时代2021年到2025年营业收入的复合增长率是多少？",
    "2023年贵州茅台和五粮液的营业收入哪家更高？",
    "比亚迪2024年的研发费用是多少？",
  ];

  function renderExamples() {
    const box = $("#examples");
    box.innerHTML = "";
    EXAMPLES.forEach((q) => {
      const b = el("button", "example", esc(q));
      b.type = "button";
      b.addEventListener("click", () => { $("#question").value = q; sendQuestion(q); });
      box.appendChild(b);
    });
  }

  function scrollBottom() {
    const m = $("#messages");
    m.scrollTop = m.scrollHeight;
  }

  function addUserMessage(text) {
    const wrap = el("div", "msg user");
    wrap.appendChild(el("div", "bubble", esc(text)));
    $("#messages").appendChild(wrap);
    scrollBottom();
  }

  function addAssistantShell(agent) {
    const wrap = el("div", "msg assistant");
    const meta = el("div", "meta-row");
    const badge = el("span", "badge", agent ? "Agent 运行中…" : "检索中…");
    meta.appendChild(badge);
    const status = el("span", "resolved", "");
    meta.appendChild(status);
    const bubble = el("div", "bubble", "");
    const traceBox = el("div", "hidden");
    const cits = el("div", "citations");
    const calcs = el("div", "calc-list");
    wrap.appendChild(meta);
    wrap.appendChild(bubble);
    wrap.appendChild(traceBox);
    wrap.appendChild(cits);
    wrap.appendChild(calcs);
    $("#messages").appendChild(wrap);
    scrollBottom();
    return { wrap, badge, status, bubble, traceBox, cits, calcs };
  }

  function formatAnswer(text) {
    // 极简 Markdown：加粗、行内代码、保留换行
    let s = esc(text || "");
    s = s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
    s = s.replace(/\[来源(\d+)\]/g, '<span class="tag">来源$1</span>');
    return s;
  }

  function renderCitations(box, citations) {
    box.innerHTML = "";
    (citations || []).forEach((c, i) => {
      const loc = [];
      if (c.page != null) loc.push("第 " + c.page + " 页");
      if (c.table_name) loc.push(c.table_name);
      if (c.row != null) loc.push("第 " + c.row + " 行");
      if (c.col) loc.push("列：" + c.col);
      const card = el("div", "cit");
      card.appendChild(el("div", "idx", String(i + 1)));
      const body = el("div");
      body.appendChild(el("div", "src", esc(c.source || "未知来源")));
      body.appendChild(el("div", "loc", esc(loc.join(" · "))));
      if (c.snippet) body.appendChild(el("div", "snip", esc(String(c.snippet).slice(0, 160))));
      card.appendChild(body);
      box.appendChild(card);
    });
  }

  function ensureTraceBox(shell) {
    if (!shell.traceBox.firstChild) {
      shell.traceBox.className = "trace-wrap";
      const det = el("details", "trace");
      det.open = true;
      det.appendChild(el("summary", "", "Agent 工具调用轨迹"));
      shell.traceBox.appendChild(det);
    }
    return shell.traceBox.firstChild;
  }

  function appendTrace(shell, ev) {
    const det = ensureTraceBox(shell);
    const item = el("div", "trace-item");
    const left = el("div", "trace-tool", esc(ev.tool || ""));
    const right = el("div");
    const args = ev.arguments ? JSON.stringify(ev.arguments) : "";
    const flags = [];
    if (ev.cached) flags.push("缓存命中");
    if (ev.duplicate) flags.push("重复调用");
    right.appendChild(el("div", "trace-args", esc(`第 ${ev.round || 1} 轮 · ${args}${flags.length ? " · " + flags.join("/") : ""}`)));
    right.appendChild(el("div", "trace-sum", esc(ev.summary || "")));
    item.appendChild(left);
    item.appendChild(right);
    det.appendChild(item);
    scrollBottom();
  }

  async function sendQuestion(question) {
    question = (question || "").trim();
    if (!question || state.busy) return;
    state.busy = true;
    $("#btn-send").disabled = true;
    $("#welcome") && $("#welcome").remove();
    addUserMessage(question);
    const agent = $("#opt-agent").checked;
    const shell = addAssistantShell(agent);
    let text = "";
    let citations = [];
    let calculations = [];
    let finalMode = null;
    let agentStats = null;

    try {
      const res = await fetch("/query", {
        method: "POST",
        headers: headers(),
        body: JSON.stringify({ question, stream: true, session_id: state.sessionId, agent }),
      });
      if (res.status === 401) {
        showKeyInput(true);
        throw new Error("需要 API Key：请在右上角输入 FINSAGE_API_KEY");
      }
      if (!res.ok || !res.body) {
        let detail = res.statusText;
        try { detail = (await res.json()).detail || detail; } catch (e) { /* ignore */ }
        throw new Error(detail);
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buf = "";
      const handleLine = (line) => {
        if (!line.startsWith("data: ")) return;
        const payload = line.slice(6);
        if (payload === "[DONE]") return;
        let ev;
        try { ev = JSON.parse(payload); } catch (e) { return; }
        if (ev.type === "status") {
          const stageText = { retrieve: "检索中…", generate: "生成中…", agent: "Agent 规划 / 调用工具…" }[ev.stage] || "处理中…";
          shell.status.textContent = stageText + (ev.source ? " · " + ev.source : "");
        } else if (ev.type === "tool") {
          appendTrace(shell, ev);
        } else if (ev.type === "token") {
          text += ev.text || "";
          shell.bubble.innerHTML = formatAnswer(text);
          scrollBottom();
        } else if (ev.type === "replace") {
          text = ev.text || "";
          shell.bubble.innerHTML = formatAnswer(text);
        } else if (ev.type === "citations") {
          citations = ev.citations || [];
          calculations = ev.calculations || [];
        } else if (ev.type === "done") {
          text = ev.text != null ? ev.text : text;
          citations = ev.citations || citations;
          calculations = ev.calculations || calculations;
          finalMode = ev.mode || "extractive";
          agentStats = ev.agent_stats || null;
        } else if (ev.type === "error") {
          shell.badge.className = "badge err";
          shell.badge.textContent = "出错";
          shell.bubble.textContent = "请求失败：" + (ev.message || "未知错误");
        }
      };
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop();
        lines.forEach((ln) => handleLine(ln.trim()));
      }
      if (buf.trim()) handleLine(buf.trim());
    } catch (e) {
      shell.badge.className = "badge err";
      shell.badge.textContent = "出错";
      shell.bubble.textContent = "请求失败：" + (e.message || e);
    } finally {
      // 收尾渲染
      if (finalMode) {
        const modeLabel = { extractive: "抽取式", llm: "LLM", abstain: "拒答", agent: "Agent" }[finalMode] || finalMode;
        shell.badge.className = "badge mode-" + finalMode;
        shell.badge.textContent = agent && agentStats ? "Agent" : modeLabel;
        shell.wrap.classList.toggle("abstain", finalMode === "abstain");
        shell.bubble.innerHTML = formatAnswer(text);
        const parts = [];
        if (agent && agentStats) {
          parts.push(`工具调用 ${agentStats.tool_calls} 次 · ${agentStats.rounds} 轮`);
          if (agentStats.cache_hits) parts.push(`缓存命中 ${agentStats.cache_hits}`);
        }
        parts.push("会话 " + state.sessionId);
        shell.status.textContent = parts.join(" · ");
      }
      renderCitations(shell.cits, citations);
      shell.calcs.innerHTML = "";
      (calculations || []).forEach((c) => shell.calcs.appendChild(el("div", "", "计算：" + esc(c))));
      scrollBottom();
      state.busy = false;
      $("#btn-send").disabled = false;
      $("#question").focus();
    }
  }

  function resetSession() {
    state.sessionId = newSessionId();
    $("#session-id").textContent = state.sessionId;
  }

  // ---------- 评测看板 ----------
  function barRow(label, value, warn) {
    const row = el("div", "bar-row");
    row.appendChild(el("div", "", esc(label)));
    const track = el("div", "bar-track");
    const fill = el("div", "bar-fill" + (warn ? " warn" : ""));
    fill.style.width = Math.max(0, Math.min(100, (Number(value) || 0) * 100)) + "%";
    track.appendChild(fill);
    row.appendChild(track);
    row.appendChild(el("div", "bar-val", pct(value)));
    return row;
  }

  function renderReportCard(r) {
    const card = el("div", "report");
    const pipeline = { agent: "Agentic RAG", llm: "LLM", extractive: "抽取式" }[r.pipeline] || r.pipeline || "—";
    card.appendChild(el("h3", "", esc(`${r.dataset || r.file} · ${pipeline}`)));
    card.appendChild(el("div", "file", esc(r.file + (r.runs ? ` · ${r.runs} 次重复` : "") + (r.total ? ` · ${r.total} 题` : ""))));

    const metrics = el("div", "report-metrics");
    const addM = (label, value) => {
      const m = el("div", "m");
      m.appendChild(el("div", "label", esc(label)));
      m.appendChild(el("div", "value", esc(value)));
      metrics.appendChild(m);
    };
    if (r.kind === "repeat") {
      addM("平均准确率", `${pct(r.overall_accuracy)} ± ${pct(r.std_accuracy)}`);
    } else {
      addM("总准确率", pct(r.overall_accuracy));
      if (r.answer_accuracy != null) addM("可回答题", pct(r.answer_accuracy));
    }
    addM("页/表级引用", pct(r.citation_accuracy));
    addM("单元格级引用", pct(r.citation_cell_accuracy));
    if (r.latency_ms && r.latency_ms.mean != null) addM("平均耗时", num(r.latency_ms.mean / 1000, 2) + "s");
    if (r.llm_usage && r.llm_usage.total_tokens) addM("tokens", Number(r.llm_usage.total_tokens).toLocaleString());
    card.appendChild(metrics);

    const bars = el("div", "bars");
    const cats = r.accuracy_by_category || {};
    const catName = { numeric: "查表 numeric", calc: "计算 calc", factual: "事实 factual", compare: "对比 compare", unanswerable: "拒答 unanswerable" };
    Object.keys(cats).forEach((k) => bars.appendChild(barRow(catName[k] || k, cats[k], cats[k] < 0.8)));
    card.appendChild(bars);

    if (r.agent_stats && r.agent_stats.total_tool_calls != null) {
      const a = r.agent_stats;
      const tools = Object.entries(a.tools || {}).map(([k, v]) => `${k}×${v}`).join("，") || "无";
      card.appendChild(el("div", "muted", esc(
        `Agent：工具调用 ${a.total_tool_calls} 次（${tools}）；多轮题 ${a.multi_round_questions}；并行轮 ${a.parallel_rounds}；平均 ${a.avg_rounds} 轮/题；缓存命中 ${a.cache_hits || 0}`
      )));
    }

    if (r.wrong_samples && r.wrong_samples.length) {
      const det = el("details", "wrong");
      det.appendChild(el("summary", "", `错误样例（前 ${r.wrong_samples.length} 条）`));
      r.wrong_samples.forEach((w) => {
        const it = el("div", "wrong-item");
        it.appendChild(el("div", "q", esc(`[${w.id || ""} · ${w.category || ""}] ${w.question || ""}`)));
        it.appendChild(el("div", "g", "标准：" + esc(w.gold || "")));
        it.appendChild(el("div", "p", "预测：" + esc(String(w.pred || "").replace(/\n/g, " ").slice(0, 220))));
        det.appendChild(it);
      });
      card.appendChild(det);
    }
    return card;
  }

  function renderVerification(v) {
    const card = el("div", "report");
    card.appendChild(el("h3", "", "评测集自洽性交叉校验（独立抽取路径）"));
    card.appendChild(el("div", "file", esc(`${v.dataset || ""} · ${v.total || 0} 题`)));
    const metrics = el("div", "report-metrics");
    const addM = (label, value) => {
      const m = el("div", "m");
      m.appendChild(el("div", "label", esc(label)));
      m.appendChild(el("div", "value", esc(value)));
      metrics.appendChild(m);
    };
    addM("一致率", pct(v.consistency));
    addM("一致题数", `${v.ok || 0} / ${v.total || 0}`);
    Object.entries(v.status_counts || {}).forEach(([k, n]) => addM(k, String(n)));
    card.appendChild(metrics);
    const bars = el("div", "bars");
    Object.entries(v.by_category || {}).forEach(([cat, d]) => {
      const ok = d.ok || 0;
      const total = Object.values(d).reduce((a, b) => a + b, 0) || 1;
      bars.appendChild(barRow(cat, ok / total, ok / total < 0.8));
    });
    card.appendChild(bars);
    if (v.samples && v.samples.length) {
      const det = el("details", "wrong");
      det.appendChild(el("summary", "", `不一致样例（前 ${v.samples.length} 条）`));
      v.samples.forEach((m) => {
        const it = el("div", "wrong-item");
        it.appendChild(el("div", "q", esc(`[${m.id || ""} · ${m.status || ""}] ${m.question || ""}`)));
        it.appendChild(el("div", "p", esc(m.detail || "")));
        det.appendChild(it);
      });
      card.appendChild(det);
    }
    return card;
  }

  async function loadEvals() {
    const body = $("#evals-body");
    body.innerHTML = '<div class="empty">加载中…</div>';
    try {
      const data = await api("/api/evals");
      body.innerHTML = "";
      const reports = data.reports || [];
      if (reports.length) {
        body.appendChild(el("h3", "", `评测报告（${reports.length}）`));
        const grid = el("div", "grid cols-2");
        reports.forEach((r) => grid.appendChild(renderReportCard(r)));
        body.appendChild(grid);
      }
      if (data.verification) {
        body.appendChild(el("h3", "", "自洽性校验"));
        body.appendChild(renderVerification(data.verification));
      }
      if ((data.datasets || []).length) {
        body.appendChild(el("h3", "", "数据集"));
        const wrap = el("div", "card scroll-x");
        const tbl = el("table", "tbl");
        tbl.innerHTML = "<thead><tr><th>文件</th><th>名称</th><th class='num'>题数</th><th>类别分布</th></tr></thead>";
        const tb = el("tbody");
        data.datasets.forEach((d) => {
          const tr = el("tr");
          tr.appendChild(el("td", "", esc(d.file)));
          tr.appendChild(el("td", "", esc(d.name)));
          tr.appendChild(el("td", "num", String(d.total)));
          tr.appendChild(el("td", "", esc(Object.entries(d.by_category || {}).map(([k, v]) => `${k} ${v}`).join(" · "))));
          tb.appendChild(tr);
        });
        tbl.appendChild(tb);
        wrap.appendChild(tbl);
        body.appendChild(wrap);
      }
      if (!body.firstChild) body.innerHTML = '<div class="empty">eval/ 目录下暂无评测报告</div>';
    } catch (e) {
      body.innerHTML = `<div class="empty">加载失败：${esc(e.message || e)}</div>`;
    }
  }

  // ---------- 运维指标 ----------
  function statCard(label, value, sub) {
    const c = el("div", "stat");
    c.appendChild(el("div", "label", esc(label)));
    c.appendChild(el("div", "value", esc(String(value))));
    if (sub) c.appendChild(el("div", "sub", esc(sub)));
    return c;
  }

  async function loadOps() {
    const body = $("#ops-body");
    body.innerHTML = '<div class="empty">加载中…</div>';
    try {
      const health = await fetch("/health").then((r) => r.json());
      const m = await api("/metrics");
      body.innerHTML = "";
      const g = el("div", "grid cols-4");
      g.appendChild(statCard("运行时长", num(m.uptime_s || health.uptime_s, 0) + "s"));
      g.appendChild(statCard("文档 / 切片", `${health.documents} / ${health.chunks}`));
      g.appendChild(statCard("公司数", health.companies));
      g.appendChild(statCard("会话数", health.sessions, "存储：" + (health.session_store === "sqlite" ? "SQLite" : "内存 LRU")));
      g.appendChild(statCard("LLM", health.llm_enabled ? "已启用" : "未启用", "Agent " + (health.agent_available ? "可用" : "不可用")));
      g.appendChild(statCard("鉴权", health.auth_required ? "开启" : "关闭", "FINSAGE_API_KEY"));
      g.appendChild(statCard("索引", health.index_exists ? "已加载" : "未找到", health.index_path));
      g.appendChild(statCard("请求总数", (m.counters || {}).http_requests_total || 0));
      body.appendChild(g);

      const counters = m.counters || {};
      const ccard = el("div", "card scroll-x");
      ccard.appendChild(el("div", "card-title", "计数器"));
      const ct = el("table", "tbl");
      ct.innerHTML = "<thead><tr><th>指标</th><th class='num'>值</th></tr></thead>";
      const ctb = el("tbody");
      Object.entries(counters).forEach(([k, v]) => {
        const tr = el("tr");
        tr.appendChild(el("td", "", esc(k)));
        tr.appendChild(el("td", "num", Number(v).toLocaleString()));
        ctb.appendChild(tr);
      });
      ct.appendChild(ctb);
      ccard.appendChild(ct);
      body.appendChild(ccard);

      const hists = m.histograms || {};
      const hcard = el("div", "card scroll-x");
      hcard.appendChild(el("div", "card-title", "延迟 / 召回分数分布"));
      const ht = el("table", "tbl");
      ht.innerHTML = "<thead><tr><th>指标</th><th class='num'>样本</th><th class='num'>均值</th><th class='num'>p50</th><th class='num'>p95</th><th class='num'>p99</th><th class='num'>最大</th></tr></thead>";
      const htb = el("tbody");
      Object.entries(hists).forEach(([k, h]) => {
        const tr = el("tr");
        tr.appendChild(el("td", "", esc(k)));
        [h.count, h.mean, h.p50, h.p95, h.p99, h.max].forEach((v, i) => {
          tr.appendChild(el("td", "num", i === 0 ? String(v) : num(v, 2)));
        });
        htb.appendChild(tr);
      });
      ht.appendChild(htb);
      hcard.appendChild(ht);
      body.appendChild(hcard);
    } catch (e) {
      body.innerHTML = `<div class="empty">加载失败：${esc(e.message || e)}</div>`;
    }
  }

  // ---------- 启动 ----------
  function init() {
    $("#session-id").textContent = state.sessionId;
    renderExamples();
    loadHealth();
    if (state.apiKey) $("#api-key").value = state.apiKey;
    $("#api-key").addEventListener("change", (e) => {
      state.apiKey = e.target.value.trim();
      localStorage.setItem("finsage_api_key", state.apiKey);
      loadHealth();
    });
    document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => switchView(t.dataset.view)));
    $("#composer").addEventListener("submit", (e) => {
      e.preventDefault();
      const q = $("#question").value;
      $("#question").value = "";
      sendQuestion(q);
    });
    $("#question").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        $("#composer").requestSubmit();
      }
    });
    $("#btn-new-session").addEventListener("click", () => {
      resetSession();
      $("#messages").innerHTML = "";
      const w = el("div", "welcome");
      w.id = "welcome";
      w.appendChild(el("h2", "", "新会话已开始"));
      w.appendChild(el("p", "", "继续提问吧。多轮追问可以省略公司名或指标，例如「那2024年呢？」「同比增长率呢？」"));
      $("#messages").appendChild(w);
    });
    $("#btn-clear-chat").addEventListener("click", () => { $("#messages").innerHTML = ""; });
    $("#btn-refresh-evals").addEventListener("click", loadEvals);
    $("#btn-refresh-ops").addEventListener("click", loadOps);

    // LLM 设置弹窗
    $("#btn-llm-settings").addEventListener("click", openLlmSettings);
    $("#btn-llm-close").addEventListener("click", closeLlmSettings);
    $("#btn-llm-cancel").addEventListener("click", closeLlmSettings);
    $("#btn-llm-clear").addEventListener("click", clearLlmKey);
    $("#llm-form").addEventListener("submit", saveLlmSettings);
    $("#llm-modal").addEventListener("click", (e) => { if (e.target === $("#llm-modal")) closeLlmSettings(); });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !$("#llm-modal").classList.contains("hidden")) closeLlmSettings();
    });

    // 分享 / 演示直达：/?view=evals|ops 打开对应视图；/?q=问题 自动发送（便于截图与演示链接）
    const params = new URLSearchParams(location.search);
    const view = params.get("view");
    if (view && ["chat", "evals", "ops"].indexOf(view) >= 0) switchView(view);
    if (params.get("settings") === "llm") openLlmSettings();
    const q = params.get("q");
    if (q) setTimeout(() => { $("#question").value = q; sendQuestion(q); }, 250);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
