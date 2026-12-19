/* HybridPath-KGQA front-end (vanilla JS + inline SVG, no external deps) */
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const state = { hop: "auto", examples: [], metrics: null, lastResult: null };

/* ------------------------------------------------------------------ helpers */
function relShort(r) {
  return { directed_by: "directed_by", starred_actors: "starred_actors", written_by: "written_by", has_genre: "has_genre", in_language: "in_language", release_year: "release_year", has_tags: "has_tags", has_imdb_rating: "has_imdb_rating", has_imdb_votes: "has_imdb_votes" }[r] || r;
}
function pathChips(seq) {
  return seq.map((r, i) => `${i ? '<span class="path-arrow">→</span>' : ""}<span class="rel-chip">${esc(relShort(r))}</span>`).join("");
}
function typeColor(t) {
  return { movie: "#eef2ff", person: "#fef3c7", genre: "#dcfce7", language: "#cffafe", year: "#fce7f3", tag: "#f1f5f9", rating: "#ede9fe", votes: "#ede9fe" }[t] || "#f1f5f9";
}
function truncate(s, n = 16) { return s.length > n ? s.slice(0, n - 1) + "…" : s; }

/* -------------------------------------------------------------------- init */
async function init() {
  try {
    const h = await fetch("/api/health").then((r) => r.json());
    if (h.status === "ok") {
      $("statusPill").textContent = `系统就绪 · ${h.kb.triples.toLocaleString()} 三元组`;
      $("kbPill").textContent = `${h.kb.entities.toLocaleString()} 实体 / ${h.kb.relations} 关系`;
      $("footTriples").textContent = h.kb.triples.toLocaleString();
      $("footEntities").textContent = h.kb.entities.toLocaleString();
    } else {
      $("statusPill").textContent = "系统异常";
    }
  } catch (e) { $("statusPill").textContent = "后端未连接"; }
  try {
    state.examples = await fetch("/api/examples").then((r) => r.json());
    $("exampleChips").innerHTML = state.examples.map((ex, i) =>
      `<button class="chip" data-i="${i}" title="${esc(ex.question)}"><small>${esc(ex.tag)}</small>${esc(truncate(ex.question, 78))}</button>`).join("");
    document.querySelectorAll(".chip").forEach((b) => b.addEventListener("click", () => {
      const ex = state.examples[+b.dataset.i];
      $("questionInput").value = ex.question;
      setHop(String(ex.hop)); state.hop = String(ex.hop);
      runQuery();
    }));
  } catch (e) { console.warn(e); }
  loadMetrics();
}
function setHop(h) {
  state.hop = h;
  document.querySelectorAll("#hopSeg button").forEach((b) => b.classList.toggle("active", b.dataset.hop === h));
}
document.querySelectorAll("#hopSeg button").forEach((b) => b.addEventListener("click", () => setHop(b.dataset.hop)));
$("runBtn").addEventListener("click", () => runQuery());
$("questionInput").addEventListener("keydown", (e) => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") runQuery(); });
document.querySelectorAll(".chip").forEach(() => {});

/* ------------------------------------------------------------------ query */
async function runQuery() {
  const q = $("questionInput").value.trim();
  if (!q) { $("questionInput").focus(); return; }
  $("loading").classList.remove("hidden");
  $("resultArea").classList.add("hidden");
  $("runBtn").disabled = true;
  $("loadingText").textContent = $("llmToggle").checked ? "正在调用本地大模型进行语义规划，并执行混合路径搜索…" : "正在执行混合路径搜索与特征校准…";
  try {
    const body = {
      question: q, hop: state.hop === "auto" ? "auto" : parseInt(state.hop, 10),
      method: $("methodSel").value, use_llm: $("llmToggle").checked,
      scoring: "ranker", use_calibration: $("calToggle").checked,
    };
    const res = await fetch("/api/query", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).then((r) => r.json());
    state.lastResult = res;
    renderResult(res);
    $("resultArea").classList.remove("hidden");
    $("resultArea").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (e) {
    alert("查询失败：" + e.message);
  } finally {
    $("loading").classList.add("hidden");
    $("runBtn").disabled = false;
  }
}

function renderResult(res) {
  if (res.error && !res.pred_seq) {
    $("answerPanel").innerHTML = `<div class="panel-title"><span class="dot dot-rose"></span>推理失败</div><p style="color:#be123c;margin-top:10px">${esc(res.error)}</p>`;
    return;
  }
  const abst = !!res.abstained;
  $("entityChip").textContent = res.entity || "—";
  $("hopBadge").textContent = `${res.hop} 跳`;
  $("typeBadge").textContent = res.answer_type || "—";
  $("predPath").innerHTML = pathChips(res.pred_seq || []);
  $("abstainBanner").classList.toggle("hidden", !abst);
  if (abst) $("abstainSub").textContent = `校准置信度 ${(res.confidence * 100).toFixed(1)}% 低于拒答阈值 ${(res.threshold * 100).toFixed(0)}%，系统拒绝输出无充分证据的答案。`;
  const answers = res.answers || [];
  $("answerCount").textContent = answers.length;
  $("answerList").innerHTML = answers.length
    ? answers.map((a) => `<span class="answer-entity ${abst ? "muted" : ""}">${esc(a)}</span>`).join("")
    : `<span class="answer-entity muted">未找到可执行路径</span>`;
  const t = res.timing_ms || {};
  $("timingStats").innerHTML = [["嵌入", t.embed_ms], ["LLM", t.llm_ms], ["搜索", t.search_ms], ["校准", t.score_ms], ["总计", t.total]]
    .map(([k, v]) => `<span class="mini-stat">${k} ${v ?? 0} ms</span>`).join("");
  drawConfRing(res.confidence, abst);
  $("confRaw").textContent = `原始分 ${(res.confidence_raw * 100).toFixed(1)}% · 阈值 ${(res.threshold * 100).toFixed(0)}%`;
  renderGraph(res.graph || { nodes: [], edges: [] });
  renderSearch(res);
  renderCandidates(res);
}

function drawConfRing(conf, abst) {
  const r = 48, c = 2 * Math.PI * r, p = Math.max(0, Math.min(1, conf || 0));
  const color = abst ? "#d97706" : "#0f766e";
  $("confRing").innerHTML = `
    <circle cx="60" cy="60" r="${r}" fill="none" stroke="#ece9e1" stroke-width="9"/>
    <circle cx="60" cy="60" r="${r}" fill="none" stroke="${color}" stroke-width="9" stroke-linecap="round"
      stroke-dasharray="${(c * p).toFixed(1)} ${c.toFixed(1)}" transform="rotate(-90 60 60)"/>
    <text x="60" y="58" text-anchor="middle" class="num" font-size="24" fill="${color}">${(p * 100).toFixed(0)}%</text>
    <text x="60" y="76" text-anchor="middle" font-size="10" fill="#8a94a3">${abst ? "已拒答" : "calibrated"}</text>`;
}

/* --------------------------------------------------------------- graph */
function renderGraph(graph) {
  const nodes = graph.nodes || [], edges = graph.edges || [];
  const w = 640;
  if (!nodes.length) { $("graphWrap").innerHTML = `<div class="empty-hint">暂无可视化证据子图</div>`; return; }
  const layers = [...new Set(nodes.map((n) => n.layer))].sort((a, b) => a - b);
  const maxLayer = Math.max(...layers);
  const byLayer = {}; layers.forEach((l) => byLayer[l] = nodes.filter((n) => n.layer === l));
  const maxN = Math.max(...layers.map((l) => byLayer[l].length));
  const h = Math.max(250, Math.min(420, maxN * 36 + 54));
  const xOf = (l) => maxLayer === 0 ? w / 2 : 104 + l * ((w - 208) / maxLayer);
  const pos = {};
  layers.forEach((l) => {
    const arr = byLayer[l], n = arr.length, gap = Math.min(34, (h - 40) / Math.max(n, 1));
    arr.forEach((nd, i) => { pos[nd.id] = { x: xOf(l), y: h / 2 + (i - (n - 1) / 2) * gap }; });
  });
  const nodeW = (label) => Math.max(66, Math.min(188, label.length * 7.2 + 24));
  let svg = `<svg viewBox="0 0 ${w} ${h}" xmlns="http://www.w3.org/2000/svg">`;
  edges.forEach((e, idx) => {
    const a = pos[e.source], b = pos[e.target]; if (!a || !b) return;
    const x1 = a.x + nodeW(e.source) / 2, x2 = b.x - nodeW(e.target) / 2;
    const mx = (x1 + x2) / 2;
    svg += `<path d="M${x1} ${a.y} C ${mx} ${a.y}, ${mx} ${b.y}, ${x2} ${b.y}" fill="none" stroke="#cbd5e1" stroke-width="1.4" opacity=".9"/>
      <text x="${mx}" y="${(a.y + b.y) / 2 - 4}" text-anchor="middle" font-size="9" fill="#64748b" style="paint-order:stroke;stroke:#fff;stroke-width:3px" font-family="Consolas,monospace">${esc(e.relation)}</text>`;
  });
  nodes.forEach((nd) => {
    const p = pos[nd.id]; if (!p) return;
    const label = truncate(nd.label, 26), nw = nodeW(nd.label), nh = 28;
    const isStart = nd.layer === 0, isAns = nd.answer;
    const fill = isStart ? "#0f766e" : isAns ? "#4338ca" : "#ffffff";
    const stroke = isStart ? "#0f766e" : isAns ? "#4338ca" : "#cbd5e1";
    const color = (isStart || isAns) ? "#fff" : "#1a2332";
    svg += `<g><title>${esc(nd.label)} (${esc(nd.type)})</title>
      <rect x="${p.x - nw / 2}" y="${p.y - nh / 2}" width="${nw}" height="${nh}" rx="9" fill="${fill}" stroke="${stroke}" stroke-width="1.2" ${(!isStart && !isAns) ? 'fill-opacity="0.96"' : ""}/>
      <text x="${p.x}" y="${p.y + 3.5}" text-anchor="middle" font-size="11" font-weight="${isAns || isStart ? 700 : 500}" fill="${color}">${esc(label)}</text></g>`;
  });
  svg += "</svg>";
  $("graphWrap").innerHTML = svg;
}

/* --------------------------------------------------------------- search */
function renderSearch(res) {
  const stats = res.search?.stats || {}, modules = res.search?.modules || {};
  const src = stats.sources || {};
  $("fusionSummary").innerHTML = Object.keys(src).length
    ? `<span class="fusion-pill">去重候选 <b>${stats.total_unique ?? 0}</b></span>` +
      Object.entries(src).map(([k, v]) => `<span class="fusion-pill">${esc(k.replace("+", " ∩ "))} <b>${v}</b></span>`).join("")
    : (stats.total_unique ? `<span class="fusion-pill">去重候选 <b>${stats.total_unique}</b></span>` : "");

  // A*
  const a = modules.astar;
  if (a && a.stats && (a.stats.expanded_nodes !== undefined)) {
    $("astarStats").innerHTML = `<span class="stat-chip">扩展节点 <b>${a.stats.expanded_nodes}</b></span><span class="stat-chip">叶节点评估 <b>${a.stats.terminal_evaluations}</b></span>`;
    const tr = (a.trace || []).slice(0, 12);
    $("astarChart").innerHTML = tr.length ? hBarMini(tr.map((x, i) => ({ label: `step ${i + 1}`, value: x.score, hint: (x.prefix || []).join(" → ") || "root" })), "#0f766e") : emptyMini();
  } else { $("astarStats").innerHTML = ""; $("astarChart").innerHTML = emptyMini("本次未启用 A*"); }

  // MCTS
  const m = modules.mcts;
  if (m && m.stats && m.stats.simulations !== undefined) {
    $("mctsStats").innerHTML = `<span class="stat-chip">模拟次数 <b>${m.stats.simulations}</b></span><span class="stat-chip">树节点 <b>${m.stats.tree_nodes}</b></span><span class="stat-chip">不同叶节点 <b>${m.stats.distinct_leaves}</b></span>`;
    const rows = (m.tree || []).filter((x) => x.depth !== 0).slice(0, 10);
    $("mctsChart").innerHTML = rows.length ? hBarMini(rows.map((x) => ({ label: (x.prefix || []).slice(-1)[0] || "root", value: x.visits, hint: `访问 ${x.visits} · 均值 ${x.value}` })), "#4338ca") : emptyMini("根节点访问中");
  } else { $("mctsStats").innerHTML = ""; $("mctsChart").innerHTML = emptyMini("本次未启用 MCTS"); }

  // GA
  const g = modules.ga;
  if (g && g.stats && g.history) {
    $("gaStats").innerHTML = `<span class="stat-chip">评估序列 <b>${g.stats.evaluated_sequences}</b></span><span class="stat-chip">种群 <b>${g.stats.population}</b></span><span class="stat-chip">代数 <b>${g.history.length}</b></span>`;
    const hist = g.history || [];
    $("gaChart").innerHTML = hist.length ? lineMini(hist.map((h) => h.best), hist.map((h) => h.mean), "#c2740c") : emptyMini();
  } else { $("gaStats").innerHTML = ""; $("gaChart").innerHTML = emptyMini("本次未启用 GA"); }
}
function emptyMini(text = "暂无数据") { return `<div class="empty-hint" style="padding:24px 0">${text}</div>`; }
function hBarMini(items, color) {
  const w = 330, h = 92, n = items.length, rowH = Math.max(10, Math.min(22, (h - 8) / n));
  const max = Math.max(...items.map((x) => Math.abs(x.value)), 1e-6);
  let out = `<svg viewBox="0 0 ${w} ${h}" xmlns="http://www.w3.org/2000/svg">`;
  items.forEach((it, i) => {
    const y = 4 + i * rowH, bw = Math.max(3, (Math.abs(it.value) / max) * (w - 132));
    out += `<g><title>${esc(it.hint || "")} · ${it.value}</title>
      <text x="0" y="${y + rowH * 0.66}" font-size="8.5" fill="#64748b">${esc(truncate(it.label, 13))}</text>
      <rect x="84" y="${y + rowH * 0.2}" width="${(w - 132)}" height="${Math.max(3, rowH * 0.56)}" rx="2.5" fill="#edeae2"/>
      <rect x="84" y="${y + rowH * 0.2}" width="${bw}" height="${Math.max(3, rowH * 0.56)}" rx="2.5" fill="${color}" opacity="${0.45 + 0.55 * (i / Math.max(1, n - 1))}"/>
      <text x="${84 + w - 44}" y="${y + rowH * 0.66}" font-size="8.5" fill="#475569" text-anchor="end">${it.value}</text></g>`;
  });
  return out + "</svg>";
}
function lineMini(values, values2, color) {
  const w = 330, h = 92, padL = 26, padB = 16, padT = 8, padR = 8;
  const n = values.length, max = Math.max(...values, ...values2, 1e-6), min = Math.min(...values, ...values2, 0);
  const span = Math.max(max - min, 1e-6);
  const x = (i) => padL + (n <= 1 ? 0.5 : i / (n - 1)) * (w - padL - padR);
  const y = (v) => padT + (1 - (v - min) / span) * (h - padT - padB);
  const pts = values.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
  const pts2 = values2.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
  let out = `<svg viewBox="0 0 ${w} ${h}" xmlns="http://www.w3.org/2000/svg">`;
  [0, .5, 1].forEach((t) => { const yy = padT + t * (h - padT - padB); out += `<line x1="${padL}" x2="${w - padR}" y1="${yy}" y2="${yy}" stroke="#ece9e1"/><text x="0" y="${yy + 3}" font-size="8" fill="#94a3b8">${(max - t * span).toFixed(2)}</text>`; });
  out += `<polyline points="${pts2}" fill="none" stroke="#cbd5e1" stroke-width="1.4" stroke-dasharray="3 3"/>`;
  out += `<polyline points="${pts}" fill="none" stroke="${color}" stroke-width="2"/>`;
  values.forEach((v, i) => { out += `<circle cx="${x(i)}" cy="${y(v)}" r="2.6" fill="${color}"/>`; });
  values.forEach((v, i) => { out += `<text x="${x(i)}" y="${h - 3}" font-size="8" fill="#94a3b8" text-anchor="middle">G${i}</text>`; });
  return out + "</svg>";
}

/* ---------------------------------------------------------- candidates */
function featCell(v, color = "#0f766e") {
  const p = Math.max(0, Math.min(1, v || 0));
  return `<div class="feat-cell"><div class="feat-bar"><i style="width:${(p * 100).toFixed(0)}%;background:${color}"></i></div><span class="feat-num">${(v ?? 0).toFixed(2)}</span></div>`;
}
function renderCandidates(res) {
  const rows = res.candidates || [];
  const srcClass = (s) => ({ "A*": "src-A", "MCTS": "src-M", "GA": "src-G" }[s] || "");
  $("candBody").innerHTML = rows.slice(0, 8).map((c, i) => {
    const f = c.scores || {};
    const llm = Math.max(f.llm_exact || 0, f.llm_prefix || 0);
    const struct = 0.55 * (f.type_match || 0) + 0.3 * (f.nonempty || 0) + 0.15 * (f.type_purity || 0);
    const sem = ((f.emb || 0) + 1) / 2;
    const ret = Math.max(0, Math.min(1, (f.ret_contrast || 0) + 0.5));
    return `<tr class="${i === 0 ? "selected" : ""}">
      <td class="idx-cell">${i + 1}</td>
      <td>${pathChips(c.seq)}</td>
      <td>${(c.source || []).map((s) => `<span class="src-badge ${srcClass(s)}">${esc(s)}</span>`).join("")}</td>
      <td>${c.answers_count}<span style="color:#9aa4b2;font-size:11px"> · ${esc((c.answers_preview || []).slice(0, 2).join("、"))}</span></td>
      <td>${featCell(sem, "#0f766e")}</td>
      <td>${featCell(f.lex || 0, "#0ea5e9")}</td>
      <td>${featCell(llm, "#c2740c")}</td>
      <td>${featCell(ret, "#8b5cf6")}</td>
      <td>${featCell(struct, "#be123c")}</td>
      <td><div class="prob-cell"><div class="prob-track"><i style="width:${Math.min(100, (c.prob || 0) * 100)}%"></i></div><span class="prob-num">${((c.prob || 0) * 100).toFixed(1)}%</span></div></td>
    </tr>`;
  }).join("") || `<tr><td colspan="10"><div class="empty-hint">无候选路径</div></td></tr>`;
}

/* ----------------------------------------------------------- dashboard */
const METHOD_LABELS = { embedding_exhaustive: "语义嵌入穷举", knn_contrast: "对比检索 kNN", beam_prior: "经典 Beam", astar: "A*", mcts: "MCTS", ga: "GA", hybrid: "HybridPath（本文）" };
const METHOD_COLORS = { embedding_exhaustive: "#a8a29e", knn_contrast: "#94a3b8", beam_prior: "#cbd5e1", astar: "#14b8a6", mcts: "#818cf8", ga: "#f59e0b", hybrid: "#0f766e" };
const ABL_LABELS = {
  "full": "完整模型 HybridPath", "full_exhaustive_rerank": "全枚举 + 重排（上界）", "w/o_A*": "去掉 A*", "w/o_MCTS": "去掉 MCTS", "w/o_GA": "去掉 GA",
  "only_A*": "仅 A*", "only_MCTS": "仅 MCTS", "only_GA": "仅 GA", "w/o_LLM": "去掉大模型引导", "w/o_retrieval": "去掉对比检索",
  "w/o_structure": "去掉结构特征", "w/o_lexical": "去掉词面线索", "w/o_feature_calibration": "去掉特征校准", "w/o_confidence_calibration": "去掉置信度校准",
};

async function loadMetrics() {
  try {
    const m = await fetch("/api/metrics").then((r) => r.json());
    state.metrics = m;
    renderDashboard(m);
  } catch (e) { $("dashContent").innerHTML = `<div class="empty-hint">实验数据尚未生成</div>`; }
}

function groupedBarsSVG(series, groups, w = 460, h = 220, yMax = 1.0) {
  const padL = 34, padR = 8, padT = 14, padB = 34;
  const plotW = w - padL - padR, plotH = h - padT - padB;
  const groupW = plotW / groups.length, barW = Math.min(16, (groupW - 12) / series.length - 2);
  let out = `<svg viewBox="0 0 ${w} ${h}" xmlns="http://www.w3.org/2000/svg">`;
  for (let t = 0; t <= 4; t++) {
    const v = (t / 4) * yMax, yy = padT + plotH * (1 - v / yMax);
    out += `<line x1="${padL}" x2="${w - padR}" y1="${yy}" y2="${yy}" stroke="#ece9e1"/><text x="${padL - 5}" y="${yy + 3}" font-size="8.5" fill="#94a3b8" text-anchor="end">${(v * 100).toFixed(0)}</text>`;
  }
  groups.forEach((g, gi) => {
    const cx = padL + groupW * (gi + 0.5);
    const total = series.length * (barW + 3);
    series.forEach((s, si) => {
      const v = s.values[gi] ?? 0, bh = Math.max(1, (v / yMax) * plotH);
      const xx = cx - total / 2 + si * (barW + 3);
      out += `<rect x="${xx}" y="${padT + plotH - bh}" width="${barW}" height="${bh}" rx="2.5" fill="${s.color}"><title>${esc(s.name)} · ${esc(g)}: ${(v * 100).toFixed(1)}%</title></rect>`;
      if (s.highlight) out += `<text x="${xx + barW / 2}" y="${padT + plotH - bh - 3}" font-size="7.5" fill="#0f766e" text-anchor="middle" font-weight="700">${(v * 100).toFixed(1)}</text>`;
    });
    out += `<text x="${cx}" y="${h - 12}" font-size="10" fill="#475569" text-anchor="middle">${esc(g)}</text>`;
  });
  return out + "</svg>";
}

function renderDashboard(m) {
  const main = m.main_results, abl = m.ablation, few = m.fewshot, budget = m.budget;
  const cards = [];
  if (main) {
    const methods = ["embedding_exhaustive", "knn_contrast", "beam_prior", "astar", "mcts", "ga", "hybrid"];
    ["vanilla", "ntm"].forEach((split) => {
      const series = methods.map((k) => ({
        name: METHOD_LABELS[k], color: METHOD_COLORS[k], highlight: k === "hybrid",
        values: [1, 2, 3].map((h) => main.methods[k]?.[split]?.[String(h)]?.full_recall ?? 0),
      }));
      const legend = series.map((s) => `<span><i style="background:${s.color}"></i>${esc(s.name)}</span>`).join("");
      cards.push(`<div class="dash-card"><h3>主结果 · 全答案命中率 Full-Recall@1（${split === "vanilla" ? "Vanilla 标准提问" : "NTM 复述改写"}）</h3>
        <div class="sub">每跳 100 题；Full-Recall@1 要求金标答案全部被检索到</div>
        ${groupedBarsSVG(series, ["1-hop", "2-hop", "3-hop"], 620, 230)}
        <div class="legend-row">${legend}</div></div>`);
    });
  }
  if (abl) {
    const keys = Object.keys(abl).filter((k) => k !== "full").sort((a, b) => (abl[b].all.full_recall ?? 0) - (abl[a].all.full_recall ?? 0));
    const ordered = ["full"].concat(keys);
    const rowH = 22, h = ordered.length * rowH + 26, w = 600;
    let svg = `<svg viewBox="0 0 ${w} ${h}" xmlns="http://www.w3.org/2000/svg">`;
    ordered.forEach((k, i) => {
      const v = abl[k]?.all?.full_recall ?? 0, y = 8 + i * rowH;
      const sz = (v / 1.0) * (w - 220);
      const color = k === "full" ? "#0f766e" : (k === "full_exhaustive_rerank" ? "#64748b" : "#94a3b8");
      svg += `<g><title>${esc(ABL_LABELS[k] || k)} · Full-Recall ${(v * 100).toFixed(1)}%</title>
        <text x="0" y="${y + 14}" font-size="11" fill="${k === "full" ? "#0f766e" : "#475569"}" font-weight="${k === "full" ? 700 : 400}">${esc(ABL_LABELS[k] || k)}</text>
        <rect x="190" y="${y + 4}" width="${w - 260}" height="11" rx="3" fill="#edeae2"/>
        <rect x="190" y="${y + 4}" width="${Math.max(2, sz)}" height="11" rx="3" fill="${color}"/>
        <text x="${w - 8}" y="${y + 14}" font-size="10.5" fill="#334155" text-anchor="end" font-weight="${k === "full" ? 700 : 400}">${(v * 100).toFixed(1)}</text></g>`;
    });
    svg += "</svg>";
    cards.push(`<div class="dash-card wide"><h3>消融实验 · 全测试集 全答案命中率 Full-Recall@1（600 题）</h3><div class="sub">每行对应去掉一个模块或仅保留单一搜索策略；全枚举 + 重排给出候选覆盖上界</div>${svg}</div>`);
  }
  if (few) {
    const ks = Object.keys(few).map(Number).sort((a, b) => a - b);
    const series = [
      { name: "HybridPath 完整模型", color: "#0f766e", values: ks.map((k) => few[String(k)].full.all.full_recall) },
      { name: "仅对比检索 kNN", color: "#94a3b8", values: ks.map((k) => few[String(k)].knn_contrast.all.full_recall) },
    ];
    cards.push(`<div class="dash-card"><h3>少样本规模效应</h3><div class="sub">每跳标注样本数 K 对全测试集 Full-Recall@1 的影响</div>${lineChartSVG(series, ks.map((k) => `K=${k}`), 460, 200, 0, 1)}<div class="legend-row">${series.map((s) => `<span><i style="background:${s.color}"></i>${esc(s.name)}</span>`).join("")}</div></div>`);
  }
  if (budget) {
    const bs = Object.keys(budget).map(Number).sort((a, b) => a - b);
    const cols = { "A*": "#14b8a6", "MCTS": "#818cf8", "GA": "#f59e0b", "Hybrid": "#0f766e" };
    const series = Object.keys(cols).map((k) => ({ name: k === "Hybrid" ? "混合协同" : k, color: cols[k], values: bs.map((b) => budget[String(b)][k]?.pool_recall ?? 0) }));
    cards.push(`<div class="dash-card"><h3>候选池召回率 vs 搜索预算（NTM）</h3><div class="sub">预算为每条分支的候选路径评估次数；纵轴为金标答案路径进入候选池的题目比例</div>${lineChartSVG(series, bs.map((b) => `B=${b}`), 460, 200, 0.5, 1)}<div class="legend-row">${series.map((s) => `<span><i style="background:${s.color}"></i>${esc(s.name)}</span>`).join("")}</div></div>`);
  }
  if (main && main.calibration_rows) {
    // calibration & risk-coverage computed in JS
    const rows = main.calibration_rows;
    const bins = Array.from({ length: 10 }, () => ({ p: [], y: [] }));
    rows.forEach((r) => { const b = Math.min(9, Math.floor(r.confidence * 10)); bins[b].p.push(r.confidence); bins[b].y.push(r.full_recall); });
    const points = bins.map((b) => b.p.length ? { x: b.p.reduce((a, c) => a + c, 0) / b.p.length, y: b.y.reduce((a, c) => a + c, 0) / b.y.length, n: b.p.length } : null).filter(Boolean);
    const rawBins = Array.from({ length: 10 }, () => ({ p: [], y: [] }));
    rows.forEach((r) => { const b = Math.min(9, Math.floor(r.confidence_raw * 10)); rawBins[b].p.push(r.confidence_raw); rawBins[b].y.push(r.full_recall); });
    const rawPts = rawBins.map((b) => b.p.length ? { x: b.p.reduce((a, c) => a + c, 0) / b.p.length, y: b.y.reduce((a, c) => a + c, 0) / b.y.length, n: b.p.length } : null).filter(Boolean);
    cards.push(`<div class="dash-card"><h3>置信度可靠性图</h3><div class="sub">分箱平均置信度 vs 实际正确率（越贴近对角线越好；点面积∝分箱样本数）</div>${reliabilitySVG(points, rawPts, 440, 250)}<div class="legend-row"><span><i style="background:#0f766e"></i>校准后</span><span><i style="background:#d97706"></i>校准前</span><span><i style="background:#94a3b8"></i>理想对角线</span></div></div>`);
    const risk = riskCoverageSVG(rows, 440, 250);
    cards.push(`<div class="dash-card"><h3>风险–覆盖率曲线（拒答机制）</h3><div class="sub">按校准置信度从高到低保留回答；横轴覆盖率，纵轴被回答样本的准确率</div>${risk}</div>`);
  }
  if (m.llm_baseline) {
    cards.push(`<div class="dash-card wide"><h3>纯大模型直答 vs 知识图谱接地系统</h3><div class="sub">Qwen3-8B 直接生成答案，对照本文系统的可验证路径与拒答能力</div>${llmBaselineSVG(m.llm_baseline)}</div>`);
  }
  if (!cards.length) cards.push(`<div class="empty-hint">暂无实验数据，请先运行 <code>scripts/run_experiments.py</code></div>`);
  $("dashContent").innerHTML = cards.join("");
}

function lineChartSVG(series, xLabels, w, h, yMin, yMax) {
  const padL = 36, padR = 12, padT = 12, padB = 26, plotW = w - padL - padR, plotH = h - padT - padB;
  const x = (i) => padL + (xLabels.length <= 1 ? 0.5 : i / (xLabels.length - 1)) * plotW;
  const y = (v) => padT + (1 - (v - yMin) / (yMax - yMin)) * plotH;
  let out = `<svg viewBox="0 0 ${w} ${h}" xmlns="http://www.w3.org/2000/svg">`;
  for (let t = 0; t <= 4; t++) { const v = yMin + (t / 4) * (yMax - yMin), yy = y(v); out += `<line x1="${padL}" x2="${w - padR}" y1="${yy}" y2="${yy}" stroke="#ece9e1"/><text x="${padL - 5}" y="${yy + 3}" font-size="8.5" fill="#94a3b8" text-anchor="end">${(v * 100).toFixed(0)}</text>`; }
  xLabels.forEach((lab, i) => { out += `<text x="${x(i)}" y="${h - 8}" font-size="9.5" fill="#64748b" text-anchor="middle">${esc(lab)}</text>`; });
  series.forEach((s) => {
    const pts = s.values.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
    out += `<polyline points="${pts}" fill="none" stroke="${s.color}" stroke-width="2.2" stroke-linejoin="round"/>`;
    s.values.forEach((v, i) => { out += `<circle cx="${x(i)}" cy="${y(v)}" r="3.2" fill="#fff" stroke="${s.color}" stroke-width="2"><title>${esc(s.name)} ${esc(xLabels[i])}: ${(v * 100).toFixed(1)}%</title></circle>`; });
  });
  return out + "</svg>";
}
function reliabilitySVG(points, rawPts, w, h) {
  const padL = 34, padR = 10, padT = 12, padB = 26, plotW = w - padL - padR, plotH = h - padT - padB;
  const x = (v) => padL + v * plotW, y = (v) => padT + (1 - v) * plotH;
  let out = `<svg viewBox="0 0 ${w} ${h}" xmlns="http://www.w3.org/2000/svg">`;
  out += `<rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="#fff" stroke="#ece9e1"/>`;
  out += `<line x1="${x(0)}" y1="${y(0)}" x2="${x(1)}" y2="${y(1)}" stroke="#94a3b8" stroke-dasharray="4 4"/>`;
  [0, .25, .5, .75, 1].forEach((t) => { out += `<text x="${padL - 4}" y="${y(t) + 3}" font-size="8" fill="#94a3b8" text-anchor="end">${t}</text><text x="${x(t)}" y="${h - 8}" font-size="8" fill="#94a3b8" text-anchor="middle">${t}</text>`; });
  const total = [...points, ...rawPts].reduce((a, p) => a + (p.n || 1), 0) || 1;
  const draw = (pts, color, shape) => pts.map((p) => { const r = 2.2 + 7 * Math.sqrt((p.n || 1) / total); return shape === "diamond"
    ? `<rect x="${(x(p.x) - r).toFixed(1)}" y="${(y(p.y) - r).toFixed(1)}" width="${(2 * r).toFixed(1)}" height="${(2 * r).toFixed(1)}" fill="${color}" opacity="0.8" transform="rotate(45 ${x(p.x).toFixed(1)} ${y(p.y).toFixed(1)})"><title>校准后 分箱均值 ${(p.x * 100).toFixed(1)}% · 实际正确率 ${(p.y * 100).toFixed(1)}% · n=${p.n}</title></rect>`
    : `<circle cx="${x(p.x).toFixed(1)}" cy="${y(p.y).toFixed(1)}" r="${r.toFixed(1)}" fill="${color}" opacity="0.8"><title>校准前 分箱均值 ${(p.x * 100).toFixed(1)}% · 实际正确率 ${(p.y * 100).toFixed(1)}% · n=${p.n}</title></circle>`; }).join("");
  out += draw(rawPts, "#d97706", "circle") + draw(points, "#0f766e", "diamond");
  return out + "</svg>";
}
function riskCoverageSVG(rows, w, h) {
  const padL = 36, padR = 10, padT = 12, padB = 26, plotW = w - padL - padR, plotH = h - padT - padB;
  const x = (v) => padL + v * plotW, y = (v) => padT + (1 - v) * plotH;
  const ts = []; for (let t = 0.05; t <= 0.951; t += 0.05) ts.push(t);
  const curve = (key) => ts.map((t) => { const kept = rows.filter((r) => r[key] >= t); const cov = kept.length / rows.length; const acc = kept.length ? kept.reduce((a, r) => a + r.full_recall, 0) / kept.length : 0; return { x: cov, y: acc, t }; });
  const cal = curve("confidence"), raw = curve("confidence_raw");
  let out = `<svg viewBox="0 0 ${w} ${h}" xmlns="http://www.w3.org/2000/svg">`;
  out += `<rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="#fff" stroke="#ece9e1"/>`;
  [0, .25, .5, .75, 1].forEach((t) => { out += `<text x="${padL - 4}" y="${y(t) + 3}" font-size="8" fill="#94a3b8" text-anchor="end">${t}</text><text x="${x(t)}" y="${h - 8}" font-size="8" fill="#94a3b8" text-anchor="middle">${t}</text>`; });
  const draw = (pts, color) => `<polyline points="${pts.map((p) => `${x(p.x).toFixed(1)},${y(p.y).toFixed(1)}`).join(" ")}" fill="none" stroke="${color}" stroke-width="2"/>` + pts.map((p) => `<circle cx="${x(p.x)}" cy="${y(p.y)}" r="2.4" fill="${color}"><title>覆盖率 ${(p.x * 100).toFixed(0)}% · 准确率 ${(p.y * 100).toFixed(1)}%</title></circle>`).join("");
  out += draw(raw, "#d97706") + draw(cal, "#0f766e");
  return out + "</svg>";
}
function llmBaselineSVG(b) {
  const ph = b.per_hop || {};
  const hops = ["1", "2", "3"];
  if (!hops.some((h) => ph[h])) return `<div class="empty-hint">暂无纯大模型基线数据</div>`;
  const items = [
    { k: "em", name: "答案完全匹配率 EM", color: "#d97706" },
    { k: "f1", name: "答案 F1", color: "#f59e0b" },
    { k: "question_with_unsupported_rate", name: "含无依据答案的题目比例", color: "#be123c" },
    { k: "hallucinated_answer_rate", name: "无依据答案占比", color: "#e11d48" },
  ];
  const rowH = 34, w = 620, h = hops.length * items.length * 0 + items.length * 52 + 8;
  let out = `<svg viewBox="0 0 ${w} ${h}" xmlns="http://www.w3.org/2000/svg">`;
  items.forEach((it, i) => {
    const y = i * 52 + 6;
    out += `<text x="0" y="${y + 12}" font-size="11" fill="#334155" font-weight="600">${esc(it.name)}</text>`;
    hops.forEach((hh, j) => {
      const v = ph[hh]?.[it.k] ?? 0;
      const xx = j * 202 + 4;
      out += `<text x="${xx}" y="${y + 32}" font-size="9" fill="#94a3b8">${hh}-hop</text>`;
      out += `<rect x="${xx + 30}" y="${y + 22}" width="106" height="11" rx="3" fill="#edeae2"/>`;
      out += `<rect x="${xx + 30}" y="${y + 22}" width="${Math.max(1, Math.min(1, v) * 106).toFixed(1)}" height="11" rx="3" fill="${it.color}"/>`;
      out += `<text x="${xx + 142}" y="${y + 32}" font-size="10" fill="#334155">${(v * 100).toFixed(1)}%</text>`;
    });
  });
  out += "</svg>";
  return out;
}

init();
