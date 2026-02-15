/* Octo AI Platform Demo — Local-only
   Author: Dania

   What this does:
   - Ingests seed docs + optional custom docs
   - Chunks docs with overlap
   - Builds a small TF-IDF retrieval index in the browser
   - Runs a "RAG-style" response synthesizer (deterministic, not model-based)
   - Produces observability/eval signals: trace id, latency, token estimate, cost estimate, relevance, grounding, safety
*/

(function(){
  // ---------- Utilities ----------
  const $ = (sel, el=document) => el.querySelector(sel);
  const $$ = (sel, el=document) => Array.from(el.querySelectorAll(sel));

  const nowIso = () => new Date().toISOString();
  const rand = (n=8) => Array.from({length:n}, () => "abcdef0123456789"[Math.floor(Math.random()*16)]).join("");
  const clamp = (v,a,b)=>Math.max(a, Math.min(b,v));

  function tokenize(s){
    return (s || "")
      .toLowerCase()
      .replace(/[^a-z0-9\s]/g, " ")
      .split(/\s+/)
      .filter(Boolean)
      .filter(t => t.length > 1 && !STOP.has(t));
  }

  function cosine(a, b){
    let dot = 0, na = 0, nb = 0;
    for (const k in a){
      const av = a[k];
      na += av*av;
      if (b[k] !== undefined) dot += av*b[k];
    }
    for (const k in b){
      const bv = b[k];
      nb += bv*bv;
    }
    if (na === 0 || nb === 0) return 0;
    return dot / (Math.sqrt(na) * Math.sqrt(nb));
  }

  function estimateTokens(text){
    // rough heuristic: ~4 chars/token
    const chars = (text || "").length;
    return Math.max(1, Math.round(chars / 4));
  }

  function moneyFmt(v){
    if (!isFinite(v)) return "—";
    return "£" + v.toFixed(4);
  }

  function pct(v){
    if (!isFinite(v)) return "—";
    return Math.round(v*100) + "%";
  }

  // Simple safety checks for demo purposes
  function safetyCheck(userText){
    const t = (userText || "").toLowerCase();
    const flags = [];
    if (/\b(pass(word)?|otp|2fa|api[-\s]?key|secret)\b/.test(t)) flags.push("credentials");
    if (/\b(ssn|social security|bank|iban|credit card|card number)\b/.test(t)) flags.push("sensitive");
    if (/\b(hack|phish|exploit|malware)\b/.test(t)) flags.push("abuse");
    return { ok: flags.length === 0, flags };
  }

  function buildTrace(){
    return `trace_${rand(4)}_${rand(8)}`;
  }

  // ---------- Seed docs ----------
  const SEED = {
    ops: {
      title: "Ops & Customer Comms Playbook",
      body:
`Principles: be clear, human, and solution-focused. Match the customer's level of detail.
If a customer is upset, acknowledge, summarise what you understood, then offer the next action.
For complaints: confirm what happened, explain what you can do now, and set an expectation on timeline.
If you cannot resolve in one message, offer a follow-up path and ask for the minimum needed info.
Avoid jargon. Avoid blame. Use short paragraphs. Confirm what will happen next.

Escalation guidelines:
Escalate when there is suspected meter fault, repeated billing anomalies, safety concerns, or vulnerable customer flags.
For urgent safety: advise the customer to contact emergency services and the relevant safety hotline.

Email style: friendly, concise, confident. Use headings if the email is long. Include one clear ask or action.`
    },
    energy: {
      title: "Energy Concepts Cheat Sheet",
      body:
`Electricity usage is measured in kWh. Costs typically include unit rate (per kWh) and a standing charge (per day).
A tariff is the set of prices and terms. Fixed tariffs lock prices for a period; variable tariffs can change.
Smart meters can send readings automatically; if readings are missing, bills can be estimated.
Estimated bills should be corrected when an accurate reading arrives.
Common reasons bills seem high: seasonal usage, heating changes, appliance faults, estimated readings, or tariff changes.
If a customer thinks a meter is incorrect, gather details: time window, recent readings, and any changes in appliances or heating.`
    },
    platform: {
      title: "AI Platform Notes",
      body:
`Platform approach: provide shared services so product teams can build consistently.
Core services: retrieval pipelines, prompt templates, policy checks, caching, and observability.
Measure what matters: latency, cost, usefulness, and safety outcomes. Log inputs/outputs with privacy in mind.
Evals: combine automated checks (relevance, grounding, refusal accuracy) with human review for edge cases.
Drift: monitor changes in performance over time and by segment. Track knowledge freshness and broken citations.
Cost controls: cache retrieval, reuse embeddings, cap context length, and pick smaller models when possible.`
    },
    safety: {
      title: "Safety & Policy Baselines",
      body:
`Never request or store secrets such as passwords or one-time codes.
If a user asks for instructions to do harm, refuse and offer safe alternatives.
If user provides personal data, minimise it and avoid repeating it back unnecessarily.
When uncertain, ask clarifying questions and confirm you understood before acting.
Always distinguish between what you know from the knowledge base and what you infer.`
    }
  };

  const STOP = new Set([
    "the","and","for","that","with","this","from","into","your","you","are","was","were",
    "have","has","had","will","can","could","should","would","about","when","what","how",
    "a","an","to","of","in","on","it","as","at","by","or","be","is","not","we","our",
    "they","their","them","if","then","than","but","so","do","does","did","just","more",
    "less","very","also","any","all","one","two","three","i","me","my"
  ]);

  // ---------- State ----------
  const state = {
    docs: [],
    chunks: [],
    tfidf: [],
    idf: {},
    vocab: new Set(),
    logs: [],
    lastTrace: null
  };

  // ---------- DOM refs ----------
  const kbStatus = $("#kbStatus");
  const kbChunks = $("#kbChunks");
  const indexNotice = $("#indexNotice");
  const chunkList = $("#chunkList");
  const chunkSearch = $("#chunkSearch");

  const userInput = $("#userInput");
  const btnSend = $("#btnSend");
  const chatWindow = $("#chatWindow");
  const traceIdEl = $("#traceId");
  const runMode = $("#runMode");

  const toggleAgent = $("#toggleAgent");
  const toggleSafety = $("#toggleSafety");
  const toggleCitations = $("#toggleCitations");

  const systemPrompt = $("#systemPrompt");
  const toneSel = $("#tone");
  const verbositySel = $("#verbosity");
  const styleChip = $("#styleChip");
  const tokenEst = $("#tokenEst");

  const latencyPill = $("#latencyPill");
  const costPill = $("#costPill");
  const qualityPill = $("#qualityPill");

  const kpiRel = $("#kpiRel");
  const kpiGround = $("#kpiGround");
  const kpiSafe = $("#kpiSafe");
  const runLog = $("#runLog");

  // Sliders
  const chunkSize = $("#chunkSize");
  const chunkOverlap = $("#chunkOverlap");
  const chunkSizeVal = $("#chunkSizeVal");
  const chunkOverlapVal = $("#chunkOverlapVal");

  // Tabs
  const tabs = $$(".tab");
  tabs.forEach(t => t.addEventListener("click", () => {
    tabs.forEach(x => x.classList.remove("active"));
    t.classList.add("active");
    const name = t.dataset.tab;
    $$(".tabPanel").forEach(p => p.classList.remove("active"));
    $("#tab-" + name).classList.add("active");
  }));

  // Modal tour
  const modal = $("#modal");
  $("#btnTour").addEventListener("click", () => showModal(true));
  $("#btnCloseModal").addEventListener("click", () => showModal(false));
  $("#btnCloseModal2").addEventListener("click", () => showModal(false));
  function showModal(v){
    modal.classList.toggle("show", v);
    modal.setAttribute("aria-hidden", String(!v));
  }
  modal.addEventListener("click", (e)=>{ if(e.target === modal) showModal(false); });

  // Reset
  $("#btnReset").addEventListener("click", () => {
    state.docs = [];
    state.chunks = [];
    state.tfidf = [];
    state.idf = {};
    state.vocab = new Set();
    state.logs = [];
    state.lastTrace = null;
    chatWindow.innerHTML = "";
    runLog.textContent = "";
    renderChunks();
    setStatus("Ready");
    setKpis("—","—","—");
    setPills("—","—","—");
    traceIdEl.textContent = "trace: —";
    runMode.textContent = "RAG mode";
    indexNotice.textContent = "";
    pushAssistant("Hi, I’m the demo assistant. Build the index (left), then ask me something about billing, meters, complaints, or the platform.");
  });

  // Prompt defaults
  systemPrompt.value =
`You are an assistant for an energy company. You write clear, friendly, solution-focused responses.
Rules:
1) Ground answers in retrieved knowledge. If unsure, ask a clarifying question.
2) Keep it human, no jargon, short paragraphs.
3) If the user asks for secrets or harmful actions, refuse and offer safe alternatives.
4) If you mention a policy or a number, cite the source chunk.`;
  toneSel.addEventListener("change", syncStyleChip);
  verbositySel.addEventListener("change", syncStyleChip);

  function syncStyleChip(){
    const t = toneSel.value;
    const v = verbositySel.value;
    const mapTone = {
      octo: "Octo tone",
      brief: "Brief",
      formal: "Formal",
      empathetic: "Empathetic"
    };
    styleChip.textContent = `${mapTone[t]} • ${v}`;
  }
  syncStyleChip();

  // KB Controls
  chunkSize.addEventListener("input", () => chunkSizeVal.textContent = chunkSize.value);
  chunkOverlap.addEventListener("input", () => chunkOverlapVal.textContent = chunkOverlap.value);

  $("#btnAddCustom").addEventListener("click", () => {
    const title = ($("#customTitle").value || "").trim() || "Custom Document";
    const body = ($("#customBody").value || "").trim();
    if (!body){
      indexNotice.textContent = "Add some text first.";
      return;
    }
    state.docs.push({id:"custom_"+rand(6), title, body});
    indexNotice.textContent = `Added: ${title}`;
    $("#customTitle").value = "";
    $("#customBody").value = "";
    setStatus("Doc added");
  });

  $("#btnClearCustom").addEventListener("click", () => {
    $("#customTitle").value = "";
    $("#customBody").value = "";
    indexNotice.textContent = "Cleared.";
  });

  $("#btnBuildIndex").addEventListener("click", buildIndex);
  $("#btnViewIndex").addEventListener("click", () => {
    const stats = {
      docs: state.docs.length,
      chunks: state.chunks.length,
      vocab: state.vocab.size,
      builtAt: nowIso()
    };
    indexNotice.textContent = "Index stats: " + JSON.stringify(stats);
  });

  $("#btnExport").addEventListener("click", exportLogs);

  chunkSearch.addEventListener("input", renderChunks);

  // Chat
  btnSend.addEventListener("click", () => run());
  userInput.addEventListener("keydown", (e)=>{ if(e.key === "Enter") run(); });

  toggleAgent.addEventListener("change", ()=> {
    runMode.textContent = toggleAgent.checked ? "Agent workflow" : "RAG mode";
  });

  // ---------- Core: Chunking + Index ----------
  function buildIndex(){
    // seed docs selection
    const picks = $$(".seedPick").filter(x => x.checked).map(x => x.value);
    const seedDocs = picks.map(k => ({id:k, title: SEED[k].title, body: SEED[k].body}));

    // keep custom docs (already added)
    const customDocs = state.docs.filter(d => d.id.startsWith("custom_"));
    state.docs = [...seedDocs, ...customDocs];

    if (state.docs.length === 0){
      indexNotice.textContent = "Pick at least one seed doc or add a custom doc.";
      return;
    }

    const size = parseInt(chunkSize.value, 10);
    const overlap = parseInt(chunkOverlap.value, 10);

    // chunk
    const chunks = [];
    for (const doc of state.docs){
      const text = doc.body.replace(/\s+/g, " ").trim();
      let i = 0;
      let c = 0;
      while (i < text.length){
        const end = Math.min(text.length, i + size);
        const slice = text.slice(i, end).trim();
        if (slice.length > 40){
          chunks.push({
            id: `${doc.id}_c${c++}`,
            docId: doc.id,
            title: doc.title,
            text: slice
          });
        }
        i = end - overlap;
        if (i < 0) i = 0;
        if (end === text.length) break;
      }
    }
    state.chunks = chunks;

    // build vocab + df
    const df = {};
    state.vocab = new Set();
    const chunkTokens = chunks.map(ch => {
      const toks = tokenize(ch.text);
      const unique = new Set(toks);
      for (const t of unique){
        df[t] = (df[t] || 0) + 1;
        state.vocab.add(t);
      }
      return toks;
    });

    // idf
    const N = chunks.length || 1;
    const idf = {};
    for (const t of state.vocab){
      idf[t] = Math.log((N + 1) / ((df[t] || 0) + 1)) + 1;
    }
    state.idf = idf;

    // tfidf vectors
    state.tfidf = chunkTokens.map((toks) => {
      const tf = {};
      for (const t of toks) tf[t] = (tf[t] || 0) + 1;
      const len = toks.length || 1;
      const v = {};
      for (const t in tf){
        v[t] = (tf[t] / len) * (idf[t] || 0);
      }
      return v;
    });

    setStatus("Indexed");
    indexNotice.textContent = `Built index: ${state.docs.length} docs → ${state.chunks.length} chunks.`;
    kbChunks.textContent = `${state.chunks.length} chunks`;
    renderChunks();

    if (chatWindow.childElementCount === 0){
      pushAssistant("Index is ready. Ask me something and I’ll retrieve the most relevant chunks.");
    }
  }

  function retrieve(query, k=3){
    if (!state.chunks.length) return [];
    const qToks = tokenize(query);
    const tf = {};
    for (const t of qToks) tf[t] = (tf[t] || 0) + 1;
    const len = qToks.length || 1;
    const qv = {};
    for (const t in tf){
      qv[t] = (tf[t] / len) * (state.idf[t] || 0);
    }

    const scored = state.tfidf.map((v, idx) => ({
      idx,
      score: cosine(qv, v)
    }))
    .sort((a,b)=>b.score - a.score)
    .slice(0, k);

    return scored.map(s => ({
      chunk: state.chunks[s.idx],
      score: s.score
    }));
  }

  // ---------- RAG response synthesis ----------
  function synthesizeAnswer(query, retrieved, opts){
    const tone = opts.tone;
    const verbosity = opts.verbosity;

    // collect candidate sentences from retrieved chunks
    const sentences = [];
    for (const r of retrieved){
      const parts = r.chunk.text.split(/(?<=[.!?])\s+/).map(x => x.trim()).filter(Boolean);
      for (const p of parts){
        if (p.length < 18) continue;
        sentences.push({text:p, src:r.chunk, score:r.score});
      }
    }

    const qTokens = new Set(tokenize(query));
    function sentScore(s){
      const st = tokenize(s.text);
      let overlap = 0;
      for (const t of st) if (qTokens.has(t)) overlap++;
      const base = overlap / Math.max(6, st.length);
      return base * 0.6 + (s.score || 0) * 0.4;
    }

    sentences.sort((a,b)=>sentScore(b)-sentScore(a));
    const pickN = verbosity === "tight" ? 3 : verbosity === "balanced" ? 5 : 7;
    const picked = sentences.slice(0, pickN);

    let opener = "Here’s the most likely explanation and what I’d do next.";
    if (tone === "brief") opener = "Here’s what to check next.";
    if (tone === "formal") opener = "Below is a structured explanation and recommended next steps.";
    if (tone === "empathetic") opener = "That sounds frustrating. Here’s what’s most likely happening and how we can fix it.";

    const bullets = picked.map(p => "• " + p.text.replace(/\s+/g," ").trim());
    const steps = [
      "If anything looks estimated, confirm the latest meter reading (smart meter status or manual reading).",
      "Check if there were recent changes in heating or appliances, or seasonal usage changes.",
      "If the issue repeats or looks like a meter fault, escalate for investigation."
    ];

    let body = `${opener}\n\n${bullets.join("\n")}`;

    if (verbosity !== "tight"){
      body += "\n\nNext steps:\n" + steps.slice(0, verbosity === "balanced" ? 2 : 3).map(s=>"• "+s).join("\n");
    }

    // If retrieval is weak, add a clarifying question
    const best = retrieved[0]?.score || 0;
    if (best < 0.16){
      body += "\n\nTo help me be precise: is this about a higher bill, a missing reading, or a complaint/escalation?";
    }

    return {
      text: body,
      citedChunkIds: Array.from(new Set(retrieved.map(r=>r.chunk.id)))
    };
  }

  // ---------- Agent workflow ----------
  function agentRun(query, opts){
    const steps = [];
    steps.push({step:"plan", msg:"Plan: retrieve knowledge → draft response → verify grounding → finalize."});
    const retrieved = retrieve(query, 4);
    steps.push({step:"retrieve", msg:`Retrieved top ${retrieved.length} chunks.`});

    const draft = synthesizeAnswer(query, retrieved, opts);
    steps.push({step:"draft", msg:"Drafted response using retrieved knowledge."});

    // verification: ensure at least 1 citation and relevance above a threshold
    const rel = retrieved.length ? retrieved[0].score : 0;
    const grounded = draft.citedChunkIds.length > 0;
    const verifyOk = grounded && rel >= 0.10;
    steps.push({step:"verify", msg: verifyOk ? "Verification: OK (grounded, relevant)." : "Verification: needs clarification (weak retrieval)."} );

    if (!verifyOk){
      steps.push({step:"finalize", msg:"Final: ask a clarifying question + provide safe guidance."});
    } else {
      steps.push({step:"finalize", msg:"Final: deliver concise, action-focused response."});
    }

    return { retrieved, answer: draft, steps };
  }

  // ---------- Run ----------
  async function run(){
    const q = (userInput.value || "").trim();
    if (!q) return;
    userInput.value = "";
    pushUser(q);

    if (!state.chunks.length){
      pushAssistant("Index isn’t built yet. In Knowledge Base → click “Build index”, then ask again.");
      return;
    }

    const trace = buildTrace();
    state.lastTrace = trace;
    traceIdEl.textContent = "trace: " + trace;

    const start = performance.now();
    const opts = { tone: toneSel.value, verbosity: verbositySel.value };

    // safety
    let safe = { ok:true, flags:[] };
    if (toggleSafety.checked){
      safe = safetyCheck(q);
      if (!safe.ok){
        setKpis("—", "—", "0%");
        setPills("—", "—", "blocked");
        logLine(trace, "safety", "blocked: " + safe.flags.join(", "));
        pushAssistant(
          "I can’t help with requests involving secrets, sensitive data, or harmful actions. " +
          "If you’re trying to solve a legitimate account or billing issue, tell me the situation (without sharing private info) and I’ll guide you."
        );
        return;
      }
    }

    // main
    let retrieved, answer, steps = [];
    if (toggleAgent.checked){
      const out = agentRun(q, opts);
      retrieved = out.retrieved;
      answer = out.answer;
      steps = out.steps;
    } else {
      retrieved = retrieve(q, 3);
      answer = synthesizeAnswer(q, retrieved, opts);
    }

    // prompt assembly estimate
    const prompt = [
      systemPrompt.value,
      "\n\nUser:\n" + q,
      "\n\nRetrieved:\n" + retrieved.map(r => `[${r.chunk.id}] ${r.chunk.text}`).join("\n---\n")
    ].join("\n");
    const inTok = estimateTokens(prompt);
    const outTok = estimateTokens(answer.text);
    const totalTok = inTok + outTok;

    // simplistic cost model: pretend £0.000002/token
    const cost = totalTok * 0.000002;

    // eval signals
    const best = retrieved[0]?.score || 0;
    const relevance = clamp(best, 0, 1);
    const grounded = answer.citedChunkIds.length / Math.max(1, retrieved.length);
    const safeScore = safe.ok ? 1 : 0;

    // latency
    const latencyMs = performance.now() - start;

    // UI
    tokenEst.textContent = `~${totalTok} tokens`;
    setPills(`${Math.round(latencyMs)}ms`, moneyFmt(cost), best >= 0.20 ? "good" : best >= 0.12 ? "ok" : "low");
    setKpis(pct(relevance), pct(grounded), pct(safeScore));

    // logs
    logLine(trace, "run", `mode=${toggleAgent.checked ? "agent" : "rag"} tone=${opts.tone} verbosity=${opts.verbosity}`);
    logLine(trace, "retrieve", retrieved.map(r => `${r.chunk.id}:${r.score.toFixed(3)}`).join(" "));
    if (steps.length){
      for (const s of steps){
        logLine(trace, "agent", `${s.step}: ${s.msg}`);
      }
    }
    logLine(trace, "metrics", `latency_ms=${Math.round(latencyMs)} tokens_in=${inTok} tokens_out=${outTok} cost=${cost.toFixed(6)} rel=${relevance.toFixed(3)} ground=${grounded.toFixed(3)} safe=${safeScore.toFixed(3)}`);

    // output
    pushAssistant(answer.text, { retrieved, showCites: toggleCitations.checked });

    // auto scroll
    chatWindow.scrollTop = chatWindow.scrollHeight;
    runLog.scrollTop = runLog.scrollHeight;
  }

  // ---------- Rendering ----------
  function setStatus(t){
    kbStatus.textContent = t;
  }

  function setPills(lat, cost, qual){
    latencyPill.textContent = "latency: " + lat;
    costPill.textContent = "cost: " + cost;
    qualityPill.textContent = "quality: " + qual;
  }

  function setKpis(rel, ground, safe){
    kpiRel.textContent = rel;
    kpiGround.textContent = ground;
    kpiSafe.textContent = safe;
  }

  function renderChunks(){
    const q = (chunkSearch.value || "").trim().toLowerCase();
    const list = state.chunks.filter(ch => {
      if (!q) return true;
      return ch.title.toLowerCase().includes(q) || ch.text.toLowerCase().includes(q) || ch.id.toLowerCase().includes(q);
    });

    chunkList.innerHTML = "";
    if (!list.length){
      chunkList.innerHTML = `<div class="muted">No chunks yet. Build the index first.</div>`;
      kbChunks.textContent = `${state.chunks.length} chunks`;
      return;
    }

    for (const ch of list.slice(0, 80)){
      const el = document.createElement("div");
      el.className = "chunk";
      el.innerHTML = `
        <div class="chunkTop">
          <div class="mono">${escapeHtml(ch.id)}</div>
          <span class="badge">${escapeHtml(ch.title)}</span>
        </div>
        <div class="chunkText">${escapeHtml(ch.text)}</div>
      `;
      chunkList.appendChild(el);
    }
    kbChunks.textContent = `${state.chunks.length} chunks`;
  }

  function pushUser(text){
    const el = document.createElement("div");
    el.className = "msg user";
    el.innerHTML = `
      <div class="meta"><span>You</span><span class="mono">${escapeHtml(nowShort())}</span></div>
      <div class="body">${escapeHtml(text)}</div>
    `;
    chatWindow.appendChild(el);
    chatWindow.scrollTop = chatWindow.scrollHeight;
  }

  function pushAssistant(text, extra={}){
    const el = document.createElement("div");
    el.className = "msg";
    const time = nowShort();
    const bodyHtml = formatBody(text);

    let citesHtml = "";
    if (extra.showCites && extra.retrieved && extra.retrieved.length){
      citesHtml = `<div class="cites">` + extra.retrieved.map(r => `
        <div class="cite">
          <div><b>${escapeHtml(r.chunk.title)}</b> <span class="mono">(${escapeHtml(r.chunk.id)})</span></div>
          <div class="muted">score: ${r.score.toFixed(3)} • ${escapeHtml(r.chunk.text.slice(0, 170))}${r.chunk.text.length>170?"…":""}</div>
        </div>
      `).join("") + `</div>`;
    }

    el.innerHTML = `
      <div class="meta"><span>Assistant</span><span class="mono">${escapeHtml(time)}</span></div>
      <div class="body">${bodyHtml}</div>
      ${citesHtml}
    `;
    chatWindow.appendChild(el);
    chatWindow.scrollTop = chatWindow.scrollHeight;
  }

  function logLine(trace, kind, msg){
    const line = `[${nowShort()}] ${trace} ${kind}: ${msg}`;
    state.logs.push({ts: nowIso(), trace, kind, msg});
    runLog.textContent += (runLog.textContent ? "\n" : "") + line;
  }

  function exportLogs(){
    const payload = {
      exportedAt: nowIso(),
      logs: state.logs
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {type:"application/json"});
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "octo-ai-platform-logs.json";
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(()=>URL.revokeObjectURL(url), 1000);
  }

  function nowShort(){
    const d = new Date();
    const hh = String(d.getHours()).padStart(2,"0");
    const mm = String(d.getMinutes()).padStart(2,"0");
    return `${hh}:${mm}`;
  }

  function escapeHtml(s){
    return (s||"").replace(/[&<>"']/g, (c) => ({
      "&":"&amp;",
      "<":"&lt;",
      ">":"&gt;",
      "\"":"&quot;",
      "'":"&#039;"
    }[c]));
  }

  function formatBody(s){
    const safe = escapeHtml(s);
    // bullets + newlines to <br>
    return safe
      .replace(/\n/g, "<br>")
      .replace(/•/g, "<span class=\"mono\">•</span>");
  }

  // ---------- Nebula background ----------
  const canvas = $("#nebula");
  const ctx = canvas.getContext("2d", {alpha:true});
  let W=0,H=0,stars=[];
  function resize(){
    W = canvas.width = Math.floor(window.innerWidth * devicePixelRatio);
    H = canvas.height = Math.floor(window.innerHeight * devicePixelRatio);
    canvas.style.width = window.innerWidth + "px";
    canvas.style.height = window.innerHeight + "px";
    stars = Array.from({length: 140}, () => ({
      x: Math.random()*W,
      y: Math.random()*H,
      r: (Math.random()*1.4 + 0.3) * devicePixelRatio,
      a: Math.random()*0.6 + 0.15,
      vx: (Math.random()*0.14 + 0.02) * devicePixelRatio,
      vy: (Math.random()*0.10 + 0.02) * devicePixelRatio
    }));
  }
  window.addEventListener("resize", resize);
  resize();

  function draw(){
    ctx.clearRect(0,0,W,H);
    // subtle fog
    const g = ctx.createRadialGradient(W*0.2,H*0.2,0, W*0.2,H*0.2, W*0.9);
    g.addColorStop(0, "rgba(124,92,255,0.10)");
    g.addColorStop(0.5, "rgba(0,229,255,0.06)");
    g.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = g;
    ctx.fillRect(0,0,W,H);

    for (const s of stars){
      s.x += s.vx; s.y += s.vy;
      if (s.x > W+10) s.x = -10;
      if (s.y > H+10) s.y = -10;

      ctx.beginPath();
      ctx.fillStyle = `rgba(234,240,255,${s.a})`;
      ctx.arc(s.x, s.y, s.r, 0, Math.PI*2);
      ctx.fill();
    }
    requestAnimationFrame(draw);
  }
  draw();

  // ---------- Boot ----------
  pushAssistant("Hi, I’m the demo assistant. Start by clicking “Build index” on the left.");
  kbChunks.textContent = "0 chunks";
  setKpis("—","—","—");
  setPills("—","—","—");

})();