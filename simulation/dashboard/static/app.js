(() => {
  "use strict";

  const canvas = document.getElementById("warehouse-canvas");
  const ctx = canvas.getContext("2d");
  const trendCanvas = document.getElementById("trend-canvas");
  const trendCtx = trendCanvas.getContext("2d");

  const CELL_COLORS = {
    aisle: "#151e30",
    rack: "#2a3954",
    passing_bay: "#1d3247",
    picking_station: "#134e4a",
    charging_station: "#3b1d5e",
    obstacle: "#05080f",
  };

  const STATUS_COLORS = {
    idle: "#38bdf8",
    moving_to_pickup: "#f59e0b",
    carrying: "#22c55e",
    moving_to_charge: "#c084fc",
    charging: "#a855f7",
    waiting: "#fb7185",
    deadlocked: "#ef4444",
    broken: "#dc2626",
  };

  let staticMap = null; // { name, width, height, cells }
  let currState = null;
  let prevRobots = new Map();
  let lastTickTime = performance.now();
  let activeTool = "inspect";
  let selectedRobotId = null;
  let logFilter = "all";
  let allEvents = [];
  let seenEventKeys = new Set();
  let trendHistory = []; // { tick, throughput, waitPct }
  let cellSize = 32;
  let ws = null;

  function escapeHtml(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  // --- API Helpers ---
  async function apiGet(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(await res.text());
    return res.json();
  }

  async function apiPost(url, body) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      const txt = await res.text();
      alert("İşlem hatası: " + txt);
      throw new Error(txt);
    }
    return res.json();
  }

  // --- Populate Options ---
  function fillSelect(id, items, getVal = (x) => x, getLbl = (x) => x) {
    const sel = document.getElementById(id);
    sel.innerHTML = "";
    for (const item of items) {
      const opt = document.createElement("option");
      opt.value = getVal(item);
      opt.textContent = getLbl(item);
      sel.appendChild(opt);
    }
  }

  function syncConfigForm(cfg) {
    if (!cfg) return;
    if (cfg.map_path) document.getElementById("cfg-map").value = cfg.map_path;
    if (cfg.num_robots != null) document.getElementById("cfg-robots").value = cfg.num_robots;
    if (cfg.seed != null) document.getElementById("cfg-seed").value = cfg.seed;
    if (cfg.order_profile) document.getElementById("cfg-order-profile").value = cfg.order_profile;
    if (cfg.order_base_rate != null) document.getElementById("cfg-order-rate").value = cfg.order_base_rate;
    if (cfg.planner) document.getElementById("cfg-planner").value = cfg.planner;
    if (cfg.allocator) document.getElementById("cfg-allocator").value = cfg.allocator;
    if (cfg.scheduling_mode) document.getElementById("cfg-mode").value = cfg.scheduling_mode;
    if (cfg.charging_policy) document.getElementById("cfg-charging").value = cfg.charging_policy;
    document.getElementById("cfg-deadlock").checked = Boolean(cfg.enable_deadlock_recovery);
    document.getElementById("cfg-turn").checked = Boolean(cfg.enable_turn_penalty);
  }

  // --- State Application ---
  function applyPayload(data) {
    if (data.type === "pong") return;

    if (data.warehouse && data.warehouse.cells) {
      staticMap = data.warehouse;
      allEvents = [];
      seenEventKeys.clear();
      trendHistory = [];
      prevRobots.clear();
      resizeCanvas();
    }

    if (currState && currState.robots) {
      prevRobots.clear();
      for (const r of currState.robots) {
        prevRobots.set(r.id, { x: r.x, y: r.y });
      }
    }

    currState = data;
    lastTickTime = performance.now();

    if (data.active_config) syncConfigForm(data.active_config);
    updateKPIs(data);
    updateActiveFaults(data.active_faults || []);
    updateSelectedRobotInfo();

    if (Array.isArray(data.events) && data.events.length > 0) {
      let added = false;
      for (const ev of data.events) {
        const key = `${ev.tick}|${ev.category}|${(ev.actors || []).join(",")}|${ev.reason}`;
        if (seenEventKeys.has(key)) continue;
        seenEventKeys.add(key);
        allEvents.push(ev);
        added = true;
      }
      if (allEvents.length > 400) {
        allEvents = allEvents.slice(-400);
        seenEventKeys = new Set(
          allEvents.map((e) => `${e.tick}|${e.category}|${(e.actors || []).join(",")}|${e.reason}`)
        );
      }
      if (added) renderEventLog();
    } else if (data.type === "init") {
      renderEventLog();
    }

    if (data.kpis) {
      const last = trendHistory[trendHistory.length - 1];
      if (!last || last.tick !== data.tick) {
        trendHistory.push({
          tick: data.tick,
          throughput: data.kpis.throughput_per_1000 || 0,
          waitPct: (data.kpis.wait_ratio || 0) * 100,
        });
        if (trendHistory.length > 200) trendHistory.shift();
        drawTrendChart();
      }
    }
  }

  function updateKPIs(data) {
    const k = data.kpis || {};
    document.getElementById("tick-val").textContent = data.tick ?? 0;
    document.getElementById("horizon-val").textContent = data.horizon_ticks ?? 200;
    document.getElementById("kpi-throughput").textContent = (k.throughput_per_1000 ?? 0).toFixed(1);
    const activeOrders = (k.total_orders ?? 0) - (k.completed_orders ?? 0);
    document.getElementById("kpi-orders").textContent = `${k.completed_orders ?? 0} / ${activeOrders}`;
    document.getElementById("kpi-wait").textContent = `${((k.wait_ratio ?? 0) * 100).toFixed(1)}%`;
    document.getElementById("kpi-tardiness").textContent = (k.mean_tardiness ?? 0).toFixed(1);
    document.getElementById("kpi-energy").textContent = (k.energy_per_order_wh ?? 0).toFixed(1);
    document.getElementById("kpi-fairness").textContent = (k.jain_fairness_index ?? 0).toFixed(2);
    document.getElementById("kpi-crises").textContent = `${k.deadlock_count ?? 0} / ${k.battery_depletion_count ?? 0}`;
    const p95 = k.latency_ms && k.latency_ms.p95_ms != null ? k.latency_ms.p95_ms : 0;
    document.getElementById("kpi-latency").textContent = p95.toFixed(2);

    if (data.tps != null) {
      document.getElementById("speed-label").textContent = Math.round(data.tps);
      document.getElementById("speed-slider").value = Math.round(data.tps);
    }
  }

  function updateActiveFaults(faults) {
    const box = document.getElementById("active-faults-list");
    box.innerHTML = "";
    for (const f of faults) {
      const div = document.createElement("div");
      div.className = "fault-item";
      const target = f.robot_id || (f.blocked_cells || []).map((c) => `(${c[0]},${c[1]})`).join(",");
      div.innerHTML = `<span><strong>${escapeHtml((f.fault_type || "").toUpperCase())}</strong> ${escapeHtml(target)}</span>`;
      const btn = document.createElement("button");
      btn.className = "btn btn-xs";
      btn.textContent = "Kurtar";
      btn.onclick = () => apiPost("/api/fault/recover", { fault_id: f.fault_id });
      div.appendChild(btn);
      box.appendChild(div);
    }
  }

  function updateSelectedRobotInfo() {
    const box = document.getElementById("selected-info");
    if (!selectedRobotId || !currState) {
      box.textContent = "Bir robota tıklayarak detaylarını görün veya arıza enjekte edin.";
      return;
    }
    const r = (currState.robots || []).find((x) => x.id === selectedRobotId);
    if (!r) {
      box.textContent = "Seçili robot bulunamadı.";
      return;
    }
    box.innerHTML = `
      <strong>${escapeHtml(r.id)}</strong> · Durum: <strong>${escapeHtml(r.status)}</strong><br/>
      Konum: (${r.x}, ${r.y}) · Yön: ${escapeHtml(r.orientation)}<br/>
      Batarya: <strong>${r.battery_soc.toFixed(1)}%</strong> · Yük: ${r.load_weight.toFixed(1)} kg<br/>
      Aktif Sipariş: ${escapeHtml(r.active_order_id || "-")} · Yavaşlama: ${r.is_degraded ? "EVET" : "Hayır"}
    `;
  }

  function renderEventLog() {
    const container = document.getElementById("event-log");
    container.innerHTML = "";
    const filtered = logFilter === "all"
      ? allEvents
      : allEvents.filter((e) => e.category === logFilter);
    const recent = filtered.slice(-120).reverse();
    for (const ev of recent) {
      const div = document.createElement("div");
      const safeCat = escapeHtml((ev.category || "").toLowerCase().replace(/[^a-z0-9_]/g, ""));
      div.className = `log-entry cat-${safeCat}`;
      div.innerHTML = `
        <div class="log-meta">
          <span>t=${Number(ev.tick) || 0} · ${escapeHtml((ev.category || "").toUpperCase())}</span>
          <span>${escapeHtml((ev.actors || []).join(", "))}</span>
        </div>
        <div>${escapeHtml(ev.reason)}</div>
      `;
      container.appendChild(div);
    }
  }

  // --- Canvas Sizing & 60 FPS Rendering ---
  function resizeCanvas() {
    if (!staticMap) return;
    const wrap = canvas.parentElement;
    const maxW = Math.max(320, wrap.clientWidth - 20);
    const maxH = Math.max(320, wrap.clientHeight - 20);
    cellSize = Math.max(14, Math.min(40, Math.floor(Math.min(maxW / staticMap.width, maxH / staticMap.height))));
    canvas.width = staticMap.width * cellSize;
    canvas.height = staticMap.height * cellSize;
  }

  function drawWarehouse() {
    requestAnimationFrame(drawWarehouse);
    if (!staticMap || !currState) return;

    const w = staticMap.width;
    const h = staticMap.height;
    const cs = cellSize;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // 1. Base grid
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const ctype = staticMap.cells[y][x];
        ctx.fillStyle = CELL_COLORS[ctype] || "#151e30";
        ctx.fillRect(x * cs, y * cs, cs, cs);
        ctx.strokeStyle = "rgba(148, 163, 184, 0.08)";
        ctx.strokeRect(x * cs, y * cs, cs, cs);

        if (ctype === "rack") {
          ctx.fillStyle = "rgba(148, 163, 184, 0.16)";
          ctx.fillRect(x * cs + 3, y * cs + 3, cs - 6, cs - 6);
        }
      }
    }

    // 2. Corridor congestion heatmap
    if (document.getElementById("layer-heatmap").checked && currState.heatmap) {
      const visits = currState.heatmap.visits || [];
      const waits = currState.heatmap.waits || [];
      let maxVal = 1;
      for (const [, , c] of visits) if (c > maxVal) maxVal = c;
      for (const [, , c] of waits) if (c * 2 > maxVal) maxVal = c * 2;

      for (const [x, y, c] of visits) {
        const intensity = Math.min(1, c / maxVal);
        ctx.fillStyle = `rgba(245, 158, 11, ${0.12 + intensity * 0.35})`;
        ctx.fillRect(x * cs + 1, y * cs + 1, cs - 2, cs - 2);
      }
      for (const [x, y, c] of waits) {
        const intensity = Math.min(1, (c * 2) / maxVal);
        ctx.fillStyle = `rgba(239, 68, 68, ${0.18 + intensity * 0.48})`;
        ctx.fillRect(x * cs + 1, y * cs + 1, cs - 2, cs - 2);
      }
    }

    // 3. Blocked cells (hazard stripes)
    for (const [bx, by] of currState.blocked_cells || []) {
      ctx.fillStyle = "rgba(239, 68, 68, 0.42)";
      ctx.fillRect(bx * cs + 1, by * cs + 1, cs - 2, cs - 2);
      ctx.strokeStyle = "#f87171";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(bx * cs + 3, by * cs + 3);
      ctx.lineTo((bx + 1) * cs - 3, (by + 1) * cs - 3);
      ctx.moveTo((bx + 1) * cs - 3, by * cs + 3);
      ctx.lineTo(bx * cs + 3, (by + 1) * cs - 3);
      ctx.stroke();
      ctx.lineWidth = 1;
    }

    // 4. Station labels & queue badges
    if (document.getElementById("layer-stations").checked) {
      for (const st of currState.stations || []) {
        const sx = st.x * cs;
        const sy = st.y * cs;
        const isCharge = st.type === "charging_station";
        ctx.strokeStyle = isCharge ? "#c084fc" : "#2dd4bf";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(sx + 1.5, sy + 1.5, cs - 3, cs - 3);
        ctx.lineWidth = 1;

        ctx.fillStyle = "#e2e8f0";
        ctx.font = `bold ${Math.max(8, Math.floor(cs * 0.30))}px sans-serif`;
        ctx.textAlign = "center";
        ctx.fillText(st.id, sx + cs / 2, sy + cs * 0.42);

        const qLen = (st.queue || []).length;
        const activeLen = (st.active_robots || []).length;
        ctx.fillStyle = qLen > 0 ? "#fbbf24" : "#94a3b8";
        ctx.font = `${Math.max(7, Math.floor(cs * 0.25))}px sans-serif`;
        ctx.fillText(`${activeLen}/${st.capacity}${qLen > 0 ? ` Q:${qLen}` : ""}`, sx + cs / 2, sy + cs * 0.82);
      }
    }

    // Interpolation factor for 60 FPS smooth motion
    const tickIntervalMs = 1000 / Math.max(0.5, currState.tps || 6);
    const alpha = currState.running
      ? Math.min(1, (performance.now() - lastTickTime) / tickIntervalMs)
      : 1;

    const robotScreenPos = new Map();
    for (const r of currState.robots || []) {
      const prev = prevRobots.get(r.id) || { x: r.x, y: r.y };
      const ix = prev.x + (r.x - prev.x) * alpha;
      const iy = prev.y + (r.y - prev.y) * alpha;
      robotScreenPos.set(r.id, { cx: (ix + 0.5) * cs, cy: (iy + 0.5) * cs });
    }

    // 5. Active Space-Time paths
    if (document.getElementById("layer-paths").checked) {
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 2;
      for (const r of currState.robots || []) {
        if (!r.path || r.path.length < 2) continue;
        ctx.strokeStyle = (STATUS_COLORS[r.status] || "#38bdf8") + "aa";
        ctx.beginPath();
        const startPos = robotScreenPos.get(r.id);
        ctx.moveTo(startPos.cx, startPos.cy);
        for (let i = 1; i < Math.min(r.path.length, 18); i++) {
          ctx.lineTo((r.path[i][0] + 0.5) * cs, (r.path[i][1] + 0.5) * cs);
        }
        ctx.stroke();
      }
      ctx.restore();
    }

    // 6. Wait-For Graph arrows
    if (document.getElementById("layer-waitfor").checked && currState.wait_for) {
      for (const [u, v] of currState.wait_for.edges || []) {
        const pu = robotScreenPos.get(u);
        const pv = robotScreenPos.get(v);
        if (!pu || !pv) continue;
        drawArrow(pu.cx, pu.cy, pv.cx, pv.cy, "#ef4444");
      }
    }

    // 7. Robots + battery bars
    const showBattery = document.getElementById("layer-battery").checked;
    const rad = cs * 0.34;
    for (const r of currState.robots || []) {
      const pos = robotScreenPos.get(r.id);
      const color = STATUS_COLORS[r.status] || "#38bdf8";

      // Broken / selected halo
      if (r.status === "broken" || r.id === selectedRobotId) {
        ctx.beginPath();
        ctx.arc(pos.cx, pos.cy, rad + 4, 0, Math.PI * 2);
        ctx.strokeStyle = r.status === "broken" ? "#ef4444" : "#38bdf8";
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.lineWidth = 1;
      }

      // Robot body
      ctx.beginPath();
      ctx.arc(pos.cx, pos.cy, rad, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.strokeStyle = "#0b1120";
      ctx.lineWidth = 1.5;
      ctx.stroke();

      // Label
      ctx.fillStyle = "#0b1120";
      ctx.font = `bold ${Math.max(8, Math.floor(cs * 0.28))}px sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(r.id.replace("R", ""), pos.cx, pos.cy);
      ctx.textBaseline = "alphabetic";

      // Battery bar
      if (showBattery) {
        const bw = cs * 0.72;
        const bh = Math.max(3, cs * 0.12);
        const bx = pos.cx - bw / 2;
        const by = pos.cy + rad + 2;
        ctx.fillStyle = "#0f172a";
        ctx.fillRect(bx, by, bw, bh);
        const pct = Math.max(0, Math.min(100, r.battery_soc)) / 100;
        ctx.fillStyle = pct > 0.4 ? "#22c55e" : pct > 0.2 ? "#f59e0b" : "#ef4444";
        ctx.fillRect(bx, by, bw * pct, bh);
      }
    }
  }

  function drawArrow(x1, y1, x2, y2, color) {
    const angle = Math.atan2(y2 - y1, x2 - x1);
    const head = 7;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - head * Math.cos(angle - Math.PI / 6), y2 - head * Math.sin(angle - Math.PI / 6));
    ctx.lineTo(x2 - head * Math.cos(angle + Math.PI / 6), y2 - head * Math.sin(angle + Math.PI / 6));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function drawTrendChart() {
    const w = trendCanvas.clientWidth || 500;
    trendCanvas.width = w;
    const h = trendCanvas.height;
    trendCtx.clearRect(0, 0, w, h);

    if (trendHistory.length < 2) return;
    const maxTp = Math.max(10, ...trendHistory.map((d) => d.throughput));

    // Throughput line (green)
    trendCtx.strokeStyle = "#22c55e";
    trendCtx.lineWidth = 2;
    trendCtx.beginPath();
    trendHistory.forEach((d, i) => {
      const x = (i / (trendHistory.length - 1)) * w;
      const y = h - 6 - (d.throughput / maxTp) * (h - 12);
      if (i === 0) trendCtx.moveTo(x, y);
      else trendCtx.lineTo(x, y);
    });
    trendCtx.stroke();

    // Wait ratio line (amber, 0-100%)
    trendCtx.strokeStyle = "#f59e0b";
    trendCtx.lineWidth = 1.6;
    trendCtx.beginPath();
    trendHistory.forEach((d, i) => {
      const x = (i / (trendHistory.length - 1)) * w;
      const y = h - 6 - (Math.min(100, d.waitPct) / 100) * (h - 12);
      if (i === 0) trendCtx.moveTo(x, y);
      else trendCtx.lineTo(x, y);
    });
    trendCtx.stroke();
  }

  // --- Canvas Interaction ---
  canvas.addEventListener("click", async (evt) => {
    if (!staticMap || !currState) return;
    const rect = canvas.getBoundingClientRect();
    const cx = Math.floor(((evt.clientX - rect.left) * (canvas.width / rect.width)) / cellSize);
    const cy = Math.floor(((evt.clientY - rect.top) * (canvas.height / rect.height)) / cellSize);
    if (cx < 0 || cy < 0 || cx >= staticMap.width || cy >= staticMap.height) return;

    const clickedRobot = (currState.robots || []).find((r) => r.x === cx && r.y === cy);

    if (activeTool === "inspect") {
      selectedRobotId = clickedRobot ? clickedRobot.id : null;
      updateSelectedRobotInfo();
      return;
    }

    if (activeTool === "breakdown") {
      if (!clickedRobot) return;
      selectedRobotId = clickedRobot.id;
      await apiPost("/api/fault/breakdown", { robot_id: clickedRobot.id, duration_ticks: 40 });
      return;
    }

    if (activeTool === "degraded") {
      if (!clickedRobot) return;
      selectedRobotId = clickedRobot.id;
      await apiPost("/api/fault/degraded", { robot_id: clickedRobot.id, speed_divisor: 2, duration_ticks: 50 });
      return;
    }

    if (activeTool === "aisle_block") {
      await apiPost("/api/fault/aisle_block", { cells: [[cx, cy]], duration_ticks: 40 });
    }
  });

  // --- Wire UI Controls ---
  document.getElementById("btn-play").onclick = () => apiPost("/api/control", { action: "play" });
  document.getElementById("btn-pause").onclick = () => apiPost("/api/control", { action: "pause" });
  document.getElementById("btn-step").onclick = () => apiPost("/api/control", { action: "step" });
  document.getElementById("btn-reset").onclick = () => apiPost("/api/control", { action: "reset" });

  document.getElementById("speed-slider").oninput = (e) => {
    document.getElementById("speed-label").textContent = Number(e.target.value);
  };
  document.getElementById("speed-slider").onchange = (e) => {
    const val = Number(e.target.value);
    document.getElementById("speed-label").textContent = val;
    apiPost("/api/control", { action: "set_speed", tps: val });
  };

  document.getElementById("btn-apply-cfg").onclick = () => {
    apiPost("/api/configure", {
      map_path: document.getElementById("cfg-map").value,
      num_robots: Number(document.getElementById("cfg-robots").value),
      seed: Number(document.getElementById("cfg-seed").value),
      order_profile: document.getElementById("cfg-order-profile").value,
      order_base_rate: Number(document.getElementById("cfg-order-rate").value),
      planner: document.getElementById("cfg-planner").value,
      allocator: document.getElementById("cfg-allocator").value,
      scheduling_mode: document.getElementById("cfg-mode").value,
      charging_policy: document.getElementById("cfg-charging").value,
      enable_deadlock_recovery: document.getElementById("cfg-deadlock").checked,
      enable_turn_penalty: document.getElementById("cfg-turn").checked,
    });
  };

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.onclick = () => apiPost("/api/configure", { preset: btn.dataset.preset });
  });

  document.querySelectorAll(".tool-btn").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll(".tool-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activeTool = btn.dataset.tool;
    };
  });

  document.querySelectorAll("#log-filters .pill").forEach((pill) => {
    pill.onclick = () => {
      document.querySelectorAll("#log-filters .pill").forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      logFilter = pill.dataset.cat;
      renderEventLog();
    };
  });

  document.getElementById("btn-clear-log").onclick = () => {
    allEvents = [];
    renderEventLog();
  };

  window.addEventListener("resize", () => {
    resizeCanvas();
    drawTrendChart();
  });

  // --- WebSocket Connection ---
  function connectWS() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws`);
    const pill = document.getElementById("ws-status");

    ws.onopen = () => {
      pill.textContent = "Canlı Bağlı";
      pill.className = "ws-pill online";
    };
    ws.onmessage = (evt) => {
      try {
        applyPayload(JSON.parse(evt.data));
      } catch (err) {
        console.error("WS parse error:", err);
      }
    };
    ws.onclose = () => {
      pill.textContent = "Yeniden Bağlanıyor...";
      pill.className = "ws-pill offline";
      setTimeout(connectWS, 1500);
    };
  }

  // --- Bootstrap ---
  async function init() {
    const opts = await apiGet("/api/options");
    fillSelect("cfg-map", opts.maps, (m) => m.path, (m) => m.label);
    fillSelect("cfg-planner", opts.planners);
    fillSelect("cfg-allocator", opts.allocators);
    fillSelect("cfg-mode", opts.scheduling_modes);
    fillSelect("cfg-charging", opts.charging_policies);
    fillSelect("cfg-order-profile", opts.order_profiles);
    syncConfigForm(opts.active_config);

    connectWS();
    requestAnimationFrame(drawWarehouse);
  }

  init().catch((e) => console.error(e));
})();
