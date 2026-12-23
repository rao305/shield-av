/* Closed-loop replay viewer. Plain JavaScript, no external dependencies. */
(function () {
  "use strict";

  const STEPS = 60;
  const START_TIMESTEP = 49;
  const PLANNER_LABELS = {
    pure_learned: "Pure Learned",
    learned_plus_shield: "Learned + Safety Shield",
    rule_based: "Rule-Based",
    log_replay_ego: "Logged AV",
  };
  const PLANNER_ORDER = ["pure_learned", "learned_plus_shield", "rule_based", "log_replay_ego"];
  const EGO_COLORS = {
    pure_learned: "#60a5fa",
    learned_plus_shield: "#34d399",
    rule_based: "#f59e0b",
    log_replay_ego: "#cbd5e1",
  };
  const AGENT_COLORS = {
    vehicle: "#64748b",
    bus: "#5b6b82",
    pedestrian: "#f472b6",
    cyclist: "#a3e635",
    motorcyclist: "#a3e635",
    riderless_bicycle: "#a3e635",
    static: "#94a3b8",
    construction: "#fb923c",
    unknown: "#64748b",
  };
  const CATEGORY_LABELS = {
    collision_avoided_lead: "Collision avoided: lead vehicle",
    collision_avoided_crossing: "Collision avoided: crossing vehicle",
    collision_avoided_side: "Collision avoided: side vehicle",
    off_road_avoided: "Off-road prevented",
    safe_high_progress: "Safe, high progress",
    reactive_vs_log_replay: "Reactive vs. log-replay traffic",
    shield_failure: "Shield failure case",
  };

  const state = {
    manifest: [],
    cache: new Map(),
    replay: null,
    index: 0,
    step: 0,
    playing: false,
    speed: 1,
    zoom: 1,
    pan: [0, 0],
    left: "pure_learned",
    right: "learned_plus_shield",
    layout: "split",
    traffic: "primary",
    camera: "fit",
    lastFrame: 0,
    accum: 0,
  };

  const $ = (id) => document.getElementById(id);
  const ui = {
    scenario: $("scenario"), traffic: $("traffic"), layout: $("layout"),
    leftPlanner: $("leftPlanner"), rightPlanner: $("rightPlanner"), camera: $("camera"),
    stage: $("stage"), canvasL: $("canvasL"), canvasR: $("canvasR"),
    titleL: $("titleL"), titleR: $("titleR"), badgesL: $("badgesL"), badgesR: $("badgesR"),
    play: $("play"), back: $("back"), fwd: $("fwd"), scrub: $("scrub"), clock: $("clock"),
    speed: $("speed"), zoom: $("zoom"), telemetry: $("telemetry"), outcome: $("outcome"),
    scenarioInfo: $("scenarioInfo"), timeLabel: $("timeLabel"), teleL: $("teleL"), teleR: $("teleR"),
    loadError: $("loadError"),
  };

  // ---------------------------------------------------------------- data

  async function loadJSON(path) {
    const res = await fetch(path);
    if (!res.ok) throw new Error("Failed to load " + path + " (HTTP " + res.status + ")");
    return res.json();
  }

  function view() {
    const r = state.replay;
    if (!r) return null;
    if (state.traffic === "other" && r.other_mode) {
      return { mode: r.other_mode.traffic_mode, planners: r.other_mode.planners, tracks: r.other_mode.agent_tracks };
    }
    return { mode: r.traffic_mode, planners: r.planners, tracks: r.agent_tracks };
  }

  function modeName(mode) {
    return mode === "reactive" ? "Reactive" : "Log replay";
  }

  // ---------------------------------------------------------------- geometry

  function boxCorners(x, y, heading, length, width) {
    const c = Math.cos(heading), s = Math.sin(heading);
    const hl = length / 2, hw = width / 2;
    return [
      [x + hl * c - hw * s, y + hl * s + hw * c],
      [x + hl * c + hw * s, y + hl * s - hw * c],
      [x - hl * c + hw * s, y - hl * s - hw * c],
      [x - hl * c - hw * s, y - hl * s + hw * c],
    ];
  }

  function fitBounds(r, v) {
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    const add = (x, y) => {
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
    };
    for (const name of PLANNER_ORDER) {
      const p = v.planners[name];
      if (!p) continue;
      for (let k = 0; k <= STEPS; k++) add(p.ego.x[k], p.ego.y[k]);
    }
    const pad = 14;
    return { minX: minX - pad, minY: minY - pad, maxX: maxX + pad, maxY: maxY + pad };
  }

  function makeTransform(canvas, bounds, focus) {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    const bw = bounds.maxX - bounds.minX, bh = bounds.maxY - bounds.minY;
    let scale = Math.min(w / bw, h / bh) * state.zoom;
    let cx = (bounds.minX + bounds.maxX) / 2, cy = (bounds.minY + bounds.maxY) / 2;
    if (state.camera === "follow" && focus) {
      scale = Math.min(w, h) / 70 * state.zoom;
      cx = focus[0];
      cy = focus[1];
    }
    const ox = state.pan[0], oy = state.pan[1];
    return {
      scale,
      toScreen: (x, y) => [w / 2 + (x - cx) * scale + ox, h / 2 - (y - cy) * scale + oy],
      w, h,
    };
  }

  // ---------------------------------------------------------------- drawing

  function polygon(ctx, tf, pts, close) {
    ctx.beginPath();
    pts.forEach((p, i) => {
      const [sx, sy] = tf.toScreen(p[0], p[1]);
      if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
    });
    if (close) ctx.closePath();
  }

  function drawMap(ctx, tf, map, logged) {
    ctx.fillStyle = "#1c2a3d";
    ctx.strokeStyle = "#3b4d68";
    ctx.lineWidth = 1;
    for (const area of map.drivable_areas) {
      polygon(ctx, tf, area, true);
      ctx.fill();
      ctx.stroke();
    }
    ctx.fillStyle = "rgba(148, 163, 184, 0.10)";
    ctx.strokeStyle = "rgba(226, 232, 240, 0.28)";
    for (const cw of map.pedestrian_crossings) {
      polygon(ctx, tf, cw, true);
      ctx.fill();
      ctx.stroke();
    }
    ctx.strokeStyle = "#31415a";
    ctx.lineWidth = 1;
    for (const b of map.lane_boundaries) {
      polygon(ctx, tf, b, false);
      ctx.stroke();
    }
    ctx.strokeStyle = "#5d6f8a";
    ctx.setLineDash([5, 6]);
    for (const lane of map.lane_centerlines) {
      polygon(ctx, tf, lane.xy, false);
      ctx.stroke();
    }
    ctx.setLineDash([]);
    // Logged AV route: the reference path of the rollout (timesteps 49..109).
    const route = [];
    for (let k = START_TIMESTEP; k < logged.x.length; k++) route.push([logged.x[k], logged.y[k]]);
    ctx.strokeStyle = "rgba(34, 211, 238, 0.75)";
    ctx.lineWidth = 2.2;
    polygon(ctx, tf, route, false);
    ctx.stroke();
  }

  function drawBox(ctx, tf, corners, fill, stroke, lineWidth) {
    polygon(ctx, tf, corners, true);
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.strokeStyle = stroke;
    ctx.lineWidth = lineWidth;
    ctx.stroke();
  }

  function agentVelocity(frames, k, id) {
    const find = (kk) => (frames[kk] || []).find((a) => a[0] === id);
    const a = find(k);
    if (!a) return null;
    const prev = k > 0 ? find(k - 1) : null;
    const next = k < STEPS ? find(k + 1) : null;
    let vx = 0, vy = 0;
    if (prev && next) { vx = (next[1] - prev[1]) / 0.2; vy = (next[2] - prev[2]) / 0.2; }
    else if (next) { vx = (next[1] - a[1]) / 0.1; vy = (next[2] - a[2]) / 0.1; }
    else if (prev) { vx = (a[1] - prev[1]) / 0.1; vy = (a[2] - prev[2]) / 0.1; }
    return [vx, vy];
  }

  function drawAgents(ctx, tf, v, planner, k) {
    const frames = planner.agents;
    const tracks = new Map(v.tracks.map((t) => [t.id, t]));
    for (const a of frames[k]) {
      const [id, x, y, heading, reactive] = a;
      const t = tracks.get(id) || { type: "unknown", length: 4.7, width: 2.0 };
      const corners = boxCorners(x, y, heading, t.length, t.width);
      const color = AGENT_COLORS[t.type] || AGENT_COLORS.unknown;
      drawBox(ctx, tf, corners, color + "cc", reactive ? "#fbbf24" : "#94a3b8", reactive ? 1.8 : 1);
      // Heading tick from the box center to the front edge.
      const [cx, cy] = tf.toScreen(x, y);
      const fx = x + Math.cos(heading) * t.length / 2, fy = y + Math.sin(heading) * t.length / 2;
      const [fsx, fsy] = tf.toScreen(fx, fy);
      ctx.strokeStyle = "#e2e8f0";
      ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(fsx, fsy); ctx.stroke();
      // Velocity arrow.
      const vel = agentVelocity(frames, k, id);
      if (vel) {
        const sp = Math.hypot(vel[0], vel[1]);
        if (sp > 0.5) {
          const len = Math.min(sp * 0.6, 6);
          const ex = fx + (vel[0] / sp) * len, ey = fy + (vel[1] / sp) * len;
          const [esx, esy] = tf.toScreen(ex, ey);
          ctx.strokeStyle = "#fde68a";
          ctx.lineWidth = 1.4;
          ctx.beginPath(); ctx.moveTo(fsx, fsy); ctx.lineTo(esx, esy); ctx.stroke();
          const ang = Math.atan2(esy - fsy, esx - fsx);
          ctx.fillStyle = "#fde68a";
          ctx.beginPath();
          ctx.moveTo(esx, esy);
          ctx.lineTo(esx - 6 * Math.cos(ang - 0.4), esy - 6 * Math.sin(ang - 0.4));
          ctx.lineTo(esx - 6 * Math.cos(ang + 0.4), esy - 6 * Math.sin(ang + 0.4));
          ctx.closePath();
          ctx.fill();
        }
      }
    }
  }

  function shieldAt(planner, k) {
    if (!planner.shield || k === 0) return null;
    const i = k - 1;
    return {
      intervened: planner.shield.intervened[i],
      reason: planner.shield.reason[i],
      mode: planner.shield.fallback_mode[i],
    };
  }

  function collisionIndex(m) {
    return m.collision && m.collision_step != null ? m.collision_step - START_TIMESTEP : null;
  }

  function offRoadIndex(m) {
    return m.off_road && m.off_road_step != null ? m.off_road_step - START_TIMESTEP : null;
  }

  function drawPath(ctx, tf, ego, from, to, color, dashed, width) {
    if (to <= from) return;
    const pts = [];
    for (let k = from; k <= to; k++) pts.push([ego.x[k], ego.y[k]]);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dashed ? [4, 5] : []);
    polygon(ctx, tf, pts, false);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  function drawEgo(ctx, tf, r, name, planner, k) {
    const ego = planner.ego;
    const m = planner.metrics;
    const base = EGO_COLORS[name];
    drawPath(ctx, tf, ego, k, STEPS, "rgba(248, 250, 252, 0.45)", true, 1.6);
    // Trail colored by shield state.
    for (let j = 1; j <= k; j++) {
      const sh = shieldAt(planner, j);
      let color = base;
      if (sh && sh.mode === "mrm_emergency_brake") color = "#a78bfa";
      else if (sh && sh.intervened) color = "#f5b324";
      drawPath(ctx, tf, ego, j - 1, j, color, false, 3);
    }
    const sh = shieldAt(planner, k);
    const ci = collisionIndex(m), oi = offRoadIndex(m);
    const hit = (ci != null && k >= ci) || (oi != null && k >= oi);
    let stroke = "#f8fafc", fill = base;
    if (sh && sh.intervened) stroke = sh.mode === "mrm_emergency_brake" ? "#a78bfa" : "#f5b324";
    if (hit) { stroke = "#ef4444"; fill = "#ef4444"; }
    const corners = boxCorners(ego.x[k], ego.y[k], ego.heading[k], r.ego_length, r.ego_width);
    if (sh && sh.intervened && !hit) {
      const halo = boxCorners(ego.x[k], ego.y[k], ego.heading[k], r.ego_length + 1.6, r.ego_width + 1.6);
      polygon(ctx, tf, halo, true);
      ctx.strokeStyle = sh.mode === "mrm_emergency_brake" ? "rgba(167, 139, 250, 0.9)" : "rgba(245, 179, 36, 0.9)";
      ctx.lineWidth = 2;
      ctx.setLineDash([3, 3]);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    drawBox(ctx, tf, corners, fill, stroke, hit || (sh && sh.intervened) ? 2.6 : 1.6);
    const [cx, cy] = tf.toScreen(ego.x[k], ego.y[k]);
    const [fx, fy] = tf.toScreen(
      ego.x[k] + Math.cos(ego.heading[k]) * r.ego_length / 2,
      ego.y[k] + Math.sin(ego.heading[k]) * r.ego_length / 2);
    ctx.strokeStyle = "#0b0f17";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(fx, fy); ctx.stroke();
  }

  function drawMarker(ctx, tf, ego, k, label, color) {
    const [sx, sy] = tf.toScreen(ego.x[k], ego.y[k]);
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.arc(sx, sy, 13, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(sx - 7, sy - 7); ctx.lineTo(sx + 7, sy + 7);
    ctx.moveTo(sx + 7, sy - 7); ctx.lineTo(sx - 7, sy + 7);
    ctx.stroke();
    ctx.font = "700 11px ui-sans-serif, system-ui, sans-serif";
    const w = ctx.measureText(label).width + 10;
    let lx = sx + 17, ly = sy - 22;
    if (lx + w > tf.w - 4) lx = sx - 17 - w;
    if (ly < 4) ly = sy + 14;
    ctx.fillStyle = color;
    ctx.fillRect(lx, ly, w, 17);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(label, lx + 5, ly + 12.5);
  }

  function drawShieldDots(ctx, tf, planner) {
    if (!planner.shield) return;
    for (let k = 1; k <= STEPS; k++) {
      const sh = shieldAt(planner, k);
      if (!sh || !sh.intervened) continue;
      const [sx, sy] = tf.toScreen(planner.ego.x[k], planner.ego.y[k]);
      ctx.fillStyle = sh.mode === "mrm_emergency_brake" ? "#a78bfa" : "#f5b324";
      ctx.beginPath(); ctx.arc(sx, sy, 2.4, 0, Math.PI * 2); ctx.fill();
    }
  }

  function drawScaleBar(ctx, tf) {
    const metres = tf.scale * 10 >= 40 ? 10 : 20;
    const px = metres * tf.scale;
    const x0 = tf.w - px - 14, y0 = tf.h - 16;
    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x0, y0); ctx.lineTo(x0 + px, y0);
    ctx.moveTo(x0, y0 - 4); ctx.lineTo(x0, y0 + 4);
    ctx.moveTo(x0 + px, y0 - 4); ctx.lineTo(x0 + px, y0 + 4);
    ctx.stroke();
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "11px ui-sans-serif, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(metres + " m", x0 + px / 2, y0 - 6);
    ctx.textAlign = "left";
  }

  function drawPane(canvas, name) {
    const r = state.replay, v = view();
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (w === 0 || h === 0) return;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0d1420";
    ctx.fillRect(0, 0, w, h);
    if (!r || !v) return;
    const planner = v.planners[name];
    const k = state.step;
    const bounds = fitBounds(r, v);
    const tf = makeTransform(canvas, bounds, [planner.ego.x[k], planner.ego.y[k]]);
    drawMap(ctx, tf, r.map, r.logged_av);
    drawAgents(ctx, tf, v, planner, k);
    drawEgo(ctx, tf, r, name, planner, k);
    drawShieldDots(ctx, tf, planner);
    const ci = collisionIndex(planner.metrics), oi = offRoadIndex(planner.metrics);
    if (ci != null && k >= ci) {
      const label = planner.metrics.collision_passive ? "COLLISION (passive)" : "COLLISION";
      drawMarker(ctx, tf, planner.ego, ci, label, "#dc2626");
    }
    if (oi != null && k >= oi) drawMarker(ctx, tf, planner.ego, oi, "OFF-ROAD", "#db2777");
    drawScaleBar(ctx, tf);
    ctx.fillStyle = "rgba(203, 213, 225, 0.85)";
    ctx.font = "11px ui-sans-serif, system-ui, sans-serif";
    const tag = modeName(v.mode) + " traffic";
    ctx.font = "11px ui-sans-serif, system-ui, sans-serif";
    const tw = ctx.measureText(tag).width;
    ctx.fillStyle = "rgba(11, 15, 23, 0.8)";
    ctx.fillRect(6, 5, tw + 10, 17);
    ctx.fillStyle = "rgba(203, 213, 225, 0.9)";
    ctx.fillText(tag, 11, 17);
  }

  // ---------------------------------------------------------------- panels

  function fmt(x, digits, unit) {
    if (x == null || !isFinite(x)) return "n/a";
    return x.toFixed(digits) + (unit || "");
  }

  function telemetryFor(planner, k) {
    const s = planner.series;
    const speed = s.speed_m_s[k];
    const accel = k > 0 ? s.accel_lon_m_s2[k - 1] : null;
    const lat = k > 0 ? s.accel_lat_m_s2[k - 1] : null;
    let jerk = null;
    if (k > 1) jerk = (s.accel_lon_m_s2[k - 1] - s.accel_lon_m_s2[k - 2]) / 0.1;
    const agentClr = k > 0 ? s.clearance_m[k - 1] : null;
    const driveClr = k > 0 ? s.drivable_clearance_m[k - 1] : null;
    const sh = shieldAt(planner, k);
    return { speed, accel, lat, jerk, agentClr, driveClr, sh };
  }

  function reasonText(sh) {
    if (!sh) return "n/a";
    if (!sh.intervened) return "passthrough";
    const mode = sh.mode === "mrm_emergency_brake" ? "MRM brake" : sh.mode === "lattice_safe" ? "lattice" : sh.mode;
    return mode + " (" + sh.reason.replace(/_/g, " ").replace(/\+/g, " + ") + ")";
  }

  function outcomeText(m) {
    const parts = [];
    if (m.collision) parts.push(m.collision_passive ? "passive collision" : "at-fault collision");
    if (m.off_road) parts.push("off-road");
    return parts.length ? parts.join(", ") : "safe";
  }

  function renderPanels() {
    const r = state.replay, v = view();
    if (!r || !v) return;
    const k = state.step;
    const names = state.layout === "single" ? [state.left] : [state.left, state.right];
    const ps = names.map((n) => v.planners[n]);
    ui.timeLabel.textContent = "t = " + (k * 0.1).toFixed(1) + " s";
    ui.teleL.textContent = PLANNER_LABELS[names[0]];
    ui.teleR.textContent = names[1] ? PLANNER_LABELS[names[1]] : "";
    ui.teleR.hidden = !names[1];
    const t = ps.map((p) => telemetryFor(p, k));
    const rows = [
      ["Speed", (x) => fmt(x.speed, 2, " m/s")],
      ["Long. accel", (x) => fmt(x.accel, 2, " m/s\u00b2")],
      ["Lat. accel", (x) => fmt(x.lat, 2, " m/s\u00b2")],
      ["Long. jerk", (x) => fmt(x.jerk, 1, " m/s\u00b3")],
      ["Drivable clearance", (x) => fmt(x.driveClr, 2, " m")],
      ["Agent gap", (x) => fmt(x.agentClr, 2, " m")],
      ["Shield", (x, p) => (p.shield ? reasonText(x.sh) : "n/a")],
    ];
    const body = ui.telemetry.querySelector("tbody");
    body.innerHTML = "";
    for (const [label, fn] of rows) {
      const tr = document.createElement("tr");
      const td0 = document.createElement("td");
      td0.textContent = label;
      tr.appendChild(td0);
      t.forEach((x, i) => {
        const td = document.createElement("td");
        td.textContent = fn(x, ps[i]);
        if (label === "Shield" && x.sh && x.sh.intervened) td.className = "hot";
        if (label === "Drivable clearance" && x.driveClr != null && x.driveClr < 0) td.className = "bad";
        if (label === "Agent gap" && x.agentClr != null && x.agentClr <= 0) td.className = "bad";
        tr.appendChild(td);
      });
      body.appendChild(tr);
    }
    const latRow = document.createElement("tr");
    latRow.innerHTML = "<td>Tick latency p50 / p95</td>";
    ps.forEach((p) => {
      const td = document.createElement("td");
      td.textContent = fmt(p.metrics.tick_ms_p50, 2) + " / " + fmt(p.metrics.tick_ms_p95, 2) + " ms";
      latRow.appendChild(td);
    });
    body.appendChild(latRow);

    const ob = ui.outcome.querySelector("tbody");
    ob.innerHTML = "";
    for (const n of PLANNER_ORDER) {
      const p = v.planners[n];
      if (!p) continue;
      const m = p.metrics;
      const tr = document.createElement("tr");
      if (names.includes(n)) tr.className = "sel";
      const coll = m.collision
        ? (m.collision_passive ? "passive" : "at-fault") + " @ " + ((m.collision_step - START_TIMESTEP) * 0.1).toFixed(1) + " s"
        : "none";
      const off = m.off_road ? "@ " + ((m.off_road_step - START_TIMESTEP) * 0.1).toFixed(1) + " s" : "none";
      const cells = [PLANNER_LABELS[n], coll, off, m.route_progress_clipped.toFixed(2)];
      cells.forEach((c, i) => {
        const td = document.createElement("td");
        td.textContent = c;
        if (i === 1) td.className = m.collision ? "bad" : "good";
        if (i === 2) td.className = m.off_road ? "bad" : "good";
        tr.appendChild(td);
      });
      ob.appendChild(tr);
    }

    [[ui.titleL, ui.badgesL, state.left], [ui.titleR, ui.badgesR, state.right]].forEach(([title, badges, n]) => {
      const p = v.planners[n];
      title.textContent = PLANNER_LABELS[n];
      badges.innerHTML = "";
      const m = p.metrics;
      const add = (text, cls) => {
        const b = document.createElement("span");
        b.className = "badge " + cls;
        b.textContent = text;
        badges.appendChild(b);
      };
      const ci = collisionIndex(m), oi = offRoadIndex(m);
      if (ci != null && k >= ci) add(m.collision_passive ? "COLLISION (PASSIVE)" : "COLLISION", "collision");
      if (oi != null && k >= oi) add("OFF-ROAD", "offroad");
      const sh = shieldAt(p, k);
      if (sh && sh.intervened) add("SHIELD INTERVENTION", "shield");
      if (sh && sh.mode === "mrm_emergency_brake") add("MRM FALLBACK", "mrm");
      if (k === STEPS && !m.collision && !m.off_road) add("SAFE", "safe");
    });
  }

  function renderScenarioInfo() {
    const e = state.manifest[state.index];
    const r = state.replay;
    const v = view();
    const fail = e.category === "shield_failure";
    ui.scenarioInfo.innerHTML = "";
    const sid = document.createElement("div");
    sid.className = "sid";
    sid.textContent = e.scenario_id;
    ui.scenarioInfo.appendChild(sid);
    const t1 = document.createElement("span");
    t1.className = "tag" + (fail ? " fail" : "");
    t1.textContent = CATEGORY_LABELS[e.category] || e.category;
    const t2 = document.createElement("span");
    t2.className = "tag";
    t2.textContent = r ? r.city : e.city;
    const t3 = document.createElement("span");
    t3.className = "tag";
    t3.textContent = v ? modeName(v.mode) + " traffic" : "";
    ui.scenarioInfo.append(t1, t2, t3);
    const note = document.createElement("p");
    note.className = "note";
    note.textContent = e.note.charAt(0).toUpperCase() + e.note.slice(1) + ".";
    ui.scenarioInfo.appendChild(note);
  }

  function render() {
    drawPane(ui.canvasL, state.left);
    if (state.layout === "split") drawPane(ui.canvasR, state.right);
    renderPanels();
    ui.scrub.value = String(state.step);
    ui.clock.textContent = (state.step * 0.1).toFixed(1) + " s";
    ui.play.textContent = state.playing ? "Pause" : "Play";
  }

  // ---------------------------------------------------------------- interaction

  async function selectScenario(i) {
    state.index = i;
    const e = state.manifest[i];
    if (!state.cache.has(e.file)) state.cache.set(e.file, await loadJSON("data/" + e.file));
    state.replay = state.cache.get(e.file);
    state.traffic = "primary";
    ui.traffic.value = "primary";
    ui.traffic.disabled = !state.replay.other_mode;
    ui.traffic.options[0].textContent = modeName(state.replay.traffic_mode);
    ui.traffic.options[1].disabled = !state.replay.other_mode;
    state.step = 0;
    state.pan = [0, 0];
    state.playing = false;
    ui.scenario.value = String(i);
    renderScenarioInfo();
    render();
  }

  function setStep(k) {
    state.step = Math.max(0, Math.min(STEPS, k));
    render();
  }

  function togglePlay() {
    if (!state.playing && state.step >= STEPS) state.step = 0;
    state.playing = !state.playing;
    state.accum = 0;
    state.lastFrame = performance.now();
    render();
  }

  function tick(now) {
    if (state.playing) {
      const dt = (now - state.lastFrame) / 1000;
      state.accum += dt * state.speed;
      while (state.accum >= 0.1 && state.playing) {
        state.accum -= 0.1;
        if (state.step >= STEPS) { state.playing = false; break; }
        state.step += 1;
      }
      render();
    }
    state.lastFrame = now;
    requestAnimationFrame(tick);
  }

  function setZoom(z) {
    state.zoom = Math.max(0.5, Math.min(6, z));
    ui.zoom.value = String(state.zoom);
    render();
  }

  function bindCanvas(canvas) {
    let dragging = false, last = null;
    canvas.addEventListener("mousedown", (e) => { dragging = true; last = [e.clientX, e.clientY]; });
    window.addEventListener("mouseup", () => { dragging = false; });
    window.addEventListener("mousemove", (e) => {
      if (!dragging) return;
      state.pan[0] += e.clientX - last[0];
      state.pan[1] += e.clientY - last[1];
      last = [e.clientX, e.clientY];
      render();
    });
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      setZoom(state.zoom * (e.deltaY < 0 ? 1.1 : 0.9));
    }, { passive: false });
  }

  function bind() {
    ui.scenario.addEventListener("change", () => selectScenario(Number(ui.scenario.value)));
    ui.traffic.addEventListener("change", () => {
      state.traffic = ui.traffic.value;
      renderScenarioInfo();
      render();
    });
    ui.layout.addEventListener("change", () => {
      state.layout = ui.layout.value;
      ui.stage.classList.toggle("single", state.layout === "single");
      $("rightLabel").hidden = state.layout === "single";
      render();
    });
    ui.leftPlanner.addEventListener("change", () => { state.left = ui.leftPlanner.value; render(); });
    ui.rightPlanner.addEventListener("change", () => { state.right = ui.rightPlanner.value; render(); });
    ui.camera.addEventListener("change", () => { state.camera = ui.camera.value; state.pan = [0, 0]; render(); });
    ui.play.addEventListener("click", togglePlay);
    ui.back.addEventListener("click", () => { state.playing = false; setStep(state.step - 1); });
    ui.fwd.addEventListener("click", () => { state.playing = false; setStep(state.step + 1); });
    ui.scrub.addEventListener("input", () => { state.playing = false; setStep(Number(ui.scrub.value)); });
    ui.speed.addEventListener("change", () => { state.speed = Number(ui.speed.value); });
    ui.zoom.addEventListener("input", () => setZoom(Number(ui.zoom.value)));
    $("zoomIn").addEventListener("click", () => setZoom(state.zoom + 0.25));
    $("zoomOut").addEventListener("click", () => setZoom(state.zoom - 0.25));
    $("zoomReset").addEventListener("click", () => { state.pan = [0, 0]; setZoom(1); });
    window.addEventListener("keydown", (e) => {
      const tag = (e.target && e.target.tagName) || "";
      if (tag === "SELECT") return;
      if (e.code === "Space") { e.preventDefault(); togglePlay(); }
      else if (e.code === "ArrowLeft") { e.preventDefault(); state.playing = false; setStep(state.step - 1); }
      else if (e.code === "ArrowRight") { e.preventDefault(); state.playing = false; setStep(state.step + 1); }
    });
    window.addEventListener("resize", render);
    bindCanvas(ui.canvasL);
    bindCanvas(ui.canvasR);
  }

  async function init() {
    bind();
    for (const sel of [ui.leftPlanner, ui.rightPlanner]) {
      for (const n of PLANNER_ORDER) {
        const o = document.createElement("option");
        o.value = n;
        o.textContent = PLANNER_LABELS[n];
        sel.appendChild(o);
      }
    }
    ui.leftPlanner.value = state.left;
    ui.rightPlanner.value = state.right;
    try {
      state.manifest = await loadJSON("data/manifest.json");
      state.manifest.forEach((e, i) => {
        const o = document.createElement("option");
        o.value = String(i);
        const num = e.file.slice(0, 2);
        o.textContent = num + "  " + (CATEGORY_LABELS[e.category] || e.category) + "  |  " + e.city;
        ui.scenario.appendChild(o);
      });
      await selectScenario(0);
      requestAnimationFrame(tick);
      window.__viewerReady = true;
    } catch (err) {
      ui.loadError.hidden = false;
      ui.loadError.textContent = String(err);
      throw err;
    }
  }

  // Exposed for automated checks.
  window.__viewer = { state, selectScenario, setStep, render };
  init();
})();
