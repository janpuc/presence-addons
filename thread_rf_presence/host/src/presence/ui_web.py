"""Lightweight FastAPI + WebSocket multi-zone diagnostic UI."""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, PlainTextResponse

from .models import (
    VALID_LABELS,
    GroundTruthLabel,
    PresenceState,
    RayFeatures,
    SnifferNodeStatus,
)
from .recorder import analyze_session

INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
  <title>Presence</title>
  <style>
    :root {
      --bg: #ffffff;
      --bg-subtle: #f4f4f5;
      --line: #e4e4e7;
      --text: #18181b;
      --muted: #71717a;
      --accent: #16a34a;
      --warn: #b45309;
      --danger: #dc2626;
      --spark: #27272a;
      --spark-cross: #0f766e;
      --spark-base: rgba(113, 113, 122, 0.45);
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --bg: #111113;
        --bg-subtle: #1c1c1f;
        --line: #27272a;
        --text: #f4f4f5;
        --muted: #a1a1aa;
        --accent: #22c55e;
        --warn: #f59e0b;
        --danger: #ef4444;
        --spark: #d4d4d8;
        --spark-cross: #2dd4bf;
        --spark-base: rgba(161, 161, 170, 0.4);
      }
    }

    * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
    html, body {
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", system-ui, sans-serif;
      font-size: 15px;
      line-height: 1.4;
      -webkit-font-smoothing: antialiased;
    }

    /* Solid sticky room tabs */
    .topbar {
      position: sticky;
      top: 0;
      z-index: 20;
      background: var(--bg);
      border-bottom: 1px solid var(--line);
    }
    .topbar-inner {
      max-width: 780px;
      margin: 0 auto;
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 16px;
      gap: 12px;
    }
    .tabs {
      display: flex;
      gap: 4px;
      overflow-x: auto;
      -webkit-overflow-scrolling: touch;
      scrollbar-width: none;
    }
    .tabs::-webkit-scrollbar { display: none; }
    .tab {
      appearance: none;
      background: transparent;
      border: 0;
      border-bottom: 2px solid transparent;
      color: var(--muted);
      padding: 13px 10px 11px;
      font: inherit;
      font-size: 14px;
      font-weight: 500;
      cursor: pointer;
      white-space: nowrap;
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }
    .tab.selected {
      color: var(--text);
      font-weight: 600;
      border-bottom-color: var(--text);
    }
    .tab-dot {
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: var(--accent);
      display: none;
    }
    .tab.occ .tab-dot { display: inline-block; }

    .conn-warn {
      font-size: 12px;
      font-weight: 600;
      color: var(--danger);
      white-space: nowrap;
      display: none;
    }
    .conn-warn.show { display: inline; }

    .wrap {
      max-width: 780px;
      margin: 0 auto;
      padding: 20px 16px 48px;
    }

    /* Primary room summary */
    .room-head {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 10px;
    }
    .room-head h1 {
      margin: 0;
      font-size: 24px;
      font-weight: 650;
      letter-spacing: -0.02em;
    }
    .room-state {
      font-size: 15px;
      font-weight: 600;
      color: var(--muted);
      white-space: nowrap;
    }
    .room-state.occ { color: var(--accent); }

    .score-line {
      display: flex;
      align-items: center;
      gap: 12px;
      margin-bottom: 6px;
    }
    .score-track {
      flex: 1;
      height: 3px;
      background: var(--line);
      border-radius: 2px;
      overflow: hidden;
    }
    .score-fill {
      height: 100%;
      width: 0%;
      background: var(--text);
      transition: width 0.2s ease;
    }
    .score-fill.occ { background: var(--accent); }
    .score-meta {
      font-variant-numeric: tabular-nums;
      font-size: 13px;
      color: var(--muted);
      white-space: nowrap;
    }

    .notice {
      font-size: 13px;
      color: var(--warn);
      margin: 8px 0 0;
      display: none;
    }
    .notice.show { display: block; }

    /* Recording and ground-truth label controls */
    .tag-bar {
      margin-top: 18px;
      padding: 14px 0;
      border-top: 1px solid var(--line);
      border-bottom: 1px solid var(--line);
    }
    .tag-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 10px;
      gap: 12px;
    }
    .tag-title {
      font-size: 13px;
      font-weight: 600;
      color: var(--text);
    }
    .rec-toggle {
      appearance: none;
      background: transparent;
      border: 0;
      padding: 4px 0;
      font: inherit;
      font-size: 13px;
      font-weight: 500;
      color: var(--muted);
      cursor: pointer;
    }
    .rec-toggle.paused { color: var(--warn); }

    .seg-grid {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 6px;
    }
    @media (min-width: 600px) {
      .seg-grid { grid-template-columns: repeat(6, 1fr); }
    }
    .seg-btn {
      appearance: none;
      background: var(--bg-subtle);
      border: 1px solid transparent;
      border-radius: 7px;
      color: var(--text);
      padding: 9px 6px;
      min-height: 40px;
      font: inherit;
      font-size: 13px;
      font-weight: 500;
      cursor: pointer;
      text-align: center;
    }
    .seg-btn.active {
      background: var(--text);
      color: var(--bg);
      font-weight: 600;
    }

    /* Signal rows (flat list separated by hairlines, zero nested boxes) */
    .group-title {
      margin: 22px 0 6px;
      font-size: 13px;
      font-weight: 600;
      color: var(--muted);
    }
    .ray-list {
      border-top: 1px solid var(--line);
    }
    .ray-row {
      padding: 12px 0 10px;
      border-bottom: 1px solid var(--line);
    }
    .ray-top {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 6px;
    }
    .ray-name-wrap {
      min-width: 0;
      display: flex;
      align-items: baseline;
      gap: 7px;
    }
    .ray-name {
      font-size: 15px;
      font-weight: 550;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .ray-row.triggered .ray-name { color: var(--accent); }
    .ray-via {
      font-size: 12px;
      color: var(--muted);
      flex-shrink: 0;
    }
    .ray-nums {
      display: flex;
      align-items: baseline;
      gap: 12px;
      flex-shrink: 0;
      font-variant-numeric: tabular-nums;
      font-size: 13px;
    }
    .num-rssi { font-weight: 600; color: var(--text); min-width: 56px; text-align: right; }
    .num-delta { color: var(--muted); min-width: 48px; text-align: right; }
    .num-delta.hot { color: var(--warn); font-weight: 600; }
    .num-delta.alert { color: var(--accent); font-weight: 600; }
    .num-std { color: var(--muted); min-width: 42px; text-align: right; }
    .num-std.hot { color: var(--warn); }
    .num-std.alert { color: var(--accent); font-weight: 600; }

    canvas.spark {
      width: 100%;
      height: 36px;
      display: block;
    }

    .empty-msg {
      padding: 20px 0;
      font-size: 14px;
      color: var(--muted);
    }

    /* Setup & Diagnostics disclosure */
    details.setup {
      margin-top: 28px;
      border-top: 1px solid var(--line);
      padding-top: 14px;
    }
    details.setup summary {
      cursor: pointer;
      font-size: 14px;
      font-weight: 600;
      color: var(--muted);
      user-select: none;
    }
    .setup-body {
      margin-top: 14px;
    }
    .node-table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
      margin-bottom: 14px;
    }
    .node-table th, .node-table td {
      text-align: left;
      padding: 7px 6px;
      border-bottom: 1px solid var(--line);
      font-variant-numeric: tabular-nums;
    }
    .node-table th {
      color: var(--muted);
      font-weight: 500;
    }
    .node-table td.mono {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 12px;
    }
    .st-off { color: var(--muted); }
    .st-on { color: var(--accent); font-weight: 500; }

    .actions {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 14px;
    }
    .act-btn {
      appearance: none;
      background: var(--bg-subtle);
      border: 1px solid var(--line);
      border-radius: 7px;
      color: var(--text);
      padding: 8px 12px;
      min-height: 38px;
      font: inherit;
      font-size: 13px;
      font-weight: 500;
      cursor: pointer;
    }
    .act-btn:disabled { opacity: 0.45; cursor: not-allowed; }

    .diag-mono {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 12px;
      color: var(--muted);
      line-height: 1.5;
      word-break: break-word;
      margin-top: 6px;
    }
  </style>
</head>
<body>
  <nav class="topbar">
    <div class="topbar-inner">
      <div class="tabs" id="zoneTabs"></div>
      <span id="connWarn" class="conn-warn">Disconnected</span>
    </div>
  </nav>

  <main class="wrap">
    <section>
      <div class="room-head">
        <h1 id="roomTitle">Living Room</h1>
        <div id="roomState" class="room-state">Empty</div>
      </div>
      <div class="score-line">
        <div class="score-track"><div id="scoreFill" class="score-fill"></div></div>
        <div id="scoreMeta" class="score-meta">0.0</div>
      </div>
      <div id="notice" class="notice"></div>
    </section>

    <section class="tag-bar">
      <div class="tag-head">
        <span class="tag-title">Ground truth label</span>
        <button id="recToggle" class="rec-toggle">Recording</button>
      </div>
      <div class="seg-grid" id="labelButtons">
        <button class="seg-btn" data-label="empty">Empty</button>
        <button class="seg-btn" data-label="empty_with_bunnies">Bunnies</button>
        <button class="seg-btn" data-label="walking">Walking</button>
        <button class="seg-btn" data-label="sitting">Sitting</button>
        <button class="seg-btn" data-label="bunny_near_sniffer">Bunny near</button>
        <button class="seg-btn" data-label="unlabeled">None</button>
      </div>
    </section>

    <section id="crossSection" style="display:none">
      <div class="group-title">Cross-room rays</div>
      <div class="ray-list" id="crossList"></div>
    </section>

    <section>
      <div class="group-title" id="ceilingTitle">Ceiling lights</div>
      <div class="ray-list" id="ceilingList"></div>
      <div id="emptyRays" class="empty-msg" style="display:none">No signals mapped for this room yet.</div>
    </section>

    <details class="setup">
      <summary id="setupSummary">Sniffers and diagnostics</summary>
      <div class="setup-body">
        <table class="node-table">
          <thead>
            <tr>
              <th>Sniffer</th>
              <th>Status</th>
              <th>IP</th>
              <th>Wi-Fi</th>
              <th>Frames</th>
            </tr>
          </thead>
          <tbody id="nodeTbody"></tbody>
        </table>

        <div class="actions">
          <button id="discoverNewBtn" class="act-btn">Discover unmapped</button>
          <button id="discoverAllBtn" class="act-btn">Rediscover all</button>
          <button id="resetBaseBtn" class="act-btn">Reset room baseline</button>
          <button id="resetAllBaseBtn" class="act-btn">Reset all baselines</button>
        </div>

        <div id="diagMeta" class="diag-mono"></div>
        <div id="unknownBox" class="diag-mono"></div>
      </div>
    </details>
  </main>

  <script>
    const rowRegistry = new Map();
    const tabRegistry = new Map();
    const nodeRowRegistry = new Map();
    let selectedZone = null;
    let lastSnapshot = null;
    let unmappedCount = 0;
    let ws = null;
    let reconnectTimer = null;

    function prettyZone(z) {
      return (z || "living_room")
        .split("_")
        .map((w) => (w ? w[0].toUpperCase() + w.slice(1) : ""))
        .join(" ");
    }

    function shortLightName(friendlyName, currentZone) {
      const prefix = prettyZone(currentZone) + " - ";
      if (friendlyName && friendlyName.startsWith(prefix)) {
        return friendlyName.slice(prefix.length);
      }
      return friendlyName || "";
    }

    function formatElapsed(startedAt) {
      if (!startedAt) return "";
      const sec = Math.max(0, Math.floor(Date.now() / 1000 - startedAt));
      if (sec < 60) return `${sec}s`;
      const min = Math.floor(sec / 60);
      if (min < 60) return `${min}m`;
      const hr = Math.floor(min / 60);
      return `${hr}h ${min % 60}m`;
    }

    function sendCmd(obj) {
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify(obj));
      }
    }

    document.querySelectorAll("#labelButtons button[data-label]").forEach((btn) => {
      btn.addEventListener("click", () => sendCmd({ action: "label", label: btn.dataset.label }));
    });
    document.getElementById("recToggle").addEventListener("click", () => sendCmd({ action: "toggle_record" }));
    document.getElementById("resetBaseBtn").addEventListener("click", () => {
      sendCmd({ action: "reset_baseline", zone: selectedZone });
    });
    document.getElementById("resetAllBaseBtn").addEventListener("click", () => {
      sendCmd({ action: "reset_baseline", zone: null });
    });
    document.getElementById("discoverNewBtn").addEventListener("click", () => {
      sendCmd({ action: "discover", only_unmapped: true });
    });
    document.getElementById("discoverAllBtn").addEventListener("click", () => {
      sendCmd({ action: "discover", only_unmapped: false });
    });

    function cssVar(name) {
      return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    }

    function drawSpark(canvas, values, baseline, isCross) {
      const dpr = window.devicePixelRatio || 1;
      const cssW = canvas.clientWidth || 300;
      const cssH = canvas.clientHeight || 36;
      const targetW = Math.round(cssW * dpr);
      const targetH = Math.round(cssH * dpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cssW, cssH);
      if (!values || values.length < 2) return;

      const pts = baseline != null ? values.concat([baseline]) : values;
      const min = Math.min(...pts) - 1.5;
      const max = Math.max(...pts) + 1.5;
      const span = Math.max(4, max - min);
      const padY = 4;
      const plotH = cssH - padY * 2;
      const toY = (v) => padY + plotH - ((v - min) / span) * plotH;

      if (baseline != null) {
        const by = toY(baseline);
        ctx.save();
        ctx.strokeStyle = cssVar("--spark-base") || "rgba(128,128,128,0.4)";
        ctx.setLineDash([3, 3]);
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(0, by);
        ctx.lineTo(cssW, by);
        ctx.stroke();
        ctx.restore();
      }

      ctx.beginPath();
      values.forEach((v, i) => {
        const x = (i / (values.length - 1)) * cssW;
        const y = toY(v);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = cssVar(isCross ? "--spark-cross" : "--spark") || "#888";
      ctx.lineWidth = 1.5;
      ctx.lineJoin = "round";
      ctx.stroke();
    }

    function updateTabs(zoneStates) {
      const strip = document.getElementById("zoneTabs");
      const zones = Object.keys(zoneStates || {});
      const seen = new Set();

      zones.forEach((z) => {
        seen.add(z);
        const st = zoneStates[z];
        let entry = tabRegistry.get(z);
        if (!entry) {
          const btn = document.createElement("button");
          btn.className = "tab";
          btn.innerHTML = `<span class="tab-dot"></span><span class="tab-lbl"></span>`;
          btn.addEventListener("click", () => {
            selectedZone = z;
            if (lastSnapshot) applySnapshot(lastSnapshot);
          });
          strip.appendChild(btn);
          entry = { el: btn, lbl: btn.querySelector(".tab-lbl") };
          tabRegistry.set(z, entry);
        }
        entry.el.classList.toggle("selected", z === selectedZone);
        entry.el.classList.toggle("occ", !!(st && st.occupied));
        entry.lbl.textContent = prettyZone(z);
      });

      for (const [z, entry] of tabRegistry.entries()) {
        if (!seen.has(z)) {
          entry.el.remove();
          tabRegistry.delete(z);
        }
      }
    }

    function updateNodes(nodes) {
      const tbody = document.getElementById("nodeTbody");
      const seen = new Set();
      let onlineCount = 0;

      (nodes || []).forEach((n) => {
        seen.add(n.id);
        if (n.online) onlineCount += 1;
        let entry = nodeRowRegistry.get(n.id);
        if (!entry) {
          const tr = document.createElement("tr");
          tr.innerHTML = `
            <td class="n-id"></td>
            <td class="n-st"></td>
            <td class="n-ip mono"></td>
            <td class="n-rssi"></td>
            <td class="n-rx"></td>
          `;
          tbody.appendChild(tr);
          entry = {
            tr,
            idEl: tr.querySelector(".n-id"),
            stEl: tr.querySelector(".n-st"),
            ipEl: tr.querySelector(".n-ip"),
            rssiEl: tr.querySelector(".n-rssi"),
            rxEl: tr.querySelector(".n-rx"),
          };
          nodeRowRegistry.set(n.id, entry);
        }
        entry.idEl.textContent = prettyZone(n.id);
        entry.stEl.textContent = n.online ? "Online" : "Offline";
        entry.stEl.className = "n-st " + (n.online ? "st-on" : "st-off");
        entry.ipEl.textContent = n.ip || "-";
        entry.rssiEl.textContent = n.wifi_rssi != null ? `${n.wifi_rssi} dBm` : "-";
        entry.rxEl.textContent = n.frames_rx ? n.frames_rx.toLocaleString() : "0";
      });

      for (const [nid, entry] of nodeRowRegistry.entries()) {
        if (!seen.has(nid)) {
          entry.tr.remove();
          nodeRowRegistry.delete(nid);
        }
      }

      const total = (nodes || []).length;
      const sumEl = document.getElementById("setupSummary");
      sumEl.textContent = total > 0
        ? `Sniffers (${onlineCount} of ${total} online) and diagnostics`
        : "Sniffers and diagnostics";
    }

    function getOrCreateRow(container, rayKey) {
      let entry = rowRegistry.get(rayKey);
      if (entry && entry.container === container) {
        return entry;
      }
      if (entry) {
        entry.el.remove();
      }
      const el = document.createElement("div");
      el.className = "ray-row";
      el.innerHTML = `
        <div class="ray-top">
          <div class="ray-name-wrap">
            <span class="ray-name"></span>
            <span class="ray-via"></span>
          </div>
          <div class="ray-nums">
            <span class="num-rssi">-</span>
            <span class="num-delta">-</span>
            <span class="num-std">-</span>
          </div>
        </div>
        <canvas class="spark"></canvas>
      `;
      container.appendChild(el);
      entry = {
        el,
        container,
        nameEl: el.querySelector(".ray-name"),
        viaEl: el.querySelector(".ray-via"),
        rssiEl: el.querySelector(".num-rssi"),
        deltaEl: el.querySelector(".num-delta"),
        stdEl: el.querySelector(".num-std"),
        canvas: el.querySelector("canvas.spark"),
      };
      rowRegistry.set(rayKey, entry);
      return entry;
    }

    function updateRows(container, items, isCross, activeSet, currentZone, showVia) {
      const seen = new Set();
      items.forEach((f) => {
        const key = f.ray_key || `${f.sniffer_id}:${f.bulb_name}`;
        seen.add(key);
        const r = getOrCreateRow(container, key);
        const isActive = activeSet.has(key) || activeSet.has(f.bulb_name);
        r.el.classList.toggle("triggered", isActive);
        r.nameEl.textContent = shortLightName(f.friendly_name, currentZone);
        r.viaEl.textContent = showVia ? `via ${f.sniffer_id}` : "";

        r.rssiEl.textContent = f.median_rssi_1s == null ? "-" : `${f.median_rssi_1s.toFixed(0)} dBm`;

        if (f.baseline_delta == null) {
          r.deltaEl.textContent = "-";
          r.deltaEl.className = "num-delta";
        } else {
          const d = f.baseline_delta;
          r.deltaEl.textContent = `Δ ${d >= 0 ? "+" : ""}${d.toFixed(1)}`;
          r.deltaEl.className = "num-delta" + (Math.abs(d) >= 2.2 ? " alert" : Math.abs(d) >= 1.1 ? " hot" : "");
        }

        r.stdEl.textContent = `σ ${f.std_rssi_3s.toFixed(1)}`;
        r.stdEl.className = "num-std" + (f.std_rssi_3s >= 1.8 ? " alert" : f.std_rssi_3s >= 1.1 ? " hot" : "");

        drawSpark(r.canvas, f.recent_medians, f.baseline_ema, isCross);
      });

      for (const [key, entry] of rowRegistry.entries()) {
        if (entry.container === container && !seen.has(key)) {
          entry.el.remove();
          rowRegistry.delete(key);
        }
      }
    }

    function applySnapshot(data) {
      lastSnapshot = data;
      const zoneStates = data.zone_states || (data.state ? { [data.state.zone]: data.state } : {});
      const zoneNames = Object.keys(zoneStates);
      if (!selectedZone || !zoneStates[selectedZone]) {
        selectedZone = (data.state && data.state.zone) || zoneNames[0] || "living_room";
      }

      const st = zoneStates[selectedZone] || data.state;
      document.getElementById("roomTitle").textContent = prettyZone(selectedZone);

      const stateEl = document.getElementById("roomState");
      const occ = !!(st && st.occupied);
      stateEl.classList.toggle("occ", occ);
      if (!occ) {
        stateEl.textContent = "Empty";
      } else {
        stateEl.textContent = st.state === "motion" ? "Occupied, moving" : "Occupied, still";
      }

      const score = st ? st.score : 0;
      const fill = document.getElementById("scoreFill");
      fill.style.width = `${Math.min(100, (score / 6.0) * 100)}%`;
      fill.classList.toggle("occ", occ);
      const quietText = st && !occ ? `, quiet ${Math.round(st.quiet_seconds)}s` : "";
      document.getElementById("scoreMeta").textContent = `Score ${score.toFixed(1)}${quietText}`;

      updateTabs(zoneStates);
      updateNodes(data.sniffer_nodes || []);

      document.querySelectorAll("#labelButtons button[data-label]").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.label === data.label);
      });

      const recBtn = document.getElementById("recToggle");
      recBtn.classList.toggle("paused", !data.recording);
      const elapsed = formatElapsed(data.recording_started_at);
      recBtn.textContent = data.recording
        ? (elapsed ? `Recording ${elapsed}` : "Recording")
        : "Recording paused";

      const allFeats = data.features || [];
      const uniqueUnmapped = new Set(allFeats.filter((f) => !f.rloc16).map((f) => f.bulb_name));
      unmappedCount = uniqueUnmapped.size;

      const discNew = document.getElementById("discoverNewBtn");
      const discAll = document.getElementById("discoverAllBtn");
      discNew.disabled = !!data.discovering || unmappedCount === 0;
      discAll.disabled = !!data.discovering;
      discNew.textContent = data.discovering
        ? "Discovering"
        : `Discover unmapped (${unmappedCount})`;

      const notice = document.getElementById("notice");
      const msg = data.status_message || "";
      notice.textContent = msg;
      notice.classList.toggle("show", !!msg);

      const zoneKeyMap = data.zone_ray_keys || null;
      let feats = allFeats;
      if (zoneKeyMap && zoneKeyMap[selectedZone]) {
        const allowed = new Set(zoneKeyMap[selectedZone]);
        feats = allFeats.filter((f) => allowed.has(f.ray_key || `${f.sniffer_id}:${f.bulb_name}`));
      }

      const distinctSniffers = new Set(feats.map((f) => f.sniffer_id));
      const showVia = distinctSniffers.size > 1 || (feats.length > 0 && !distinctSniffers.has(selectedZone));

      const cross = feats.filter((f) => f.role === "standing" || f.zone !== selectedZone);
      const ceiling = feats.filter((f) => !(f.role === "standing" || f.zone !== selectedZone));
      const activeSet = new Set((st && st.active_bulbs) || []);

      document.getElementById("crossSection").style.display = cross.length ? "block" : "none";
      document.getElementById("ceilingTitle").style.display = ceiling.length ? "block" : "none";
      document.getElementById("emptyRays").style.display = feats.length === 0 ? "block" : "none";

      updateRows(document.getElementById("crossList"), cross, true, activeSet, selectedZone, showVia);
      updateRows(document.getElementById("ceilingList"), ceiling, false, activeSet, selectedZone, showVia);

      const recPath = data.recording_path ? ` | file ${data.recording_path}` : "";
      document.getElementById("diagMeta").textContent =
        `ch ${data.channel} | frames ${data.total_frames.toLocaleString()} | baseline ${st && st.baseline_frozen ? "frozen" : "adapting"}${recPath}`;

      const unk = Object.entries(data.unknown_rlocs || {})
        .sort((a, b) => b[1].count - a[1].count)
        .slice(0, 8)
        .map(([k, v]) => `${k} (${v.count}, ${v.last_rssi} dBm)`);
      document.getElementById("unknownBox").textContent =
        unk.length ? `Unmapped Thread nodes: ${unk.join(", ")}` : "";
    }

    function connectWs() {
      const warn = document.getElementById("connWarn");
      const wsUrl = new URL("ws", window.location.href);
      wsUrl.protocol = wsUrl.protocol === "https:" ? "wss:" : "ws:";
      ws = new WebSocket(wsUrl.toString());

      ws.onopen = () => {
        warn.classList.remove("show");
      };
      ws.onmessage = (ev) => {
        try {
          applySnapshot(JSON.parse(ev.data));
        } catch (_) {}
      };
      ws.onclose = () => {
        warn.classList.add("show");
        if (!reconnectTimer) {
          reconnectTimer = setTimeout(() => {
            reconnectTimer = null;
            connectWs();
          }, 1500);
        }
      };
      ws.onerror = () => {
        warn.classList.add("show");
      };
    }

    connectWs();
  </script>
</body>
</html>
"""


class WebDashboardHub:
    """Broadcasts live multi-zone snapshots to WebSocket clients and handles UI commands."""

    def __init__(
        self,
        *,
        on_label: Callable[[GroundTruthLabel], None],
        on_toggle_record: Callable[[], None],
        on_reset_baseline: Callable[..., None],
        on_discover: Callable[..., None] | None = None,
        get_bulb_rlocs: Callable[[], list[dict[str, Any]]] | None = None,
        recordings_dir: str | Path = "recordings",
    ) -> None:
        self.on_label = on_label
        self.on_toggle_record = on_toggle_record
        self.on_reset_baseline = on_reset_baseline
        self.on_discover = on_discover
        self.get_bulb_rlocs = get_bulb_rlocs
        self.recordings_dir = Path(recordings_dir)
        self._clients: set[WebSocket] = set()
        self._latest_payload: str | None = None
        self.app = self._build_app()

    def _call_reset_baseline(self, zone: str | None) -> None:
        sig = inspect.signature(self.on_reset_baseline)
        if len(sig.parameters) >= 1:
            self.on_reset_baseline(zone)
        else:
            self.on_reset_baseline()

    def _call_discover(self, only_unmapped: bool) -> None:
        if self.on_discover is None:
            return
        sig = inspect.signature(self.on_discover)
        if len(sig.parameters) >= 1:
            self.on_discover(only_unmapped)
        else:
            self.on_discover()

    def _build_app(self) -> FastAPI:
        app = FastAPI(title="Thread RF Presence Engine")

        @app.get("/", response_class=HTMLResponse)
        async def index() -> str:
            return INDEX_HTML

        @app.get("/health")
        async def health() -> dict[str, Any]:
            return {"status": "ok", "clients": len(self._clients)}

        @app.get("/api/status")
        async def api_status() -> dict[str, Any]:
            if self._latest_payload is None:
                return {"status": "starting"}
            return json.loads(self._latest_payload)

        @app.get("/api/config/rlocs")
        async def api_rlocs() -> dict[str, Any]:
            if self.get_bulb_rlocs is None:
                return {"bulbs": []}
            return {"bulbs": self.get_bulb_rlocs()}

        @app.get("/api/recordings")
        async def list_recordings() -> dict[str, Any]:
            if not self.recordings_dir.exists():
                return {"recordings_dir": str(self.recordings_dir), "sessions": []}
            sessions = sorted(
                (p.name for p in self.recordings_dir.iterdir() if p.is_dir()),
                reverse=True,
            )
            return {"recordings_dir": str(self.recordings_dir), "sessions": sessions}

        @app.get("/api/recordings/{session_id}/analyze")
        async def analyze_recording(session_id: str, zone: str | None = None) -> dict[str, Any]:
            if "/" in session_id or "\\" in session_id or ".." in session_id:
                raise HTTPException(status_code=400, detail="Invalid session id")
            target = self.recordings_dir / session_id
            if not target.is_dir():
                raise HTTPException(status_code=404, detail="Session not found")
            return analyze_session(target, zone=zone)

        @app.get("/api/recordings/{session_id}/{filename}", response_class=PlainTextResponse)
        async def read_recording_file(session_id: str, filename: str) -> str:
            if filename not in (
                "features_1s.csv",
                "raw_frames.csv",
                "labels.jsonl",
                "metadata.json",
            ):
                raise HTTPException(status_code=400, detail="Unsupported file")
            if "/" in session_id or "\\" in session_id or ".." in session_id:
                raise HTTPException(status_code=400, detail="Invalid session id")
            target = self.recordings_dir / session_id / filename
            if not target.is_file():
                raise HTTPException(status_code=404, detail="File not found")
            return target.read_text(encoding="utf-8")

        @app.websocket("/ws")
        async def ws_endpoint(websocket: WebSocket) -> None:
            await websocket.accept()
            self._clients.add(websocket)
            try:
                if self._latest_payload is not None:
                    await websocket.send_text(self._latest_payload)
                while True:
                    raw = await websocket.receive_text()
                    try:
                        cmd = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    action = cmd.get("action")
                    if action == "label":
                        lbl = cmd.get("label")
                        if lbl in VALID_LABELS:
                            self.on_label(lbl)
                    elif action == "toggle_record":
                        self.on_toggle_record()
                    elif action == "reset_baseline":
                        zone_arg = cmd.get("zone")
                        self._call_reset_baseline(str(zone_arg) if zone_arg else None)
                    elif action == "discover":
                        self._call_discover(bool(cmd.get("only_unmapped", False)))
            except WebSocketDisconnect:
                pass
            finally:
                self._clients.discard(websocket)

        return app

    async def broadcast(
        self,
        *,
        channel: int,
        sniffer_label: str,
        state: PresenceState | None,
        features: list[RayFeatures],
        label: GroundTruthLabel,
        recording: bool,
        recording_path: str | None,
        total_frames: int,
        unknown_rlocs: dict[str, dict[str, float | int]],
        discovering: bool = False,
        status_message: str = "",
        recording_started_at: float | None = None,
        zone_states: dict[str, PresenceState] | None = None,
        zone_ray_keys: dict[str, list[str]] | None = None,
        sniffer_nodes: list[SnifferNodeStatus] | None = None,
    ) -> None:
        effective_zones = (
            {z: asdict(st) for z, st in zone_states.items()}
            if zone_states
            else ({state.zone: asdict(state)} if state is not None else {})
        )
        payload = json.dumps(
            {
                "channel": channel,
                "sniffer_label": sniffer_label,
                "state": asdict(state) if state is not None else None,
                "zone_states": effective_zones,
                "zone_ray_keys": zone_ray_keys,
                "sniffer_nodes": [asdict(n) for n in (sniffer_nodes or [])],
                "features": [asdict(f) for f in features],
                "label": label,
                "recording": recording,
                "recording_started_at": recording_started_at,
                "recording_path": recording_path,
                "total_frames": total_frames,
                "unknown_rlocs": unknown_rlocs,
                "discovering": discovering,
                "status_message": status_message,
            }
        )
        self._latest_payload = payload
        if not self._clients:
            return
        dead: list[WebSocket] = []
        await asyncio.gather(
            *(self._safe_send(ws, payload, dead) for ws in list(self._clients)),
            return_exceptions=True,
        )
        for ws in dead:
            self._clients.discard(ws)

    async def _safe_send(self, ws: WebSocket, payload: str, dead: list[WebSocket]) -> None:
        try:
            await ws.send_text(payload)
        except Exception:
            dead.append(ws)
