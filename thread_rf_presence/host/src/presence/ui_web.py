"""Lightweight FastAPI + WebSocket multi-zone diagnostic UI with scroll-stable mobile cards."""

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
  <title>RF Presence</title>
  <style>
    :root {
      --bg: #0b1017;
      --surface: #131b26;
      --surface-2: #192433;
      --border: #253347;
      --text: #eef3f9;
      --muted: #8a9bb3;
      --accent: #4da3ff;
      --standing: #f0b429;
      --ok: #2ecc71;
      --ok-bg: rgba(46, 204, 113, 0.16);
      --idle: #60a5fa;
      --idle-bg: rgba(96, 165, 250, 0.14);
      --danger: #ff5c5c;
      --danger-bg: rgba(255, 92, 92, 0.16);
      --radius: 14px;
    }
    * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
    html, body {
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", system-ui, sans-serif;
      -webkit-font-smoothing: antialiased;
    }
    .wrap {
      max-width: 980px;
      margin: 0 auto;
      padding: 0 14px 36px;
    }
    /* Sticky live status bar */
    .hero {
      position: sticky;
      top: 0;
      z-index: 20;
      background: rgba(11, 16, 23, 0.92);
      backdrop-filter: blur(12px);
      -webkit-backdrop-filter: blur(12px);
      border-bottom: 1px solid var(--border);
      padding: 12px 14px;
      margin: 0 -14px 12px;
    }
    .hero-inner {
      max-width: 952px;
      margin: 0 auto;
    }
    .hero-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
    }
    .title-group h1 {
      margin: 0;
      font-size: 17px;
      font-weight: 700;
      letter-spacing: -0.01em;
    }
    .conn-dot {
      display: inline-block;
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--muted);
      margin-right: 6px;
      vertical-align: middle;
    }
    .conn-dot.live { background: var(--ok); box-shadow: 0 0 8px rgba(46, 204, 113, 0.7); }
    .conn-dot.err { background: var(--danger); }
    .subline {
      margin-top: 3px;
      font-size: 12px;
      color: var(--muted);
    }
    .status-pill {
      padding: 7px 13px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.04em;
      white-space: nowrap;
      border: 1px solid transparent;
    }
    .status-pill.empty {
      background: var(--idle-bg);
      color: #93c5fd;
      border-color: rgba(96, 165, 250, 0.35);
    }
    .status-pill.occupied {
      background: var(--ok-bg);
      color: #6ee7b7;
      border-color: rgba(46, 204, 113, 0.4);
    }
    .score-bar-row {
      display: flex;
      align-items: center;
      gap: 10px;
      margin-top: 10px;
    }
    .score-track {
      flex: 1;
      height: 6px;
      border-radius: 999px;
      background: var(--surface-2);
      overflow: hidden;
    }
    .score-fill {
      height: 100%;
      width: 0%;
      border-radius: 999px;
      background: linear-gradient(90deg, var(--accent), var(--ok));
      transition: width 0.25s ease;
    }
    .score-num {
      font-variant-numeric: tabular-nums;
      font-size: 12px;
      font-weight: 600;
      color: var(--text);
      min-width: 74px;
      text-align: right;
    }
    .toast {
      margin-top: 8px;
      font-size: 12px;
      color: var(--standing);
      display: none;
    }
    .toast.show { display: block; }

    /* Zone switcher strip */
    .zone-strip {
      display: flex;
      gap: 8px;
      overflow-x: auto;
      padding: 2px 0 10px;
      -webkit-overflow-scrolling: touch;
      scrollbar-width: none;
    }
    .zone-strip::-webkit-scrollbar { display: none; }
    .zone-chip {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      flex: 0 0 auto;
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 999px;
      padding: 8px 13px;
      min-height: 38px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      white-space: nowrap;
    }
    .zone-chip.selected {
      background: rgba(77, 163, 255, 0.16);
      border-color: var(--accent);
      color: #dbeeff;
    }
    .zone-chip.occ {
      border-color: rgba(46, 204, 113, 0.55);
    }
    .z-dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: #475569;
    }
    .z-dot.occ { background: var(--ok); box-shadow: 0 0 6px rgba(46, 204, 113, 0.75); }
    .z-score {
      font-variant-numeric: tabular-nums;
      font-size: 11px;
      color: var(--muted);
    }

    /* Sniffer nodes status bar */
    .node-strip {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 7px;
      margin-bottom: 12px;
    }
    @media (min-width: 680px) {
      .node-strip { grid-template-columns: repeat(4, 1fr); }
    }
    .node-pill {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 8px 10px;
      display: flex;
      flex-direction: column;
      gap: 2px;
    }
    .node-pill.online {
      border-color: rgba(46, 204, 113, 0.45);
    }
    .node-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      font-size: 12px;
      font-weight: 600;
    }
    .node-name {
      display: flex;
      align-items: center;
      gap: 6px;
    }
    .node-dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: #475569;
      flex-shrink: 0;
    }
    .node-dot.online { background: var(--ok); box-shadow: 0 0 6px rgba(46, 204, 113, 0.7); }
    .node-meta {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 10px;
      color: var(--muted);
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    /* Control bar */
    .panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 12px;
      margin-bottom: 14px;
    }
    .action-row {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 8px;
      margin-bottom: 10px;
    }
    .label-grid {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 7px;
    }
    @media (min-width: 680px) {
      .label-grid { grid-template-columns: repeat(6, 1fr); }
    }
    button {
      appearance: none;
      background: var(--surface-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 8px;
      min-height: 42px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s ease, border-color 0.15s ease, transform 0.08s ease;
      text-align: center;
      line-height: 1.2;
    }
    button:active { transform: scale(0.98); }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    button.active {
      background: rgba(77, 163, 255, 0.18);
      border-color: var(--accent);
      color: #cfe6ff;
    }
    button.rec-btn.rec-on {
      background: var(--danger-bg);
      border-color: var(--danger);
      color: #ff9c9c;
    }

    /* Section headers & cards */
    .section-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin: 14px 2px 8px;
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.07em;
      color: var(--muted);
    }
    .grid {
      display: grid;
      grid-template-columns: 1fr;
      gap: 10px;
    }
    @media (min-width: 640px) {
      .grid { grid-template-columns: repeat(2, 1fr); }
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 12px 13px;
      transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }
    .card.standing { border-left: 3px solid var(--standing); }
    .card.ceiling { border-left: 3px solid var(--accent); }
    .card.triggered {
      border-color: rgba(46, 204, 113, 0.7);
      box-shadow: 0 0 0 1px rgba(46, 204, 113, 0.25);
    }
    .card-head {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 8px;
      margin-bottom: 10px;
    }
    .card-name {
      font-size: 14px;
      font-weight: 600;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .card-tags {
      display: flex;
      align-items: center;
      gap: 5px;
      flex-shrink: 0;
    }
    .card-rloc {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 11px;
      color: var(--muted);
      background: var(--surface-2);
      padding: 2px 6px;
      border-radius: 6px;
    }
    .card-src {
      font-size: 10px;
      font-weight: 600;
      color: #93c5fd;
      background: rgba(77, 163, 255, 0.14);
      padding: 2px 6px;
      border-radius: 6px;
    }
    .metrics {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 6px;
      margin-bottom: 10px;
    }
    .metric {
      background: var(--surface-2);
      border-radius: 8px;
      padding: 6px 7px;
      text-align: center;
    }
    .metric span {
      display: block;
      font-size: 10px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    .metric strong {
      display: block;
      margin-top: 2px;
      font-size: 14px;
      font-variant-numeric: tabular-nums;
    }
    .metric strong.hot { color: #fbbf24; }
    .metric strong.alert { color: #6ee7b7; }
    .metric strong.muted { color: var(--muted); }
    canvas.spark {
      width: 100%;
      height: 58px;
      display: block;
      background: #0d141e;
      border: 1px solid #1d293a;
      border-radius: 8px;
    }

    details.debug {
      margin-top: 16px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 10px 12px;
      font-size: 12px;
      color: var(--muted);
    }
    details.debug summary {
      cursor: pointer;
      font-weight: 600;
      color: var(--text);
      user-select: none;
    }
    .debug-body {
      margin-top: 8px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 11px;
      line-height: 1.5;
      word-break: break-word;
    }
    .debug-actions {
      margin-top: 10px;
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }
    .debug-actions button {
      min-height: 36px;
      padding: 6px 12px;
    }
  </style>
</head>
<body>
  <div class="wrap">
    <header class="hero">
      <div class="hero-inner">
        <div class="hero-row">
          <div class="title-group">
            <h1><span id="connDot" class="conn-dot"></span><span id="heroTitle">Living Room RF Presence</span></h1>
            <div id="subtitle" class="subline">Connecting</div>
          </div>
          <div id="occBadge" class="status-pill empty">EMPTY</div>
        </div>
        <div class="score-bar-row">
          <div class="score-track"><div id="scoreFill" class="score-fill"></div></div>
          <div id="scoreNum" class="score-num">Score 0.00</div>
        </div>
        <div id="statusBanner" class="toast"></div>
      </div>
    </header>

    <div class="zone-strip" id="zoneStrip"></div>
    <div class="node-strip" id="nodeStrip"></div>

    <section class="panel">
      <div class="action-row">
        <button id="recBtn" class="rec-btn">Start Recording</button>
        <button id="resetBaseBtn">Reset Baseline</button>
        <button id="discoverBtn">Discover RLOC16</button>
      </div>
      <div class="label-grid" id="labelButtons">
        <button data-label="empty">Empty</button>
        <button data-label="empty_with_bunnies">Empty + Bunnies</button>
        <button data-label="walking">Walking</button>
        <button data-label="sitting">Sitting</button>
        <button data-label="bunny_near_sniffer">Bunny Near</button>
        <button data-label="unlabeled">Unlabeled</button>
      </div>
    </section>

    <div id="standingHead" class="section-head">
      <span>Horizontal / Cross-Room Rays</span>
      <span id="standingCount">0 rays</span>
    </div>
    <div class="grid" id="standingGrid"></div>

    <div class="section-head">
      <span>Ceiling Rays</span>
      <span id="ceilingCount">0 rays</span>
    </div>
    <div class="grid" id="ceilingGrid"></div>

    <details class="debug">
      <summary>Diagnostics &amp; Unmapped Thread Nodes</summary>
      <div id="debugMeta" class="debug-body">Waiting for telemetry</div>
      <div id="unknownBox" class="debug-body">Unmapped RLOC16s: none</div>
      <div class="debug-actions">
        <button id="discoverAllBtn">Re-discover All RLOC16</button>
        <button id="resetAllBaseBtn">Reset All Baselines</button>
      </div>
    </details>
  </div>

  <script>
    const cardRegistry = new Map();
    const zoneChipRegistry = new Map();
    const nodePillRegistry = new Map();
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

    function sendCmd(obj) {
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify(obj));
      }
    }

    document.querySelectorAll("#labelButtons button[data-label]").forEach((btn) => {
      btn.addEventListener("click", () => sendCmd({ action: "label", label: btn.dataset.label }));
    });
    document.getElementById("recBtn").addEventListener("click", () => sendCmd({ action: "toggle_record" }));
    document.getElementById("resetBaseBtn").addEventListener("click", () => {
      sendCmd({ action: "reset_baseline", zone: selectedZone });
    });
    document.getElementById("resetAllBaseBtn").addEventListener("click", () => {
      sendCmd({ action: "reset_baseline", zone: null });
    });
    document.getElementById("discoverBtn").addEventListener("click", () => {
      sendCmd({ action: "discover", only_unmapped: unmappedCount > 0 });
    });
    document.getElementById("discoverAllBtn").addEventListener("click", () => {
      sendCmd({ action: "discover", only_unmapped: false });
    });

    function drawSpark(canvas, values, baseline, color) {
      const dpr = window.devicePixelRatio || 1;
      const cssW = canvas.clientWidth || 260;
      const cssH = canvas.clientHeight || 58;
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
      const padX = 6;
      const padY = 7;
      const plotW = cssW - padX * 2;
      const plotH = cssH - padY * 2;
      const toY = (v) => padY + plotH - ((v - min) / span) * plotH;

      if (baseline != null) {
        const by = toY(baseline);
        ctx.save();
        ctx.strokeStyle = "rgba(138, 155, 179, 0.45)";
        ctx.setLineDash([4, 4]);
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(padX, by);
        ctx.lineTo(cssW - padX, by);
        ctx.stroke();
        ctx.restore();
      }

      ctx.beginPath();
      values.forEach((v, i) => {
        const x = padX + (i / (values.length - 1)) * plotW;
        const y = toY(v);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.lineJoin = "round";
      ctx.stroke();

      ctx.lineTo(padX + plotW, cssH - 2);
      ctx.lineTo(padX, cssH - 2);
      ctx.closePath();
      const grad = ctx.createLinearGradient(0, 0, 0, cssH);
      grad.addColorStop(0, color + "38");
      grad.addColorStop(1, color + "03");
      ctx.fillStyle = grad;
      ctx.fill();
    }

    function updateZoneStrip(zoneStates) {
      const strip = document.getElementById("zoneStrip");
      const zones = Object.keys(zoneStates || {});
      if (zones.length <= 1) {
        strip.style.display = "none";
        return;
      }
      strip.style.display = "flex";
      const seen = new Set();
      zones.forEach((z) => {
        seen.add(z);
        const st = zoneStates[z];
        let entry = zoneChipRegistry.get(z);
        if (!entry) {
          const btn = document.createElement("button");
          btn.className = "zone-chip";
          btn.innerHTML = `<span class="z-dot"></span><span class="z-label"></span><span class="z-score"></span>`;
          btn.addEventListener("click", () => {
            selectedZone = z;
            if (lastSnapshot) applySnapshot(lastSnapshot);
          });
          strip.appendChild(btn);
          entry = {
            el: btn,
            dot: btn.querySelector(".z-dot"),
            label: btn.querySelector(".z-label"),
            score: btn.querySelector(".z-score"),
          };
          zoneChipRegistry.set(z, entry);
        }
        entry.el.classList.toggle("selected", z === selectedZone);
        entry.el.classList.toggle("occ", !!(st && st.occupied));
        entry.dot.classList.toggle("occ", !!(st && st.occupied));
        entry.label.textContent = prettyZone(z);
        entry.score.textContent = st ? st.score.toFixed(1) : "0.0";
      });

      for (const [z, entry] of zoneChipRegistry.entries()) {
        if (!seen.has(z)) {
          entry.el.remove();
          zoneChipRegistry.delete(z);
        }
      }
    }

    function updateNodeStrip(nodes) {
      const strip = document.getElementById("nodeStrip");
      if (!nodes || nodes.length === 0) {
        strip.style.display = "none";
        return;
      }
      strip.style.display = "grid";
      const seen = new Set();
      nodes.forEach((n) => {
        seen.add(n.id);
        let entry = nodePillRegistry.get(n.id);
        if (!entry) {
          const el = document.createElement("div");
          el.className = "node-pill";
          el.innerHTML = `
            <div class="node-top">
              <div class="node-name"><span class="node-dot"></span><span class="n-label"></span></div>
              <span class="n-rssi"></span>
            </div>
            <div class="node-meta"></div>
          `;
          strip.appendChild(el);
          entry = {
            el,
            dot: el.querySelector(".node-dot"),
            label: el.querySelector(".n-label"),
            rssi: el.querySelector(".n-rssi"),
            meta: el.querySelector(".node-meta"),
          };
          nodePillRegistry.set(n.id, entry);
        }
        entry.el.classList.toggle("online", !!n.online);
        entry.dot.classList.toggle("online", !!n.online);
        entry.label.textContent = prettyZone(n.id);
        entry.rssi.textContent = n.wifi_rssi != null ? `${n.wifi_rssi} dBm` : (n.online ? "LIVE" : "WAIT");
        const ipPart = n.ip ? n.ip : "not seen";
        entry.meta.textContent = n.online
          ? `${ipPart} · ${n.frames_rx.toLocaleString()} rx`
          : `waiting (${ipPart})`;
      });

      for (const [nid, entry] of nodePillRegistry.entries()) {
        if (!seen.has(nid)) {
          entry.el.remove();
          nodePillRegistry.delete(nid);
        }
      }
    }

    function getOrCreateCard(container, rayKey, isStanding) {
      let entry = cardRegistry.get(rayKey);
      if (entry && entry.container === container) {
        return entry;
      }
      if (entry) {
        entry.el.remove();
      }
      const el = document.createElement("div");
      el.className = "card " + (isStanding ? "standing" : "ceiling");
      el.innerHTML = `
        <div class="card-head">
          <div class="card-name"></div>
          <div class="card-tags">
            <div class="card-src" style="display:none"></div>
            <div class="card-rloc"></div>
          </div>
        </div>
        <div class="metrics">
          <div class="metric"><span>RSSI</span><strong class="v-med">-</strong></div>
          <div class="metric"><span>Delta</span><strong class="v-delta">-</strong></div>
          <div class="metric"><span>3s Std</span><strong class="v-std">-</strong></div>
          <div class="metric"><span>Rate</span><strong class="v-rate">-</strong></div>
        </div>
        <canvas class="spark"></canvas>
      `;
      container.appendChild(el);
      entry = {
        el,
        container,
        nameEl: el.querySelector(".card-name"),
        srcEl: el.querySelector(".card-src"),
        rlocEl: el.querySelector(".card-rloc"),
        medEl: el.querySelector(".v-med"),
        deltaEl: el.querySelector(".v-delta"),
        stdEl: el.querySelector(".v-std"),
        rateEl: el.querySelector(".v-rate"),
        canvas: el.querySelector("canvas.spark"),
      };
      cardRegistry.set(rayKey, entry);
      return entry;
    }

    function updateCards(container, items, isStanding, activeSet, showSnifferBadge) {
      const seen = new Set();
      items.forEach((f) => {
        const key = f.ray_key || `${f.sniffer_id}:${f.bulb_name}`;
        seen.add(key);
        const c = getOrCreateCard(container, key, isStanding);
        const isActive = activeSet.has(key) || activeSet.has(f.bulb_name);
        c.el.classList.toggle("triggered", isActive);
        c.nameEl.textContent = f.friendly_name;
        c.rlocEl.textContent = f.rloc16 || "unmapped";

        if (showSnifferBadge) {
          c.srcEl.style.display = "inline-block";
          c.srcEl.textContent = f.sniffer_id;
        } else {
          c.srcEl.style.display = "none";
        }

        c.medEl.textContent = f.median_rssi_1s == null ? "-" : f.median_rssi_1s.toFixed(1);

        if (f.baseline_delta == null) {
          c.deltaEl.textContent = "-";
          c.deltaEl.className = "v-delta muted";
        } else {
          const d = f.baseline_delta;
          c.deltaEl.textContent = (d >= 0 ? "+" : "") + d.toFixed(1);
          c.deltaEl.className = "v-delta" + (Math.abs(d) >= 2.2 ? " alert" : Math.abs(d) >= 1.1 ? " hot" : "");
        }

        c.stdEl.textContent = f.std_rssi_3s.toFixed(2);
        c.stdEl.className = "v-std" + (f.std_rssi_3s >= 1.8 ? " alert" : f.std_rssi_3s >= 1.1 ? " hot" : "");
        c.rateEl.textContent = f.packet_rate_hz.toFixed(1) + " Hz";

        drawSpark(c.canvas, f.recent_medians, f.baseline_ema, isStanding ? "#f0b429" : "#4da3ff");
      });

      for (const [key, entry] of cardRegistry.entries()) {
        if (entry.container === container && !seen.has(key)) {
          entry.el.remove();
          cardRegistry.delete(key);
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
      document.getElementById("heroTitle").textContent = `${prettyZone(selectedZone)} RF Presence`;

      const baseText = st && st.baseline_frozen ? "Base frozen" : "Base adapting";
      document.getElementById("subtitle").textContent =
        `Ch ${data.channel} · Quiet ${st ? st.quiet_seconds : 0}s · ${baseText} · ${data.total_frames.toLocaleString()} frames`;

      const score = st ? st.score : 0;
      document.getElementById("scoreNum").textContent = `Score ${score.toFixed(2)}`;
      document.getElementById("scoreFill").style.width = `${Math.min(100, (score / 6.0) * 100)}%`;

      const badge = document.getElementById("occBadge");
      if (st && st.occupied) {
        badge.className = "status-pill occupied";
        badge.textContent = st.state === "motion" ? "OCCUPIED · MOTION" : "OCCUPIED · STATIC";
      } else {
        badge.className = "status-pill empty";
        badge.textContent = "EMPTY";
      }

      updateZoneStrip(zoneStates);
      updateNodeStrip(data.sniffer_nodes || []);

      document.querySelectorAll("#labelButtons button[data-label]").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.label === data.label);
      });

      const recBtn = document.getElementById("recBtn");
      recBtn.classList.toggle("rec-on", !!data.recording);
      recBtn.textContent = data.recording ? "● Stop Recording" : "Start Recording";

      const allFeats = data.features || [];
      const uniqueUnmapped = new Set(allFeats.filter((f) => !f.rloc16).map((f) => f.bulb_name));
      unmappedCount = uniqueUnmapped.size;

      const discBtn = document.getElementById("discoverBtn");
      discBtn.disabled = !!data.discovering;
      discBtn.textContent = data.discovering
        ? "Discovering"
        : (unmappedCount > 0 ? `Discover (${unmappedCount} new)` : "Discover RLOC16");

      const toast = document.getElementById("statusBanner");
      const msg = data.status_message || (data.recording && data.recording_path ? `Recording to ${data.recording_path}` : "");
      toast.textContent = msg;
      toast.classList.toggle("show", !!msg);

      const zoneKeyMap = data.zone_ray_keys || null;
      let feats = allFeats;
      if (zoneKeyMap && zoneKeyMap[selectedZone]) {
        const allowed = new Set(zoneKeyMap[selectedZone]);
        feats = allFeats.filter((f) => allowed.has(f.ray_key || `${f.sniffer_id}:${f.bulb_name}`));
      }

      const distinctSniffers = new Set(feats.map((f) => f.sniffer_id));
      const showSnifferBadge = distinctSniffers.size > 1 || (feats.length > 0 && !distinctSniffers.has(selectedZone));

      const standing = feats.filter((f) => f.role === "standing");
      const ceiling = feats.filter((f) => f.role !== "standing");
      const activeSet = new Set((st && st.active_bulbs) || []);

      document.getElementById("standingHead").style.display = standing.length ? "flex" : "none";
      document.getElementById("standingCount").textContent = `${standing.length} ray${standing.length === 1 ? "" : "s"}`;
      document.getElementById("ceilingCount").textContent = `${ceiling.length} ray${ceiling.length === 1 ? "" : "s"}`;

      updateCards(document.getElementById("standingGrid"), standing, true, activeSet, showSnifferBadge);
      updateCards(document.getElementById("ceilingGrid"), ceiling, false, activeSet, showSnifferBadge);

      document.getElementById("debugMeta").textContent =
        `Sniffer: ${data.sniffer_label} | Zone: ${selectedZone} | Label: ${data.label} | Active: ${Array.from(activeSet).join(", ") || "none"}`;

      const unk = Object.entries(data.unknown_rlocs || {})
        .sort((a, b) => b[1].count - a[1].count)
        .slice(0, 8)
        .map(([k, v]) => `${k} (${v.count} @ ${v.last_rssi} dBm)`);
      document.getElementById("unknownBox").textContent =
        "Unmapped RLOC16s: " + (unk.length ? unk.join(", ") : "none");
    }

    function connectWs() {
      const dot = document.getElementById("connDot");
      const wsUrl = new URL("ws", window.location.href);
      wsUrl.protocol = wsUrl.protocol === "https:" ? "wss:" : "ws:";
      ws = new WebSocket(wsUrl.toString());

      ws.onopen = () => {
        dot.className = "conn-dot live";
      };
      ws.onmessage = (ev) => {
        try {
          applySnapshot(JSON.parse(ev.data));
        } catch (_) {}
      };
      ws.onclose = () => {
        dot.className = "conn-dot err";
        if (!reconnectTimer) {
          reconnectTimer = setTimeout(() => {
            reconnectTimer = null;
            connectWs();
          }, 1500);
        }
      };
      ws.onerror = () => {
        dot.className = "conn-dot err";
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
        recordings_dir: str | Path = "recordings",
    ) -> None:
        self.on_label = on_label
        self.on_toggle_record = on_toggle_record
        self.on_reset_baseline = on_reset_baseline
        self.on_discover = on_discover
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
