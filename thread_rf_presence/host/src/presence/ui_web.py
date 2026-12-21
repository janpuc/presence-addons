"""Lightweight FastAPI + WebSocket diagnostic UI with ground-truth tagging buttons."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, PlainTextResponse

from .models import VALID_LABELS, GroundTruthLabel, PresenceState, RayFeatures
from .recorder import analyze_session

INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Thread RF Presence (Phase 1)</title>
  <style>
    :root {
      --bg: #0f1419; --card: #182028; --border: #2a3642;
      --text: #e6edf3; --muted: #8b949e; --accent: #58a6ff;
      --standing: #e3b341; --ok: #3fb950; --warn: #f85149;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: ui-sans-serif, system-ui, sans-serif; background: var(--bg); color: var(--text); padding: 16px; }
    h1, h2 { margin: 0 0 8px 0; font-weight: 600; }
    .top { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; margin-bottom: 14px; }
    .badge { padding: 6px 12px; border-radius: 999px; font-weight: 700; font-size: 14px; }
    .badge.empty { background: #1f3b5c; color: #9ecbff; }
    .badge.occupied { background: #1e4620; color: #7ee787; }
    .controls { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
    button { background: var(--card); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px; cursor: pointer; font-size: 13px; }
    button.active { border-color: var(--accent); background: #1f3247; font-weight: 700; }
    button.rec-on { border-color: var(--warn); background: #4a1c1c; color: #ff9b9b; font-weight: 700; }
    .section-title { font-size: 13px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin: 12px 0 8px 0; }
    .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 12px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
    .card.standing { border-color: var(--standing); }
    .card-head { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px; }
    .rloc { font-family: ui-monospace, monospace; font-size: 12px; color: var(--accent); }
    .metrics { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; font-size: 12px; margin-bottom: 8px; }
    .metric span { display: block; color: var(--muted); font-size: 11px; }
    .metric strong { font-size: 14px; }
    canvas { width: 100%; height: 54px; display: block; background: #111820; border-radius: 6px; }
    .meta { font-size: 12px; color: var(--muted); margin-top: 12px; }
  </style>
</head>
<body>
  <div class="top">
    <div>
      <h1>Thread RF Presence Engine (Living Room)</h1>
      <div id="subtitle" style="font-size:13px;color:var(--muted)">Connecting...</div>
    </div>
    <div style="display:flex;gap:12px;align-items:center;">
      <div id="scoreBox" style="font-size:20px;font-weight:700">Score: 0.00</div>
      <div id="occBadge" class="badge empty">EMPTY</div>
    </div>
  </div>

  <div class="controls" id="labelButtons">
    <button data-label="empty">1: empty</button>
    <button data-label="empty_with_bunnies">2: empty_with_bunnies</button>
    <button data-label="walking">3: walking</button>
    <button data-label="sitting">4: sitting</button>
    <button data-label="bunny_near_sniffer">5: bunny_near_sniffer</button>
    <button data-label="unlabeled">0: unlabeled</button>
    <button id="recBtn">Start Recording</button>
    <button id="resetBaseBtn">Reset Baseline</button>
    <button id="discoverBtn">Discover RLOC16</button>
  </div>
  <div id="statusBanner" class="meta" style="margin:0 0 10px 0;color:var(--standing)"></div>

  <div class="section-title">Standing Lamp (Horizontal Torso-Height Ray)</div>
  <div class="grid" id="standingGrid"></div>

  <div class="section-title">Ceiling Bulbs (4x Overhead Diagonal Rays)</div>
  <div class="grid" id="ceilingGrid"></div>

  <div class="meta" id="unknownBox">Unmapped RLOC16s: none</div>

  <script>
    // Use a relative URL so WebSocket works both standalone and behind Home Assistant Ingress
    const wsUrl = new URL("ws", window.location.href);
    wsUrl.protocol = wsUrl.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(wsUrl.toString());

    function sendCmd(obj) {
      if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
    }

    document.querySelectorAll("#labelButtons button[data-label]").forEach(btn => {
      btn.addEventListener("click", () => sendCmd({ action: "label", label: btn.dataset.label }));
    });
    document.getElementById("recBtn").addEventListener("click", () => sendCmd({ action: "toggle_record" }));
    document.getElementById("resetBaseBtn").addEventListener("click", () => sendCmd({ action: "reset_baseline" }));
    document.getElementById("discoverBtn").addEventListener("click", () => sendCmd({ action: "discover" }));

    function drawSpark(canvas, values, color) {
      const ctx = canvas.getContext("2d");
      const w = canvas.width = canvas.clientWidth * 2;
      const h = canvas.height = canvas.clientHeight * 2;
      ctx.clearRect(0, 0, w, h);
      if (!values || values.length < 2) return;
      const min = Math.min(...values) - 1;
      const max = Math.max(...values) + 1;
      const span = Math.max(2, max - min);
      ctx.strokeStyle = color;
      ctx.lineWidth = 3;
      ctx.beginPath();
      values.forEach((v, i) => {
        const x = (i / (values.length - 1)) * (w - 8) + 4;
        const y = h - 6 - ((v - min) / span) * (h - 12);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }

    function renderCards(container, items, isStanding) {
      container.innerHTML = "";
      items.forEach(f => {
        const card = document.createElement("div");
        card.className = "card" + (isStanding ? " standing" : "");
        const med = f.median_rssi_1s == null ? "-" : f.median_rssi_1s.toFixed(1);
        const delta = f.baseline_delta == null ? "-" : (f.baseline_delta >= 0 ? "+" : "") + f.baseline_delta.toFixed(1);
        card.innerHTML = `
          <div class="card-head">
            <strong>${f.friendly_name}</strong>
            <span class="rloc">${f.rloc16 || "unmapped"}</span>
          </div>
          <div class="metrics">
            <div class="metric"><span>1s Med</span><strong>${med}</strong></div>
            <div class="metric"><span>3s Std</span><strong>${f.std_rssi_3s.toFixed(2)}</strong></div>
            <div class="metric"><span>Delta</span><strong>${delta}</strong></div>
            <div class="metric"><span>Rate</span><strong>${f.packet_rate_hz.toFixed(1)} Hz</strong></div>
          </div>
          <canvas></canvas>
        `;
        container.appendChild(card);
        drawSpark(card.querySelector("canvas"), f.recent_medians, isStanding ? "#e3b341" : "#58a6ff");
      });
    }

    ws.onmessage = (ev) => {
      const data = JSON.parse(ev.data);
      const st = data.state;
      document.getElementById("subtitle").textContent =
        `Channel ${data.channel} | Sniffer ${data.sniffer_label} | Frames ${data.total_frames} | Quiet ${st ? st.quiet_seconds : 0}s | Baseline ${st && st.baseline_frozen ? "FROZEN" : "ADAPTING"}`;
      document.getElementById("scoreBox").textContent = `Score: ${st ? st.score.toFixed(2) : "0.00"}`;
      const badge = document.getElementById("occBadge");
      if (st && st.occupied) {
        badge.className = "badge occupied";
        badge.textContent = `OCCUPIED (${st.state.toUpperCase()})`;
      } else {
        badge.className = "badge empty";
        badge.textContent = "EMPTY";
      }

      document.querySelectorAll("#labelButtons button[data-label]").forEach(btn => {
        btn.classList.toggle("active", btn.dataset.label === data.label);
      });
      const recBtn = document.getElementById("recBtn");
      recBtn.classList.toggle("rec-on", data.recording);
      recBtn.textContent = data.recording ? "Stop Recording" : "Start Recording";
      const discBtn = document.getElementById("discoverBtn");
      discBtn.disabled = !!data.discovering;
      discBtn.textContent = data.discovering ? "Discovering..." : "Discover RLOC16";
      document.getElementById("statusBanner").textContent = data.status_message || "";

      const feats = data.features || [];
      renderCards(document.getElementById("standingGrid"), feats.filter(f => f.role === "standing"), true);
      renderCards(document.getElementById("ceilingGrid"), feats.filter(f => f.role !== "standing"), false);

      const unk = Object.entries(data.unknown_rlocs || {})
        .sort((a, b) => b[1].count - a[1].count)
        .slice(0, 6)
        .map(([k, v]) => `${k} (${v.count} @ ${v.last_rssi} dBm)`);
      document.getElementById("unknownBox").textContent = "Unmapped RLOC16s: " + (unk.length ? unk.join(", ") : "none");
    };
  </script>
</body>
</html>
"""


class WebDashboardHub:
    """Broadcasts live snapshots to connected WebSocket clients and handles UI commands."""

    def __init__(
        self,
        *,
        on_label: Callable[[GroundTruthLabel], None],
        on_toggle_record: Callable[[], None],
        on_reset_baseline: Callable[[], None],
        on_discover: Callable[[], None] | None = None,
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

    def _build_app(self) -> FastAPI:
        app = FastAPI(title="Thread RF Presence Engine")

        @app.get("/", response_class=HTMLResponse)
        async def index() -> str:
            return INDEX_HTML

        @app.get("/health")
        async def health() -> dict[str, Any]:
            return {"status": "ok", "clients": len(self._clients)}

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
        async def analyze_recording(session_id: str) -> dict[str, Any]:
            if "/" in session_id or "\\" in session_id or ".." in session_id:
                raise HTTPException(status_code=400, detail="Invalid session_id")
            target = self.recordings_dir / session_id
            if not (target / "features_1s.csv").exists():
                raise HTTPException(status_code=404, detail="Session not found")
            return analyze_session(target)

        @app.get("/api/recordings/{session_id}/features", response_class=PlainTextResponse)
        async def get_recording_features(session_id: str) -> str:
            if "/" in session_id or "\\" in session_id or ".." in session_id:
                raise HTTPException(status_code=400, detail="Invalid session_id")
            target = self.recordings_dir / session_id / "features_1s.csv"
            if not target.exists():
                raise HTTPException(status_code=404, detail="features_1s.csv not found")
            return target.read_text(encoding="utf-8")

        @app.websocket("/ws")
        async def ws_endpoint(ws: WebSocket) -> None:
            await ws.accept()
            self._clients.add(ws)
            if self._latest_payload is not None:
                await ws.send_text(self._latest_payload)
            try:
                while True:
                    msg = await ws.receive_text()
                    try:
                        cmd = json.loads(msg)
                    except json.JSONDecodeError:
                        continue
                    action = cmd.get("action")
                    if action == "label" and cmd.get("label") in VALID_LABELS:
                        self.on_label(cmd["label"])
                    elif action == "toggle_record":
                        self.on_toggle_record()
                    elif action == "reset_baseline":
                        self.on_reset_baseline()
                    elif action == "discover" and self.on_discover is not None:
                        self.on_discover()
            except WebSocketDisconnect:
                pass
            finally:
                self._clients.discard(ws)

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
    ) -> None:
        payload = json.dumps(
            {
                "channel": channel,
                "sniffer_label": sniffer_label,
                "state": asdict(state) if state is not None else None,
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
            *(self._send_safe(ws, payload, dead) for ws in list(self._clients)),
            return_exceptions=True,
        )
        for ws in dead:
            self._clients.discard(ws)

    @staticmethod
    async def _send_safe(ws: WebSocket, payload: str, dead: list[WebSocket]) -> None:
        try:
            await ws.send_text(payload)
        except Exception:
            dead.append(ws)
