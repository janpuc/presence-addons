"""Ground-truth session recorder and feasibility analyzer."""

from __future__ import annotations

import csv
import json
import shutil
import statistics
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .models import VALID_LABELS, AppConfig, GroundTruthLabel, PresenceState, RawFrame, RayFeatures

RAW_FRAME_COLUMNS = [
    "host_ts",
    "device_ts_us",
    "sniffer_id",
    "src",
    "mode",
    "bulb_name",
    "rssi",
    "lqi",
    "frame_type",
    "label",
]

FEATURE_COLUMNS = [
    "timestamp",
    "sniffer_id",
    "zone",
    "bulb_name",
    "role",
    "rloc16",
    "last_rssi",
    "median_rssi_1s",
    "std_rssi_3s",
    "var_rssi_3s",
    "packet_rate_hz",
    "baseline_ema",
    "baseline_delta",
    "baseline_frozen",
    "living_room_score",
    "occupied",
    "detector_state",
    "label",
]


class SessionRecorder:
    """Streams raw frames, 1-second feature vectors, and ground-truth labels to CSV/JSONL."""

    def __init__(self, output_dir: str | Path, config: AppConfig) -> None:
        self.base_dir = Path(output_dir)
        self.config = config
        self.session_dir: Path | None = None
        self.active: bool = False
        self.started_at: float | None = None
        self.current_label: GroundTruthLabel = "unlabeled"
        self.raw_count: int = 0
        self.feature_rows: int = 0

        self._raw_fh: Any = None
        self._raw_writer: Any = None
        self._feat_fh: Any = None
        self._feat_writer: Any = None
        self._labels_fh: Any = None

    def start(self, label: GroundTruthLabel = "unlabeled") -> Path:
        if self.active and self.session_dir is not None:
            return self.session_dir

        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        self.session_dir = self.base_dir / stamp
        self.session_dir.mkdir(parents=True, exist_ok=True)

        self._raw_fh = (self.session_dir / "raw_frames.csv").open("w", newline="", encoding="utf-8")
        self._raw_writer = csv.writer(self._raw_fh)
        self._raw_writer.writerow(RAW_FRAME_COLUMNS)

        self._feat_fh = (self.session_dir / "features_1s.csv").open(
            "w", newline="", encoding="utf-8"
        )
        self._feat_writer = csv.writer(self._feat_fh)
        self._feat_writer.writerow(FEATURE_COLUMNS)

        self._labels_fh = (self.session_dir / "labels.jsonl").open("w", encoding="utf-8")

        meta = {
            "started_at_utc": datetime.now(UTC).isoformat(),
            "sniffer_id": self.config.sniffer.id,
            "sniffers": [{"id": s.id, "zone": s.zone, "ip": s.ip} for s in self.config.sniffers],
            "channel": self.config.sniffer.channel,
            "antenna": self.config.sniffer.antenna,
            "ping_interval_ms": self.config.pinger.interval_ms,
            "zone": self.config.detector.zone,
            "bulbs": [
                {
                    "name": b.name,
                    "friendly_name": b.friendly_name,
                    "zone": b.zone,
                    "extra_zones": b.extra_zones,
                    "role": b.role,
                    "ipv6": b.ipv6,
                    "rloc16": b.rloc16,
                }
                for b in self.config.bulbs
            ],
        }
        (self.session_dir / "metadata.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )

        self.active = True
        self.started_at = time.time()
        self.raw_count = 0
        self.feature_rows = 0
        self.set_label(label)
        self._prune_old_sessions()
        return self.session_dir

    def _prune_old_sessions(self) -> None:
        max_keep = max(1, int(self.config.recording.max_sessions))
        if not self.base_dir.exists():
            return
        sessions = sorted(
            (p for p in self.base_dir.iterdir() if p.is_dir()),
            key=lambda p: p.name,
            reverse=True,
        )
        for old_dir in sessions[max_keep:]:
            if old_dir != self.session_dir:
                shutil.rmtree(old_dir, ignore_errors=True)

    def maybe_rotate(self, now: float | None = None) -> bool:
        """Rotate to a fresh timestamped session directory when rotate_hours elapses."""
        if not self.active or self.started_at is None:
            return False
        rotate_s = float(self.config.recording.rotate_hours) * 3600.0
        if rotate_s <= 0:
            return False
        now_ts = time.time() if now is None else now
        if (now_ts - self.started_at) < rotate_s:
            return False
        keep_label = self.current_label
        self.stop()
        self.start(label=keep_label)
        return True

    def set_label(self, label: GroundTruthLabel) -> None:
        if label not in VALID_LABELS:
            raise ValueError(f"Invalid label {label!r}; valid: {VALID_LABELS}")
        self.current_label = label
        if self.active and self._labels_fh is not None:
            event = {"ts": time.time(), "label": label}
            self._labels_fh.write(json.dumps(event) + "\n")
            self._labels_fh.flush()

    def write_frame(self, frame: RawFrame, bulb_name: str | None) -> None:
        if not self.active or self._raw_writer is None:
            return
        self._raw_writer.writerow(
            [
                f"{frame.host_ts:.6f}",
                frame.device_ts_us,
                frame.sniffer_id,
                frame.src,
                frame.mode,
                bulb_name or "",
                frame.rssi,
                frame.lqi,
                frame.frame_type,
                self.current_label,
            ]
        )
        self.raw_count += 1
        if self.raw_count % 25 == 0:
            self._raw_fh.flush()

    def write_features(self, features: list[RayFeatures], state: PresenceState) -> None:
        self.write_multi_zone_features(features, {state.zone: state}, default_state=state)

    def write_multi_zone_features(
        self,
        features: list[RayFeatures],
        zone_states: dict[str, PresenceState],
        *,
        default_state: PresenceState | None = None,
    ) -> None:
        if not self.active or self._feat_writer is None:
            return
        fallback = default_state or next(iter(zone_states.values()), None)
        for f in features:
            st = zone_states.get(f.zone) or fallback
            if st is None:
                continue
            self._feat_writer.writerow(
                [
                    f"{f.timestamp:.3f}",
                    f.sniffer_id,
                    st.zone,
                    f.bulb_name,
                    f.role,
                    f.rloc16 or "",
                    "" if f.last_rssi is None else f.last_rssi,
                    "" if f.median_rssi_1s is None else f"{f.median_rssi_1s:.2f}",
                    f"{f.std_rssi_3s:.3f}",
                    f"{f.var_rssi_3s:.3f}",
                    f"{f.packet_rate_hz:.2f}",
                    "" if f.baseline_ema is None else f"{f.baseline_ema:.2f}",
                    "" if f.baseline_delta is None else f"{f.baseline_delta:.2f}",
                    int(f.baseline_frozen),
                    f"{st.score:.3f}",
                    int(st.occupied),
                    st.state,
                    self.current_label,
                ]
            )
            self.feature_rows += 1
        self._feat_fh.flush()

    def stop(self) -> None:
        if not self.active:
            return
        self.active = False
        self.started_at = None
        for fh in (self._raw_fh, self._feat_fh, self._labels_fh):
            if fh is not None:
                try:
                    fh.flush()
                    fh.close()
                except Exception:
                    pass
        self._raw_fh = None
        self._feat_fh = None
        self._labels_fh = None
        self._raw_writer = None
        self._feat_writer = None


def analyze_session(session_dir: str | Path, *, zone: str | None = None) -> dict[str, Any]:
    """Summarize a recorded feasibility session across ground-truth labels and rays."""
    path = Path(session_dir)
    feat_csv = path / "features_1s.csv"
    if not feat_csv.exists():
        raise FileNotFoundError(f"features_1s.csv not found in {path}")

    by_label_bulb: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    by_label_ticks: dict[str, dict[str, tuple[float, bool]]] = defaultdict(dict)
    seen_sniffers: set[str] = set()
    seen_zones: set[str] = set()

    with feat_csv.open("r", encoding="utf-8", newline="") as fh:
        rows_all = list(csv.DictReader(fh))

    for row in rows_all:
        seen_sniffers.add(row.get("sniffer_id") or "")
        seen_zones.add(row.get("zone") or "")

    multi_sniffer = len({s for s in seen_sniffers if s}) > 1
    for row in rows_all:
        row_zone = row.get("zone") or ""
        if zone is not None and row_zone != zone:
            continue
        label = row.get("label") or "unlabeled"
        bulb = f"{row['sniffer_id']}:{row['bulb_name']}" if multi_sniffer else row["bulb_name"]
        by_label_bulb[label][bulb].append(row)
        ts = (
            f"{row_zone}:{row['timestamp']}"
            if zone is None and len(seen_zones) > 1
            else row["timestamp"]
        )
        by_label_ticks[label][ts] = (
            float(row["living_room_score"]),
            row["occupied"] == "1",
        )

    summary: dict[str, Any] = {
        "session_dir": str(path),
        "zones": sorted(z for z in seen_zones if z),
        "sniffers": sorted(s for s in seen_sniffers if s),
        "labels": {},
    }
    for label, bulb_map in sorted(by_label_bulb.items()):
        ticks = by_label_ticks[label]
        occ_count = sum(1 for _, occ in ticks.values() if occ)
        scores = [sc for sc, _ in ticks.values()]
        bulbs_stats: dict[str, Any] = {}
        for bulb, rows in sorted(bulb_map.items()):
            stds = [float(r["std_rssi_3s"]) for r in rows]
            deltas = [abs(float(r["baseline_delta"])) for r in rows if r["baseline_delta"] != ""]
            medians = [float(r["median_rssi_1s"]) for r in rows if r["median_rssi_1s"] != ""]
            rates = [float(r["packet_rate_hz"]) for r in rows]
            role = rows[0]["role"] if rows else "ceiling"
            stds_sorted = sorted(stds)
            p95_std = stds_sorted[int(0.95 * (len(stds_sorted) - 1))] if stds_sorted else 0.0
            bulbs_stats[bulb] = {
                "role": role,
                "samples": len(rows),
                "median_rssi": round(statistics.median(medians), 2) if medians else None,
                "mean_std_3s": round(statistics.mean(stds), 2) if stds else 0.0,
                "p95_std_3s": round(p95_std, 2),
                "mean_abs_delta": round(statistics.mean(deltas), 2) if deltas else None,
                "max_abs_delta": round(max(deltas), 2) if deltas else None,
                "mean_rate_hz": round(statistics.mean(rates), 2) if rates else 0.0,
            }

        summary["labels"][label] = {
            "seconds": len(ticks),
            "occupied_pct": round(100.0 * occ_count / max(1, len(ticks)), 1),
            "mean_score": round(statistics.mean(scores), 2) if scores else 0.0,
            "bulbs": bulbs_stats,
        }

    return summary
