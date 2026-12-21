"""Sliding-window RF feature extraction and adaptive baseline tracking."""

from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import dataclass, field

from .models import BulbConfig, DetectorConfig, RawFrame, RayFeatures, normalize_hex_addr


def _normalize_ext_mac(ext_mac: str | None) -> str | None:
    if not ext_mac:
        return None
    cleaned = ext_mac.strip().lower().replace(":", "").replace("-", "")
    if cleaned.startswith("0x"):
        cleaned = cleaned[2:]
    if len(cleaned) != 16:
        return None
    try:
        return f"0x{int(cleaned, 16):016x}"
    except ValueError:
        return None


@dataclass
class _RayBuffer:
    bulb: BulbConfig
    samples: deque[tuple[float, int]] = field(default_factory=deque)
    recent_medians: deque[float] = field(default_factory=lambda: deque(maxlen=30))
    last_rssi: int | None = None
    baseline_ema: float | None = None
    baseline_std_ema: float = 0.6
    baseline_seed_samples: list[float] = field(default_factory=list)
    baseline_seed_stds: list[float] = field(default_factory=list)


class SlidingWindowFeatureExtractor:
    """Computes per-ray 1s median RSSI, 3s variance/std, 5s smoothed shadow delta, and baseline."""

    def __init__(
        self,
        sniffer_id: str,
        bulbs: list[BulbConfig],
        config: DetectorConfig,
    ) -> None:
        self.sniffer_id = sniffer_id
        self.config = config
        self.bulbs = list(bulbs)
        self._buffers: dict[str, _RayBuffer] = {b.name: _RayBuffer(bulb=b) for b in bulbs}
        self._rloc_to_bulb: dict[str, str] = {}
        self._ext_to_bulb: dict[str, str] = {}
        self.unknown_rlocs: dict[str, dict[str, float | int]] = {}
        self.total_frames: int = 0
        self.mapped_frames: int = 0
        self.rebuild_index()

    def rebuild_index(self) -> None:
        self._rloc_to_bulb.clear()
        self._ext_to_bulb.clear()
        for b in self.bulbs:
            if b.rloc16:
                norm = normalize_hex_addr(b.rloc16)
                if norm:
                    self._rloc_to_bulb[norm] = b.name
            ext = _normalize_ext_mac(b.ext_mac)
            if ext:
                self._ext_to_bulb[ext] = b.name

    def resolve_bulb_name(self, frame: RawFrame) -> str | None:
        src = normalize_hex_addr(frame.src)
        if src is None:
            return None
        if frame.mode == 2:
            return self._rloc_to_bulb.get(src)
        if frame.mode == 3:
            return self._ext_to_bulb.get(src)
        return None

    def ingest(self, frame: RawFrame) -> None:
        self.total_frames += 1
        bulb_name = self.resolve_bulb_name(frame)
        if bulb_name is None:
            entry = self.unknown_rlocs.get(frame.src)
            if entry is None:
                self.unknown_rlocs[frame.src] = {
                    "count": 1,
                    "last_rssi": frame.rssi,
                    "last_ts": frame.host_ts,
                    "mode": frame.mode,
                }
            else:
                entry["count"] = int(entry["count"]) + 1
                entry["last_rssi"] = frame.rssi
                entry["last_ts"] = frame.host_ts
            return

        self.mapped_frames += 1
        buf = self._buffers[bulb_name]
        buf.samples.append((frame.host_ts, frame.rssi))
        buf.last_rssi = frame.rssi

        max_win = max(
            self.config.window_variance_s,
            self.config.window_median_s,
            self.config.window_shadow_s,
        )
        cutoff = frame.host_ts - max_win - 1.0
        while buf.samples and buf.samples[0][0] < cutoff:
            buf.samples.popleft()

    def reset_baselines(self) -> None:
        for buf in self._buffers.values():
            buf.baseline_ema = None
            buf.baseline_std_ema = 0.6
            buf.baseline_seed_samples.clear()
            buf.baseline_seed_stds.clear()

    def snapshot(self, now: float, *, room_quiet: bool) -> list[RayFeatures]:
        """Compute current sliding-window features across all configured bulbs.

        `room_quiet` must be True ONLY when the room has been confirmed quiet for
        at least `baseline_quiet_s` (60s+) so static sitting shadows never drift
        into the baseline EMA.
        """
        win_med = self.config.window_median_s
        win_var = self.config.window_variance_s
        win_shadow = self.config.window_shadow_s
        max_win = max(win_med, win_var, win_shadow)
        quiet_std_cap = self.config.motion_std_threshold_db * 0.9
        alpha = self.config.baseline_ema_alpha

        results: list[RayFeatures] = []
        for bulb in self.bulbs:
            buf = self._buffers[bulb.name]
            prune_before = now - max_win - 1.0
            while buf.samples and buf.samples[0][0] < prune_before:
                buf.samples.popleft()

            s1 = [rssi for ts, rssi in buf.samples if ts >= now - win_med]
            s3 = [rssi for ts, rssi in buf.samples if ts >= now - win_var]
            s5 = [rssi for ts, rssi in buf.samples if ts >= now - win_shadow]

            median_1s = float(statistics.median(s1)) if s1 else None
            # 5s trimmed/mean RSSI resolves sub-dB static sitting shadows cleanly without
            # integer-dB quantization jitter
            if len(s5) >= 3:
                s5_sorted = sorted(s5)
                shadow_rssi = float(statistics.mean(s5_sorted[1:-1]))
            elif s5:
                shadow_rssi = float(statistics.mean(s5))
            else:
                shadow_rssi = median_1s

            if len(s3) >= 2:
                var_3s = float(statistics.pvariance(s3))
                std_3s = math.sqrt(var_3s)
            else:
                var_3s = 0.0
                std_3s = 0.0

            pkt_rate = len(s3) / win_var if win_var > 0 else 0.0

            # Seed baseline from initial calm samples (sub-dB mean), then update ONLY when
            # the room is confirmed quiet for 60s+
            baseline_frozen = True
            if median_1s is not None and shadow_rssi is not None:
                buf.recent_medians.append(median_1s)
                ray_calm = std_3s <= quiet_std_cap
                if buf.baseline_ema is None:
                    if ray_calm:
                        buf.baseline_seed_samples.append(shadow_rssi)
                        buf.baseline_seed_stds.append(std_3s)
                        if len(buf.baseline_seed_samples) >= 3:
                            buf.baseline_ema = float(statistics.mean(buf.baseline_seed_samples))
                            buf.baseline_std_ema = max(
                                0.35, float(statistics.mean(buf.baseline_seed_stds))
                            )
                            baseline_frozen = False
                elif room_quiet and ray_calm:
                    buf.baseline_ema = (1.0 - alpha) * buf.baseline_ema + alpha * shadow_rssi
                    buf.baseline_std_ema = max(
                        0.35, (1.0 - alpha) * buf.baseline_std_ema + alpha * std_3s
                    )
                    baseline_frozen = False

            delta = (
                round(shadow_rssi - buf.baseline_ema, 3)
                if (shadow_rssi is not None and buf.baseline_ema is not None)
                else None
            )

            results.append(
                RayFeatures(
                    sniffer_id=self.sniffer_id,
                    bulb_name=bulb.name,
                    friendly_name=bulb.friendly_name,
                    role=bulb.role,
                    rloc16=bulb.rloc16,
                    timestamp=now,
                    last_rssi=buf.last_rssi,
                    median_rssi_1s=median_1s,
                    std_rssi_3s=std_3s,
                    var_rssi_3s=var_3s,
                    packet_rate_hz=pkt_rate,
                    baseline_ema=buf.baseline_ema,
                    baseline_std_ema=round(buf.baseline_std_ema, 3),
                    baseline_delta=delta,
                    baseline_frozen=baseline_frozen,
                    sample_count_1s=len(s1),
                    sample_count_3s=len(s3),
                    recent_medians=list(buf.recent_medians),
                )
            )

        return results
