"""Sliding-window RF feature extraction and adaptive baseline tracking across multiple sniffers."""

from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import dataclass, field

from .models import (
    BulbConfig,
    DetectorConfig,
    RawFrame,
    RayFeatures,
    SnifferNodeConfig,
    normalize_hex_addr,
)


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
    sniffer_id: str
    bulb: BulbConfig
    samples: deque[tuple[float, int]] = field(default_factory=deque)
    recent_medians: deque[float] = field(default_factory=lambda: deque(maxlen=30))
    last_rssi: int | None = None
    baseline_ema: float | None = None
    baseline_std_ema: float = 0.6
    baseline_seed_samples: list[float] = field(default_factory=list)
    baseline_seed_stds: list[float] = field(default_factory=list)
    calm_positive_since: float | None = None


class SlidingWindowFeatureExtractor:
    """Computes per-(sniffer_id, bulb_name) median RSSI, variance, shadow delta, and baseline."""

    def __init__(
        self,
        sniffer_id: str,
        bulbs: list[BulbConfig],
        config: DetectorConfig,
        sniffers: list[SnifferNodeConfig] | None = None,
    ) -> None:
        self.sniffer_id = sniffer_id.strip().lower()
        self.config = config
        self.bulbs = list(bulbs)
        self._bulbs_by_name: dict[str, BulbConfig] = {b.name: b for b in self.bulbs}
        self._sniffer_zones: dict[str, str] = {}
        for s in sniffers or []:
            self._sniffer_zones[s.id.strip().lower()] = s.zone.strip().lower()
        if self.sniffer_id not in self._sniffer_zones:
            self._sniffer_zones[self.sniffer_id] = config.zone.strip().lower()

        self._buffers: dict[tuple[str, str], _RayBuffer] = {}
        # Pre-register local and explicitly cross-linked rays so UI cards exist immediately
        if sniffers:
            for s in sniffers:
                sid = s.id.strip().lower()
                sz = s.zone.strip().lower()
                for b in self.bulbs:
                    if b.zone == sz or sz in b.extra_zones:
                        self._buffers[(sid, b.name)] = _RayBuffer(sniffer_id=sid, bulb=b)
        else:
            for b in self.bulbs:
                self._buffers[(self.sniffer_id, b.name)] = _RayBuffer(
                    sniffer_id=self.sniffer_id, bulb=b
                )

        self._rloc_to_bulb: dict[str, str] = {}
        self._ext_to_bulb: dict[str, str] = {}
        self.unknown_rlocs: dict[str, dict[str, float | int]] = {}
        self.total_frames: int = 0
        self.mapped_frames: int = 0
        self.rebuild_index()

    def rebuild_index(self) -> None:
        prev_rloc_by_bulb = {bname: rloc for rloc, bname in self._rloc_to_bulb.items()}
        self._rloc_to_bulb.clear()
        self._ext_to_bulb.clear()
        changed_bulbs: set[str] = set()
        for b in self.bulbs:
            norm = normalize_hex_addr(b.rloc16) if b.rloc16 else None
            if prev_rloc_by_bulb.get(b.name) != norm and prev_rloc_by_bulb.get(b.name) is not None:
                changed_bulbs.add(b.name)
            if norm:
                self._rloc_to_bulb[norm] = b.name
            ext = _normalize_ext_mac(b.ext_mac)
            if ext:
                self._ext_to_bulb[ext] = b.name

        # Clear stale samples/baselines for any bulb whose RLOC16 mapping changed
        if changed_bulbs:
            for (_sid, bname), buf in self._buffers.items():
                if bname in changed_bulbs:
                    buf.samples.clear()
                    buf.recent_medians.clear()
                    buf.last_rssi = None
                    buf.baseline_ema = None
                    buf.baseline_std_ema = 0.6
                    buf.baseline_seed_samples.clear()
                    buf.baseline_seed_stds.clear()
                    buf.calm_positive_since = None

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
        sid = frame.sniffer_id.strip().lower()
        if sid not in self._sniffer_zones:
            self._sniffer_zones[sid] = sid
        key = (sid, bulb_name)
        buf = self._buffers.get(key)
        if buf is None:
            buf = _RayBuffer(sniffer_id=sid, bulb=self._bulbs_by_name[bulb_name])
            self._buffers[key] = buf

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

    def reset_baselines(self, zone: str | None = None) -> None:
        for buf in self._buffers.values():
            if zone is not None:
                sz = self._sniffer_zones.get(buf.sniffer_id, buf.sniffer_id)
                if buf.bulb.zone != zone and sz != zone and zone not in buf.bulb.extra_zones:
                    continue
            buf.baseline_ema = None
            buf.baseline_std_ema = 0.6
            buf.baseline_seed_samples.clear()
            buf.baseline_seed_stds.clear()
            buf.calm_positive_since = None

    def _is_ray_quiet_for_baseline(
        self,
        sniffer_id: str,
        bulb: BulbConfig,
        room_quiet: bool | dict[str, bool],
    ) -> bool:
        if isinstance(room_quiet, bool):
            return room_quiet
        sz = self._sniffer_zones.get(sniffer_id, sniffer_id)
        if sz == bulb.zone:
            return bool(room_quiet.get(bulb.zone, False))
        # Cross-room ray: adapt baseline only when both endpoint zones are quiet
        zones_to_check = [z for z in (sz, bulb.zone) if z in room_quiet]
        if not zones_to_check:
            return False
        return all(room_quiet[z] for z in zones_to_check)

    def snapshot(
        self,
        now: float,
        *,
        room_quiet: bool | dict[str, bool],
        stale_zones: dict[str, bool] | None = None,
    ) -> list[RayFeatures]:
        """Compute current sliding-window features across all active/configured rays."""
        win_med = self.config.window_median_s
        win_var = self.config.window_variance_s
        win_shadow = self.config.window_shadow_s
        max_win = max(win_med, win_var, win_shadow)
        quiet_std_cap = self.config.motion_std_threshold_db * 0.9
        alpha = self.config.baseline_ema_alpha
        pos_heal_db = self.config.positive_heal_delta_db
        pos_heal_s = self.config.positive_heal_s

        results: list[RayFeatures] = []
        for (sid, _bname), buf in self._buffers.items():
            bulb = buf.bulb
            prune_before = now - max_win - 1.0
            while buf.samples and buf.samples[0][0] < prune_before:
                buf.samples.popleft()

            s1 = [rssi for ts, rssi in buf.samples if ts >= now - win_med]
            s3 = [rssi for ts, rssi in buf.samples if ts >= now - win_var]
            s5 = [rssi for ts, rssi in buf.samples if ts >= now - win_shadow]

            median_1s = float(statistics.median(s1)) if s1 else None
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

            ray_quiet = self._is_ray_quiet_for_baseline(sid, bulb, room_quiet)
            sz = self._sniffer_zones.get(sid, sid)
            ray_stale = bool(
                stale_zones and (stale_zones.get(bulb.zone, False) or stale_zones.get(sz, False))
            )

            baseline_frozen = True
            if median_1s is not None and shadow_rssi is not None:
                buf.recent_medians.append(median_1s)
                ray_calm = std_3s <= quiet_std_cap

                # Track sustained calm positive RSSI (stronger than baseline -> inverted
                # boot-while-occupied baseline or opened door, never human shadowing).
                # Require low variance (std <= 1.0 dB) so fading multipath-null rays
                # cannot heal upward on transient peaks.
                if (
                    buf.baseline_ema is not None
                    and std_3s <= 1.0
                    and (shadow_rssi - buf.baseline_ema) >= pos_heal_db
                ):
                    if buf.calm_positive_since is None:
                        buf.calm_positive_since = now
                else:
                    buf.calm_positive_since = None

                positive_healing = (
                    buf.calm_positive_since is not None
                    and (now - buf.calm_positive_since) >= pos_heal_s
                )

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
                elif ray_calm and (ray_quiet or positive_healing or ray_stale):
                    eff_alpha = 0.08 if positive_healing else (0.04 if ray_stale else alpha)
                    buf.baseline_ema = (
                        1.0 - eff_alpha
                    ) * buf.baseline_ema + eff_alpha * shadow_rssi
                    buf.baseline_std_ema = max(
                        0.35, (1.0 - alpha) * buf.baseline_std_ema + alpha * std_3s
                    )
                    baseline_frozen = False
                elif ray_quiet:
                    # Even if one noisy ray (e.g. a multipath fade null) exceeds ray_calm while
                    # the room itself is confirmed empty, keep learning its true empty-room noise
                    # floor so it does not impersonate a calm ray.
                    buf.baseline_std_ema = max(
                        0.35, (1.0 - alpha) * buf.baseline_std_ema + alpha * min(std_3s, 4.0)
                    )

            delta = (
                round(shadow_rssi - buf.baseline_ema, 3)
                if (shadow_rssi is not None and buf.baseline_ema is not None)
                else None
            )

            results.append(
                RayFeatures(
                    sniffer_id=sid,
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
                    zone=bulb.zone,
                )
            )

        return results
