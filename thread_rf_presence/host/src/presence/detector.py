"""Rule/score-based zone presence detectors with multi-zone orchestration.

Uses asymmetric Enter vs Stay logic per zone:
- ENTER requires multi-bulb correlation (2+ distinct active bulbs or standing + ceiling
  agreement) to reject isolated floor-level bunny blips (0% empty false positives).
- STAY (once occupied) accepts single-ray static shadows, noise-normalized multi-ray
  L2 shifts, or seated micro-motion on reliable rays (>= -78.5 dBm) to hold static
  sitting occupancy reliably while clearing cleanly on exit.
- Adaptive baseline updates remain strictly gated on 60+ seconds of confirmed quiet
  state per zone so activity in one room never corrupts another room's baseline.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Literal

from .models import BulbConfig, DetectorConfig, PresenceState, RayFeatures


class LivingRoomRuleDetector:
    """Multi-ray presence detector for one zone with asymmetric enter/stay logic."""

    def __init__(self, config: DetectorConfig) -> None:
        self.config = config
        self._occupied: bool = False
        self._last_above_exit_ts: float | None = None
        self._last_motion_ts: float | None = None
        self._consec_micro_motion: int = 0
        self._stale_static: bool = False
        self._quiet_since_ts: float | None = None
        self._last_eval_ts: float | None = None

    @property
    def room_quiet_for_baseline(self) -> bool:
        if self._occupied or self._quiet_since_ts is None or self._last_eval_ts is None:
            return False
        return (self._last_eval_ts - self._quiet_since_ts) >= self.config.baseline_quiet_s

    @property
    def stale_static_for_baseline(self) -> bool:
        return self._stale_static

    def reset(self) -> None:
        self._occupied = False
        self._last_above_exit_ts = None
        self._last_motion_ts = None
        self._consec_micro_motion = 0
        self._stale_static = False
        self._quiet_since_ts = None
        self._last_eval_ts = None

    def evaluate(self, features: list[RayFeatures], now: float) -> PresenceState:
        cfg = self.config
        self._last_eval_ts = now

        # Check if multiple sniffers contribute rays for the same bulb in this zone
        multi_sniffer = len({f.sniffer_id for f in features}) > 1

        bulb_scores: dict[str, float] = {}
        active_bulbs: list[str] = []
        active_distinct_bulbs: set[str] = set()
        motion_bulbs: list[str] = []
        standing_active = False
        ceiling_active_bulbs: set[str] = set()

        stay_shadow_hits = 0
        stay_micro_motion_hits = 0
        max_neg_shadow_db = 0.0
        delta_sq_sum = 0.0

        for f in features:
            score_key = f.ray_key if multi_sniffer else f.bulb_name
            # Ignore sparse rays from intermittent sniffers (e.g. 1-5% Wi-Fi delivery)
            if f.median_rssi_1s is None or f.packet_rate_hz < 0.45 or f.sample_count_3s < 2:
                bulb_scores[score_key] = 0.0
                continue

            is_reliable_ray = (
                f.baseline_ema is not None
                and f.baseline_ema >= cfg.reliable_rssi_floor_dbm
                and f.baseline_std_ema <= 1.25
            )
            ray_motion_thresh = max(cfg.motion_std_threshold_db, f.baseline_std_ema * 2.4)
            ray_shadow_thresh = max(cfg.shadow_delta_threshold_db, f.baseline_std_ema * 2.8)
            if not is_reliable_ray:
                ray_motion_thresh = max(ray_motion_thresh, 2.8)
                ray_shadow_thresh = max(ray_shadow_thresh, 4.5)

            motion_ratio = f.std_rssi_3s / ray_motion_thresh if ray_motion_thresh > 0 else 0.0
            signed_delta = f.baseline_delta if f.baseline_delta is not None else 0.0
            abs_delta = abs(signed_delta)
            neg_shadow = max(0.0, -signed_delta)
            shadow_ratio = abs_delta / ray_shadow_thresh if ray_shadow_thresh > 0 else 0.0

            if is_reliable_ray:
                if neg_shadow > max_neg_shadow_db:
                    max_neg_shadow_db = neg_shadow
                delta_sq_sum += abs_delta * abs_delta
                stay_shadow_thresh = max(
                    cfg.stay_shadow_delta_threshold_db,
                    f.baseline_std_ema * 2.2,
                )
                stay_motion_thresh = max(
                    cfg.stay_motion_std_threshold_db,
                    f.baseline_std_ema * 2.1,
                )
                if f.role == "standing" and f.baseline_std_ema <= 0.45:
                    stay_shadow_thresh = min(stay_shadow_thresh, 1.4)

                # Static shadow STAY requires negative RF attenuation (actual body shadowing)
                # so positive RSSI recovery when leaving a room never deadlocks STAY.
                if neg_shadow >= stay_shadow_thresh:
                    stay_shadow_hits += 1
                if f.std_rssi_3s >= stay_motion_thresh:
                    stay_micro_motion_hits += 1

            weight = cfg.standing_weight if f.role == "standing" else cfg.ceiling_weight
            ray_triggered = is_reliable_ray and (motion_ratio >= 1.0 or shadow_ratio >= 1.0)

            if ray_triggered:
                active_bulbs.append(score_key)
                active_distinct_bulbs.add(f.bulb_name)
                if motion_ratio >= 1.0:
                    motion_bulbs.append(score_key)
                if f.role == "standing":
                    standing_active = True
                else:
                    ceiling_active_bulbs.add(f.bulb_name)
                contrib = weight * max(motion_ratio, shadow_ratio)
            elif is_reliable_ray and max(motion_ratio, shadow_ratio) >= 0.65:
                contrib = 0.3 * weight * max(motion_ratio, shadow_ratio)
            elif not is_reliable_ray and max(motion_ratio, shadow_ratio) >= 1.0:
                # Weak deep-fade rays (< -77 dBm) can only add a bounded hint; they can never
                # solo-trigger ENTER, solo-hold STAY, or starve baseline quiet timers.
                contrib = min(0.3, 0.2 * max(motion_ratio, shadow_ratio))
            else:
                contrib = 0.0

            bulb_scores[score_key] = round(contrib, 3)

        ceiling_active_count = len(ceiling_active_bulbs)
        l2_delta = math.sqrt(delta_sq_sum)
        raw_score = sum(bulb_scores.values())
        score = min(10.0, round(raw_score, 3))

        # Track genuine correlated multi-ray motion (never let 1 single glitchy ray hold STAY
        # or prevent stale-static baseline healing!)
        if stay_micro_motion_hits >= 2 or len(motion_bulbs) >= 2:
            self._consec_micro_motion += 1
        else:
            self._consec_micro_motion = 0

        real_motion_now = len(motion_bulbs) >= 2 or self._consec_micro_motion >= 2

        # Require 2+ distinct bulbs (not just 2 sniffers hearing 1 bulb) to ENTER occupied
        multi_bulb_corroborated = len(active_distinct_bulbs) >= cfg.min_active_bulbs or (
            standing_active and ceiling_active_count >= 1
        )

        # Determine whether static occupancy has gone stale without any real human motion
        stale_limit = (
            cfg.deep_shadow_stale_s
            if max_neg_shadow_db >= cfg.deep_shadow_delta_db
            else cfg.static_stale_s
        )
        if self._occupied and real_motion_now:
            self._last_motion_ts = now

        static_age = (now - self._last_motion_ts) if self._last_motion_ts is not None else 0.0
        self._stale_static = (
            self._occupied and not real_motion_now and stale_limit > 0 and static_age >= stale_limit
        )

        stay_supported = real_motion_now or (
            not self._stale_static
            and (
                stay_shadow_hits >= 1
                or (l2_delta >= cfg.stay_l2_delta_threshold_db and max_neg_shadow_db >= 0.8)
                or (score >= cfg.exit_score_threshold and max_neg_shadow_db >= 0.8)
            )
        )

        if not self._occupied:
            if multi_bulb_corroborated and score >= cfg.enter_score_threshold:
                self._occupied = True
                self._last_above_exit_ts = now
                self._last_motion_ts = now
                self._stale_static = False
        else:
            if stay_supported:
                self._last_above_exit_ts = now
            elif (
                self._last_above_exit_ts is None
                or (now - self._last_above_exit_ts) >= cfg.occupied_hold_s
            ):
                self._occupied = False
                self._last_above_exit_ts = None
                self._last_motion_ts = None
                self._stale_static = False

        is_instant_quiet = not self._occupied and len(active_bulbs) == 0
        if is_instant_quiet:
            if self._quiet_since_ts is None:
                self._quiet_since_ts = now
            quiet_seconds = now - self._quiet_since_ts
        else:
            self._quiet_since_ts = None
            quiet_seconds = 0.0

        baseline_frozen = quiet_seconds < cfg.baseline_quiet_s

        state: Literal["empty", "motion", "occupied_static"]
        if not self._occupied:
            state = "empty"
        elif len(motion_bulbs) >= 1:
            state = "motion"
        else:
            state = "occupied_static"

        return PresenceState(
            zone=cfg.zone,
            timestamp=now,
            score=score,
            occupied=self._occupied,
            state=state,
            active_bulbs=active_bulbs,
            standing_active=standing_active,
            ceiling_active_count=ceiling_active_count,
            quiet_seconds=round(quiet_seconds, 1),
            baseline_frozen=baseline_frozen,
            bulb_scores=bulb_scores,
        )


ZoneRuleDetector = LivingRoomRuleDetector


class MultiZoneDetector:
    """Runs independent per-zone presence detectors over a multi-sniffer ray matrix."""

    def __init__(
        self,
        bulbs: list[BulbConfig],
        sniffer_zones: dict[str, str],
        config: DetectorConfig,
    ) -> None:
        self.config = config
        self._bulbs_by_name: dict[str, BulbConfig] = {b.name: b for b in bulbs}
        self._sniffer_zones: dict[str, str] = {
            k.strip().lower(): v.strip().lower() for k, v in sniffer_zones.items()
        }

        ordered_zones: list[str] = []
        primary = config.zone.strip().lower()
        if primary:
            ordered_zones.append(primary)
        for b in bulbs:
            if b.zone not in ordered_zones:
                ordered_zones.append(b.zone)
        for sz in self._sniffer_zones.values():
            if sz not in ordered_zones:
                ordered_zones.append(sz)

        self.zones: list[str] = ordered_zones
        self._detectors: dict[str, ZoneRuleDetector] = {
            z: ZoneRuleDetector(replace(config, zone=z)) for z in self.zones
        }

    def register_sniffer_zone(self, sniffer_id: str, zone: str) -> None:
        sid = sniffer_id.strip().lower()
        z = zone.strip().lower()
        self._sniffer_zones[sid] = z
        if z not in self._detectors:
            self.zones.append(z)
            self._detectors[z] = ZoneRuleDetector(replace(self.config, zone=z))

    def room_quiet_map(self) -> dict[str, bool]:
        return {z: det.room_quiet_for_baseline for z, det in self._detectors.items()}

    def stale_static_map(self) -> dict[str, bool]:
        return {z: det.stale_static_for_baseline for z, det in self._detectors.items()}

    def reset(self, zone: str | None = None) -> None:
        if zone is not None:
            det = self._detectors.get(zone)
            if det is not None:
                det.reset()
            return
        for det in self._detectors.values():
            det.reset()

    def features_for_zone(self, all_features: list[RayFeatures], zone: str) -> list[RayFeatures]:
        """Select the rays that govern presence in `zone`.

        1. Prefer rays from a sniffer located inside `zone` hearing bulbs belonging to `zone`
           (or explicitly cross-linked via `extra_zones`, such as Kitchen Table -> Living Room).
        2. If no local sniffer has active telemetry for `zone` (e.g., Hall without a dedicated
           XIAO, or a room whose XIAO is not yet plugged in), fall back to neighboring sniffers
           hearing bulbs physically located in `zone`.
        """
        local_rays: list[RayFeatures] = []
        neighbor_rays: list[RayFeatures] = []

        for f in all_features:
            bulb = self._bulbs_by_name.get(f.bulb_name)
            bulb_zone = bulb.zone if bulb is not None else f.zone
            extra_zones = bulb.extra_zones if bulb is not None else []
            sniffer_zone = self._sniffer_zones.get(f.sniffer_id, f.sniffer_id)

            if sniffer_zone == zone and (bulb_zone == zone or zone in extra_zones):
                local_rays.append(f)
            elif bulb_zone == zone and f.last_rssi is not None:
                neighbor_rays.append(f)

        # Zones with a deployed local sniffer (living_room, kitchen, bedroom) must ONLY use
        # their local sniffer so rays passing through neighboring rooms (e.g. Living Room ->
        # Bedroom crossing the Office) never leak occupancy into an empty room.
        has_local_sniffer = zone in self._sniffer_zones.values()
        if has_local_sniffer:
            return local_rays

        live_neighbors = [r for r in neighbor_rays if r.packet_rate_hz >= 0.45]
        if live_neighbors:
            # For snifferless zones (Hall, or Office before its XIAO is deployed), use only
            # the primary sniffer (configured default zone) if it hears the room cleanly, or
            # the single strongest-hearing neighbor sniffer. Mixing sniffers from other occupied
            # rooms (like Bedroom -> Office while sleeping in Bedroom) causes cross-room leakage.
            by_sniffer: dict[str, list[RayFeatures]] = {}
            for r in live_neighbors:
                by_sniffer.setdefault(r.sniffer_id, []).append(r)

            primary_zone = self.config.zone.strip().lower()
            primary_sids = [sid for sid, sz in self._sniffer_zones.items() if sz == primary_zone]
            for psid in primary_sids:
                if psid in by_sniffer and len(by_sniffer[psid]) >= 1:
                    return by_sniffer[psid]

            best_sid = max(
                by_sniffer,
                key=lambda s: (
                    len(by_sniffer[s]),
                    sum(
                        (r.baseline_ema if r.baseline_ema is not None else -95.0)
                        for r in by_sniffer[s]
                    )
                    / max(1, len(by_sniffer[s])),
                ),
            )
            return by_sniffer[best_sid]
        if neighbor_rays:
            return neighbor_rays
        return local_rays

    def evaluate(self, all_features: list[RayFeatures], now: float) -> dict[str, PresenceState]:
        states: dict[str, PresenceState] = {}
        for z in self.zones:
            z_feats = self.features_for_zone(all_features, z)
            states[z] = self._detectors[z].evaluate(z_feats, now)
        return states
