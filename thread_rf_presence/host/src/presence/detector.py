"""Phase 1 rule/score-based Living Room presence detector.

Uses asymmetric Enter vs Stay logic:
- ENTER requires multi-bulb correlation (2+ active bulbs or standing + ceiling
  agreement) to reject isolated floor-level bunny blips (0% empty false positives).
- STAY (once occupied) accepts single-ray static shadows, noise-normalized multi-ray
  L2 shifts, or seated micro-motion to hold static sitting occupancy reliably without
  requiring a sniffer directly across the seating area.
- Adaptive baseline updates remain strictly gated on 60+ seconds of confirmed quiet
  room state (not occupied and zero active rays).
"""

from __future__ import annotations

import math
from typing import Literal

from .models import DetectorConfig, PresenceState, RayFeatures


class LivingRoomRuleDetector:
    """Multi-ray presence detector with asymmetric enter/stay logic and quiet baseline gating."""

    def __init__(self, config: DetectorConfig) -> None:
        self.config = config
        self._occupied: bool = False
        self._last_above_exit_ts: float | None = None
        self._quiet_since_ts: float | None = None
        self._last_eval_ts: float | None = None

    @property
    def room_quiet_for_baseline(self) -> bool:
        if self._occupied or self._quiet_since_ts is None or self._last_eval_ts is None:
            return False
        return (self._last_eval_ts - self._quiet_since_ts) >= self.config.baseline_quiet_s

    def reset(self) -> None:
        self._occupied = False
        self._last_above_exit_ts = None
        self._quiet_since_ts = None
        self._last_eval_ts = None

    def evaluate(self, features: list[RayFeatures], now: float) -> PresenceState:
        cfg = self.config
        self._last_eval_ts = now

        bulb_scores: dict[str, float] = {}
        active_bulbs: list[str] = []
        motion_bulbs: list[str] = []
        standing_active = False
        ceiling_active_count = 0

        stay_shadow_hits = 0
        stay_micro_motion_hits = 0
        delta_sq_sum = 0.0

        for f in features:
            if f.median_rssi_1s is None:
                bulb_scores[f.bulb_name] = 0.0
                continue

            # Adapt per-ray threshold to its learned calm noise floor so a weaker -84 dBm
            # ceiling ray never causes spurious triggers while strong rays stay sensitive.
            is_reliable_ray = (
                f.baseline_ema is not None and f.baseline_ema >= cfg.reliable_rssi_floor_dbm
            )
            ray_motion_thresh = max(cfg.motion_std_threshold_db, f.baseline_std_ema * 2.4)
            ray_shadow_thresh = max(cfg.shadow_delta_threshold_db, f.baseline_std_ema * 2.8)
            if not is_reliable_ray:
                # Weak rays (< -78.5 dBm) suffer higher ambient fading: require larger shifts
                ray_motion_thresh = max(ray_motion_thresh, 2.5)
                ray_shadow_thresh = max(ray_shadow_thresh, 3.8)

            motion_ratio = f.std_rssi_3s / ray_motion_thresh if ray_motion_thresh > 0 else 0.0
            abs_delta = abs(f.baseline_delta) if f.baseline_delta is not None else 0.0
            shadow_ratio = abs_delta / ray_shadow_thresh if ray_shadow_thresh > 0 else 0.0

            # Track static-sitting evidence for STAY mode ONLY on reliable rays (>= -78.5 dBm)
            # so a noisy -84 dBm ray can never hold OCCUPIED indefinitely after exit.
            if is_reliable_ray:
                delta_sq_sum += abs_delta * abs_delta
                stay_shadow_thresh = max(
                    cfg.stay_shadow_delta_threshold_db,
                    f.baseline_std_ema * 2.2,
                )
                stay_motion_thresh = max(
                    cfg.stay_motion_std_threshold_db,
                    f.baseline_std_ema * 1.9,
                )
                if f.role == "standing" and f.baseline_std_ema <= 0.55:
                    stay_shadow_thresh = min(stay_shadow_thresh, 1.15)

                if abs_delta >= stay_shadow_thresh:
                    stay_shadow_hits += 1
                if f.std_rssi_3s >= stay_motion_thresh:
                    stay_micro_motion_hits += 1
            elif f.std_rssi_3s >= 2.6:
                # Weak ray can still contribute to STAY only on unmistakable motion spikes
                stay_micro_motion_hits += 1

            weight = cfg.standing_weight if f.role == "standing" else cfg.ceiling_weight
            ray_triggered = motion_ratio >= 1.0 or shadow_ratio >= 1.0

            if ray_triggered:
                active_bulbs.append(f.bulb_name)
                if motion_ratio >= 1.0:
                    motion_bulbs.append(f.bulb_name)
                if f.role == "standing":
                    standing_active = True
                else:
                    ceiling_active_count += 1
                contrib = weight * max(motion_ratio, shadow_ratio)
            elif max(motion_ratio, shadow_ratio) >= 0.65:
                contrib = 0.3 * weight * max(motion_ratio, shadow_ratio)
            else:
                contrib = 0.0

            bulb_scores[f.bulb_name] = round(contrib, 3)

        l2_delta = math.sqrt(delta_sq_sum)
        raw_score = sum(bulb_scores.values())
        score = min(10.0, round(raw_score, 3))

        # Strict multi-ray correlation gate to ENTER occupied (rejects single-ray bunny blips)
        multi_bulb_corroborated = len(active_bulbs) >= cfg.min_active_bulbs or (
            standing_active and ceiling_active_count >= 1
        )

        # Asymmetric STAY evidence once a human has already walked into the room:
        # single shadowed ray, multi-ray L2 displacement, or subtle seated micro-motion
        stay_supported = (
            score >= cfg.exit_score_threshold
            or stay_shadow_hits >= 1
            or stay_micro_motion_hits >= 1
            or l2_delta >= cfg.stay_l2_delta_threshold_db
        )

        if not self._occupied:
            if multi_bulb_corroborated and score >= cfg.enter_score_threshold:
                self._occupied = True
                self._last_above_exit_ts = now
        else:
            if stay_supported:
                self._last_above_exit_ts = now
            elif (
                self._last_above_exit_ts is None
                or (now - self._last_above_exit_ts) >= cfg.occupied_hold_s
            ):
                self._occupied = False
                self._last_above_exit_ts = None

        # Quiet timer for adaptive baseline freeze logic:
        # Only reset when occupied or an active ray fires (do NOT let sub-threshold noise
        # on one weaker -83 dBm ray starve baseline adaptation across the room).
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
