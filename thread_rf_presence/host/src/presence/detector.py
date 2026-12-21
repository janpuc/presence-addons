"""Phase 1 rule/score-based Living Room presence detector.

Rejects single-ray floor-level bunny blips by requiring multi-bulb correlation
(2+ active bulbs or standing-lamp + ceiling agreement) before asserting occupancy,
and enforces a 60+ second confirmed-quiet gate before allowing baseline EMA updates.
"""

from __future__ import annotations

from typing import Literal

from .models import DetectorConfig, PresenceState, RayFeatures


class LivingRoomRuleDetector:
    """Multi-ray presence detector with hysteresis and quiet-time baseline gating."""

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
        max_std = 0.0

        for f in features:
            if f.median_rssi_1s is None:
                bulb_scores[f.bulb_name] = 0.0
                continue

            max_std = max(max_std, f.std_rssi_3s)
            motion_ratio = (
                f.std_rssi_3s / cfg.motion_std_threshold_db
                if cfg.motion_std_threshold_db > 0
                else 0.0
            )
            shadow_ratio = (
                abs(f.baseline_delta) / cfg.shadow_delta_threshold_db
                if (f.baseline_delta is not None and cfg.shadow_delta_threshold_db > 0)
                else 0.0
            )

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
            elif max(motion_ratio, shadow_ratio) >= 0.75:
                # Soft partial contribution only for rays noticeably elevated
                contrib = 0.25 * weight * max(motion_ratio, shadow_ratio)
            else:
                contrib = 0.0

            bulb_scores[f.bulb_name] = round(contrib, 3)

        raw_score = sum(bulb_scores.values())
        score = min(10.0, round(raw_score, 3))

        # Multi-ray correlation gate: rejects isolated single-bulb bunny blips
        multi_bulb_corroborated = len(active_bulbs) >= cfg.min_active_bulbs or (
            standing_active and ceiling_active_count >= 1
        )

        if not self._occupied:
            if multi_bulb_corroborated and score >= cfg.enter_score_threshold:
                self._occupied = True
                self._last_above_exit_ts = now
        else:
            if multi_bulb_corroborated and score >= cfg.exit_score_threshold:
                self._last_above_exit_ts = now
            elif (
                self._last_above_exit_ts is None
                or (now - self._last_above_exit_ts) >= cfg.occupied_hold_s
            ):
                self._occupied = False
                self._last_above_exit_ts = None

        # Quiet timer for adaptive baseline freeze logic:
        # Must remain completely quiet (not occupied, zero active rays, low variance)
        # for >= baseline_quiet_s (60s+) before allowing baseline EMA updates.
        is_instant_quiet = (
            not self._occupied
            and len(active_bulbs) == 0
            and max_std <= cfg.motion_std_threshold_db * 0.8
        )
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
