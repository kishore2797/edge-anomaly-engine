"""Online O(1)-memory Welford, EWMA, MAD burst, and hysteresis anomaly detector."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import math
from statistics import median
from typing import Dict, List, Optional


MAD_CONSISTENCY_CONSTANT = 0.6744897501960817


class AlertState(str, Enum):
    """Telemetry alert state machine states."""

    NORMAL = "NORMAL"
    WARN = "WARN"
    CRITICAL = "CRITICAL"


@dataclass(frozen=True)
class DetectorConfig:
    """Configuration for a streaming telemetry anomaly detector."""

    warmup_samples: int = 10
    ewma_alpha: float = 0.25
    mad_window: int = 32
    warn_z: float = 2.5
    critical_z: float = 4.0
    recovery_z: float = 1.5
    warn_consecutive: int = 2
    critical_consecutive: int = 3
    cooldown_samples: int = 4
    zero_mad_epsilon: float = 1e-9
    freeze_baseline_on_alert: bool = True

    def __post_init__(self) -> None:
        if self.warmup_samples < 2:
            raise ValueError("warmup_samples must be >= 2")
        if not (0.0 < self.ewma_alpha <= 1.0):
            raise ValueError("ewma_alpha must be in (0, 1]")
        if self.mad_window < 3:
            raise ValueError("mad_window must be >= 3")
        if not (0.0 <= self.recovery_z < self.warn_z < self.critical_z):
            raise ValueError("Thresholds must satisfy 0 <= recovery_z < warn_z < critical_z")
        if self.warn_consecutive < 1 or self.critical_consecutive < 1 or self.cooldown_samples < 1:
            raise ValueError("Consecutive and cooldown counts must be >= 1")


def _validate_sample(value: float) -> float:
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"Telemetry value must be finite, got {value!r}")
    return x


class WelfordStats:
    """O(1)-memory numerically stable online mean, variance, and std."""

    def __init__(self) -> None:
        self.count: int = 0
        self.mean: float = 0.0
        self._m2: float = 0.0
        self.min_val: Optional[float] = None
        self.max_val: Optional[float] = None

    def update(self, value: float) -> None:
        x = _validate_sample(value)
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self._m2 += delta * delta2

        if self.min_val is None or x < self.min_val:
            self.min_val = x
        if self.max_val is None or x > self.max_val:
            self.max_val = x

    @property
    def variance(self) -> float:
        if self.count < 2:
            return 0.0
        return max(0.0, self._m2 / (self.count - 1))

    @property
    def population_variance(self) -> float:
        if self.count == 0:
            return 0.0
        return max(0.0, self._m2 / self.count)

    @property
    def std(self) -> float:
        return math.sqrt(self.variance)

    def z_score(self, value: float, floor_std: float = 1e-9) -> float:
        x = _validate_sample(value)
        if self.count < 2:
            return 0.0
        denom = max(self.std, floor_std)
        if denom == floor_std and abs(x - self.mean) <= floor_std:
            return 0.0
        return (x - self.mean) / denom


class EwmaSmoother:
    """Exponentially weighted moving average smoother (O(1) memory)."""

    def __init__(self, alpha: float = 0.25) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.value: Optional[float] = None
        self.count: int = 0

    def update(self, sample: float) -> float:
        x = _validate_sample(sample)
        self.count += 1
        if self.value is None:
            self.value = x
        else:
            self.value = self.alpha * x + (1.0 - self.alpha) * self.value
        return self.value


class MadWindow:
    """Bounded sliding-window modified Z-score burst detector using Median & MAD."""

    def __init__(self, window_size: int = 32, zero_mad_epsilon: float = 1e-9) -> None:
        if window_size < 3:
            raise ValueError("window_size must be >= 3")
        self.window_size = window_size
        self.zero_mad_epsilon = zero_mad_epsilon
        self._buffer: deque[float] = deque(maxlen=window_size)

    def __len__(self) -> int:
        return len(self._buffer)

    def modified_z(self, sample: float, fallback_std: float = 0.0) -> float:
        """Score sample against the current window prior to inserting it."""
        x = _validate_sample(sample)
        if len(self._buffer) < 3:
            return 0.0

        med = median(self._buffer)
        abs_devs = [abs(v - med) for v in self._buffer]
        mad = median(abs_devs)
        diff = x - med

        if mad > self.zero_mad_epsilon:
            return MAD_CONSISTENCY_CONSTANT * diff / mad
        if abs(diff) <= self.zero_mad_epsilon:
            return 0.0
        if fallback_std > self.zero_mad_epsilon:
            return diff / fallback_std
        return math.copysign(10.0, diff)

    def update(self, sample: float) -> None:
        self._buffer.append(_validate_sample(sample))


@dataclass(frozen=True)
class TelemetryEvent:
    """Result emitted for each ingested telemetry sample."""

    stream_id: str
    sample_index: int
    timestamp: float
    value: float
    state: AlertState
    previous_state: AlertState
    transitioned: bool
    score: float
    welford_z: float
    mad_z: float
    ewma: float
    mean: float
    std: float
    is_warmup: bool
    reason: str


class StreamDetector:
    """Per-stream telemetry anomaly detector with hysteresis and cooldown recovery."""

    def __init__(self, stream_id: str, config: Optional[DetectorConfig] = None) -> None:
        if not stream_id or not isinstance(stream_id, str):
            raise ValueError("stream_id must be a non-empty string")
        self.stream_id = stream_id
        self.config = config or DetectorConfig()

        self.welford = WelfordStats()
        self.ewma = EwmaSmoother(alpha=self.config.ewma_alpha)
        self.mad = MadWindow(
            window_size=self.config.mad_window,
            zero_mad_epsilon=self.config.zero_mad_epsilon,
        )

        self.state: AlertState = AlertState.NORMAL
        self.sample_count: int = 0
        self.transition_count: int = 0
        self._warn_streak: int = 0
        self._critical_streak: int = 0
        self._recovery_streak: int = 0

    def ingest(self, value: float, timestamp: Optional[float] = None) -> TelemetryEvent:
        x = _validate_sample(value)
        self.sample_count += 1
        ts = float(self.sample_count if timestamp is None else timestamp)
        prev_state = self.state
        ewma_val = self.ewma.update(x)

        if self.sample_count <= self.config.warmup_samples:
            self.welford.update(x)
            self.mad.update(x)
            return TelemetryEvent(
                stream_id=self.stream_id,
                sample_index=self.sample_count,
                timestamp=ts,
                value=x,
                state=self.state,
                previous_state=prev_state,
                transitioned=False,
                score=0.0,
                welford_z=0.0,
                mad_z=0.0,
                ewma=ewma_val,
                mean=self.welford.mean,
                std=self.welford.std,
                is_warmup=True,
                reason="warmup",
            )

        welford_z = self.welford.z_score(x, floor_std=self.config.zero_mad_epsilon)
        mad_z = self.mad.modified_z(x, fallback_std=self.welford.std)
        ewma_z = self.welford.z_score(ewma_val, floor_std=self.config.zero_mad_epsilon)
        point_score = max(abs(welford_z), abs(mad_z))
        # Incorporate EWMA trend score only when the current raw sample has not
        # returned within the recovery band, preventing single-spike hangover.
        if abs(welford_z) >= self.config.recovery_z:
            score = max(point_score, abs(ewma_z))
        else:
            score = point_score

        reason = self._advance_state_machine(score)

        # Freeze statistical baseline while alerting or during an active breach so
        # sustained step-shifts/drifts do not silently normalize themselves.
        should_update_baseline = (
            not self.config.freeze_baseline_on_alert
            or (self.state == AlertState.NORMAL and score < self.config.warn_z)
        )
        if should_update_baseline:
            self.welford.update(x)
            self.mad.update(x)

        transitioned = self.state != prev_state
        if transitioned:
            self.transition_count += 1

        return TelemetryEvent(
            stream_id=self.stream_id,
            sample_index=self.sample_count,
            timestamp=ts,
            value=x,
            state=self.state,
            previous_state=prev_state,
            transitioned=transitioned,
            score=score,
            welford_z=welford_z,
            mad_z=mad_z,
            ewma=ewma_val,
            mean=self.welford.mean,
            std=self.welford.std,
            is_warmup=False,
            reason=reason,
        )

    def _advance_state_machine(self, score: float) -> str:
        cfg = self.config
        is_critical = score >= cfg.critical_z
        is_warn = score >= cfg.warn_z
        is_recovery = score < cfg.recovery_z

        if self.state == AlertState.NORMAL:
            if is_critical:
                self._critical_streak += 1
                self._warn_streak += 1
                self._recovery_streak = 0
                if self._critical_streak >= cfg.critical_consecutive:
                    self.state = AlertState.CRITICAL
                    return "escalated_to_critical"
                if self._warn_streak >= cfg.warn_consecutive:
                    self.state = AlertState.WARN
                    return "escalated_to_warn"
                return "breach_pending"
            if is_warn:
                self._warn_streak += 1
                self._critical_streak = 0
                self._recovery_streak = 0
                if self._warn_streak >= cfg.warn_consecutive:
                    self.state = AlertState.WARN
                    return "escalated_to_warn"
                return "breach_pending"

            self._warn_streak = 0
            self._critical_streak = 0
            return "steady_normal"

        if self.state == AlertState.WARN:
            if is_critical:
                self._critical_streak += 1
                self._warn_streak += 1
                self._recovery_streak = 0
                if self._critical_streak >= cfg.critical_consecutive:
                    self.state = AlertState.CRITICAL
                    return "escalated_to_critical"
                return "warn_held"
            if is_warn:
                self._warn_streak += 1
                self._critical_streak = 0
                self._recovery_streak = 0
                return "warn_held"
            if is_recovery:
                self._recovery_streak += 1
                self._warn_streak = 0
                self._critical_streak = 0
                if self._recovery_streak >= cfg.cooldown_samples:
                    self.state = AlertState.NORMAL
                    self._recovery_streak = 0
                    return "recovered_to_normal"
                return "cooldown_pending"

            # Hysteresis deadband [recovery_z, warn_z): pause recovery without flapping.
            self._critical_streak = 0
            return "hysteresis_deadband"

        # AlertState.CRITICAL
        if is_critical:
            self._critical_streak += 1
            self._recovery_streak = 0
            return "critical_held"
        if is_recovery:
            self._recovery_streak += 1
            self._critical_streak = 0
            self._warn_streak = 0
            if self._recovery_streak >= cfg.cooldown_samples:
                self.state = AlertState.WARN
                self._recovery_streak = 0
                return "cooldown_to_warn"
            return "cooldown_pending"

        # Between recovery_z and critical_z: hold CRITICAL state cleanly.
        self._critical_streak = 0
        return "critical_held"


class StreamRegistry:
    """Multi-stream registry managing isolated StreamDetector instances."""

    def __init__(self, default_config: Optional[DetectorConfig] = None) -> None:
        self.default_config = default_config or DetectorConfig()
        self._detectors: Dict[str, StreamDetector] = {}

    def register(self, stream_id: str, config: Optional[DetectorConfig] = None) -> StreamDetector:
        if stream_id in self._detectors:
            raise ValueError(f"Stream '{stream_id}' is already registered")
        detector = StreamDetector(stream_id, config or self.default_config)
        self._detectors[stream_id] = detector
        return detector

    def get(self, stream_id: str) -> Optional[StreamDetector]:
        return self._detectors.get(stream_id)

    def ingest(
        self,
        stream_id: str,
        value: float,
        timestamp: Optional[float] = None,
        config: Optional[DetectorConfig] = None,
    ) -> TelemetryEvent:
        detector = self._detectors.get(stream_id)
        if detector is None:
            detector = StreamDetector(stream_id, config or self.default_config)
            self._detectors[stream_id] = detector
        return detector.ingest(value, timestamp=timestamp)

    def get_state(self, stream_id: str) -> AlertState:
        detector = self._detectors.get(stream_id)
        if detector is None:
            raise KeyError(f"Unknown stream '{stream_id}'")
        return detector.state

    def reset(self, stream_id: str) -> None:
        detector = self._detectors.get(stream_id)
        if detector is None:
            raise KeyError(f"Unknown stream '{stream_id}'")
        self._detectors[stream_id] = StreamDetector(stream_id, detector.config)

    def list_streams(self) -> List[str]:
        return sorted(self._detectors.keys())

    def summary(self) -> Dict[str, Dict[str, object]]:
        report: Dict[str, Dict[str, object]] = {}
        for stream_id in self.list_streams():
            det = self._detectors[stream_id]
            report[stream_id] = {
                "state": det.state.value,
                "samples": det.sample_count,
                "baseline_samples": det.welford.count,
                "mean": round(det.welford.mean, 4),
                "std": round(det.welford.std, 4),
                "ewma": round(det.ewma.value or 0.0, 4),
                "transitions": det.transition_count,
            }
        return report
