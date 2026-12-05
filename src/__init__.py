"""Zero-dependency streaming sensor and telemetry anomaly detection engine."""

from .detector import (
    AlertState,
    DetectorConfig,
    EwmaSmoother,
    MadWindow,
    StreamDetector,
    StreamRegistry,
    TelemetryEvent,
    WelfordStats,
)

__all__ = [
    "AlertState",
    "DetectorConfig",
    "EwmaSmoother",
    "MadWindow",
    "StreamDetector",
    "StreamRegistry",
    "TelemetryEvent",
    "WelfordStats",
]
