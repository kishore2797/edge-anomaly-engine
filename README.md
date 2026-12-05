# edge-anomaly-engine

Zero-dependency Python 3 streaming sensor and telemetry anomaly detection engine featuring O(1)-memory Welford rolling statistics, EWMA smoothing, bounded MAD burst scoring, a consecutive-breach hysteresis state machine, and multi-stream isolation.

## Alert State Machine

```mermaid
stateDiagram-v2
    [*] --> NORMAL
    NORMAL --> WARN : "warn_consecutive breaches (score >= warn_z)"
    NORMAL --> CRITICAL : "critical_consecutive breaches (score >= critical_z)"
    WARN --> CRITICAL : "critical_consecutive breaches (score >= critical_z)"
    WARN --> WARN : "deadband [recovery_z, warn_z) holds state"
    WARN --> NORMAL : "cooldown_samples below recovery_z"
    CRITICAL --> WARN : "cooldown_samples below recovery_z"
```

## Components

- **`src/detector.py`**:
  - `WelfordStats`: Numerically stable O(1)-memory online mean, sample/population variance, standard deviation, and Z-score.
  - `EwmaSmoother`: Exponentially weighted moving average trend tracker (`ewma_alpha`).
  - `MadWindow`: Bounded ring-buffer (`collections.deque(maxlen=mad_window)`) modified Z-score detector using Median & MAD (`0.67449 * (x - median) / MAD`) with zero-MAD fallback.
  - `StreamDetector`: Combines Welford, MAD, and EWMA scoring with `NORMAL -> WARN -> CRITICAL` hysteresis, anti-flap consecutive breach thresholds, baseline freezing during active anomalies, and step-down cooldown recovery.
  - `StreamRegistry`: Isolated per-stream detector management (`register`, `ingest`, `get_state`, `reset`, `summary`).
- **`src/cli.py`**: Deterministic synthetic multi-stream telemetry replay (`python3 -m src.cli`, supports `--seed` and `--json`).
- **`tests/test_detector.py`**: `unittest` suite covering Welford numerical stability on large offsets, non-finite input validation, zero-MAD fallback, single-spike anti-flap suppression, sustained drift & deadband hysteresis, cooldown recovery, and multi-stream isolation.

## Quick Start & Sample CLI Output

```bash
python3 -m src.cli
```

```text
Edge Anomaly Engine Replay (seed=42)

Stream Summary:
Stream ID            State      Samples       Mean      Std       EWMA Transitions
----------------------------------------------------------------------------------
battery-pack-mv      NORMAL          40   3800.162    1.815   3800.865           0
edge-gateway-cpu     NORMAL          40     34.835    0.404     35.621           4
turbine-01-temp      CRITICAL        40     71.984    0.229     84.286           2

Alert Transition Timeline:
  t=20 | turbine-01-temp    | NORMAL   -> WARN     | val=  73.248 | z=  5.52 | escalated_to_warn
  t=21 | edge-gateway-cpu   | NORMAL   -> WARN     | val=  42.500 | z= 17.46 | escalated_to_warn
  t=22 | turbine-01-temp    | WARN     -> CRITICAL | val=  74.507 | z= 11.03 | escalated_to_critical
  t=23 | edge-gateway-cpu   | WARN     -> CRITICAL | val=  52.000 | z= 39.06 | escalated_to_critical
  t=32 | edge-gateway-cpu   | CRITICAL -> WARN     | val=  34.788 | z=  0.07 | cooldown_to_warn
  t=36 | edge-gateway-cpu   | WARN     -> NORMAL   | val=  34.615 | z=  0.46 | recovered_to_normal
```

## Testing

```bash
python3 -m unittest discover -s tests -v
```
