"""Deterministic synthetic telemetry simulator and replay CLI."""

from __future__ import annotations

import argparse
import json
import random
from typing import Dict, List

from .detector import DetectorConfig, StreamRegistry, TelemetryEvent


def generate_synthetic_telemetry(seed: int = 42) -> Dict[str, List[float]]:
    """Generate deterministic multi-stream telemetry with spikes, drift, and recovery."""
    rng = random.Random(seed)

    # Stream 1: steady baseline (~35%), single spike glitch at t=14, then sustained
    # runaway spike/load at t=20..27 followed by recovery at t=28..39.
    cpu_stream = [35.0 + rng.uniform(-0.8, 0.8) for _ in range(14)]
    cpu_stream.append(58.0)  # single transient glitch (suppressed by warn_consecutive=2)
    cpu_stream.extend(35.0 + rng.uniform(-0.8, 0.8) for _ in range(5))
    cpu_stream.extend([42.5, 44.0, 52.0, 56.0, 59.5, 61.0, 62.0, 60.5])
    cpu_stream.extend(34.9 + rng.uniform(-0.35, 0.35) for _ in range(12))

    # Stream 2: steady baseline (~72C) followed by monotonic thermal drift.
    temp_stream = [72.0 + rng.uniform(-0.4, 0.4) for _ in range(18)]
    for step in range(1, 23):
        temp_stream.append(72.0 + step * 0.65 + rng.uniform(-0.2, 0.2))

    # Stream 3: healthy baseline (~3800mV) with zero anomalies.
    volt_stream = [3800.0 + rng.uniform(-3.0, 3.0) for _ in range(40)]

    return {
        "edge-gateway-cpu": cpu_stream,
        "turbine-01-temp": temp_stream,
        "battery-pack-mv": volt_stream,
    }


def run_simulation(seed: int = 42) -> Dict[str, object]:
    """Replay synthetic telemetry through StreamRegistry and collect alert transitions."""
    streams = generate_synthetic_telemetry(seed=seed)
    config = DetectorConfig(
        warmup_samples=12,
        ewma_alpha=0.25,
        mad_window=24,
        warn_z=2.5,
        critical_z=4.0,
        recovery_z=1.5,
        warn_consecutive=2,
        critical_consecutive=3,
        cooldown_samples=4,
    )
    registry = StreamRegistry(default_config=config)
    transitions: List[TelemetryEvent] = []

    max_len = max(len(values) for values in streams.values())
    for idx in range(max_len):
        for stream_id, values in streams.items():
            if idx < len(values):
                event = registry.ingest(stream_id, values[idx], timestamp=float(idx + 1))
                if event.transitioned:
                    transitions.append(event)

    return {
        "seed": seed,
        "summary": registry.summary(),
        "transitions": [
            {
                "t": int(ev.timestamp),
                "stream_id": ev.stream_id,
                "from": ev.previous_state.value,
                "to": ev.state.value,
                "value": round(ev.value, 3),
                "score": round(ev.score, 2),
                "reason": ev.reason,
            }
            for ev in transitions
        ],
    }


def format_report(result: Dict[str, object]) -> str:
    lines = [f"Edge Anomaly Engine Replay (seed={result['seed']})", ""]
    lines.append("Stream Summary:")
    lines.append(
        f"{'Stream ID':<20} {'State':<10} {'Samples':>7} {'Mean':>10} {'Std':>8} {'EWMA':>10} {'Transitions':>11}"
    )
    lines.append("-" * 82)
    summary = result["summary"]
    for stream_id, stats in summary.items():
        lines.append(
            f"{stream_id:<20} {stats['state']:<10} {stats['samples']:>7} "
            f"{stats['mean']:>10.3f} {stats['std']:>8.3f} {stats['ewma']:>10.3f} {stats['transitions']:>11}"
        )

    lines.append("")
    lines.append("Alert Transition Timeline:")
    transitions = result["transitions"]
    if not transitions:
        lines.append("  (none)")
    else:
        for tr in transitions:
            lines.append(
                f"  t={tr['t']:>2} | {tr['stream_id']:<18} | {tr['from']:<8} -> {tr['to']:<8} "
                f"| val={tr['value']:>8.3f} | z={tr['score']:>6.2f} | {tr['reason']}"
            )
    return "\n".join(lines)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay synthetic edge telemetry through anomaly detector.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    parser.add_argument("--json", action="store_true", help="Print JSON output instead of ASCII table")
    args = parser.parse_args(argv)

    result = run_simulation(seed=args.seed)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
