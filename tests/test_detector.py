"""Unit tests for streaming telemetry anomaly detection engine."""

import unittest

from src.cli import format_report, run_simulation
from src.detector import (
    AlertState,
    DetectorConfig,
    EwmaSmoother,
    MadWindow,
    StreamDetector,
    StreamRegistry,
    WelfordStats,
)


class TestWelfordAndSmoothers(unittest.TestCase):
    def test_welford_numerical_stability_large_offset(self) -> None:
        stats = WelfordStats()
        offset = 1_000_000_000.0
        samples = [offset + 1.0, offset + 2.0, offset + 3.0, offset + 4.0, offset + 5.0]
        for s in samples:
            stats.update(s)

        self.assertEqual(stats.count, 5)
        self.assertAlmostEqual(stats.mean, offset + 3.0, places=6)
        self.assertAlmostEqual(stats.variance, 2.5, places=6)
        self.assertAlmostEqual(stats.population_variance, 2.0, places=6)
        self.assertAlmostEqual(stats.std, 2.5 ** 0.5, places=6)
        self.assertEqual(stats.min_val, offset + 1.0)
        self.assertEqual(stats.max_val, offset + 5.0)

    def test_non_finite_values_rejected(self) -> None:
        stats = WelfordStats()
        with self.assertRaises(ValueError):
            stats.update(float("nan"))
        with self.assertRaises(ValueError):
            stats.update(float("inf"))

        det = StreamDetector("sensor-a")
        with self.assertRaises(ValueError):
            det.ingest(float("-inf"))

    def test_ewma_smoother_and_mad_window_zero_mad_fallback(self) -> None:
        ewma = EwmaSmoother(alpha=0.5)
        self.assertAlmostEqual(ewma.update(10.0), 10.0)
        self.assertAlmostEqual(ewma.update(20.0), 15.0)
        self.assertAlmostEqual(ewma.update(20.0), 17.5)

        mad = MadWindow(window_size=5)
        for _ in range(5):
            mad.update(100.0)
        self.assertEqual(mad.modified_z(100.0), 0.0)
        self.assertGreater(abs(mad.modified_z(105.0, fallback_std=0.5)), 5.0)
        self.assertEqual(mad.modified_z(120.0, fallback_std=0.0), 10.0)


class TestDetectorStateMachine(unittest.TestCase):
    def setUp(self) -> None:
        self.config = DetectorConfig(
            warmup_samples=10,
            ewma_alpha=0.3,
            mad_window=16,
            warn_z=2.5,
            critical_z=4.0,
            recovery_z=1.5,
            warn_consecutive=2,
            critical_consecutive=3,
            cooldown_samples=3,
        )

    def _seed_baseline(self, det: StreamDetector, count: int = 12) -> None:
        pattern = [50.0, 50.4, 49.6, 50.2, 49.8, 50.1, 49.9, 50.3, 49.7, 50.0]
        for i in range(count):
            det.ingest(pattern[i % len(pattern)], timestamp=float(i + 1))

    def test_single_spike_suppressed_by_hysteresis_antiflap(self) -> None:
        det = StreamDetector("pump-psi", self.config)
        self._seed_baseline(det, 12)
        self.assertEqual(det.state, AlertState.NORMAL)

        # Single extreme glitch should not trigger WARN (warn_consecutive=2).
        spike_event = det.ingest(75.0, timestamp=13.0)
        self.assertEqual(spike_event.state, AlertState.NORMAL)
        self.assertFalse(spike_event.transitioned)
        self.assertEqual(spike_event.reason, "breach_pending")

        # Immediate return to baseline resets breach streak cleanly.
        normal_event = det.ingest(50.1, timestamp=14.0)
        self.assertEqual(normal_event.state, AlertState.NORMAL)
        self.assertEqual(normal_event.reason, "steady_normal")

    def test_sustained_drift_escalation_deadband_and_cooldown_recovery(self) -> None:
        det = StreamDetector("motor-temp", self.config)
        self._seed_baseline(det, 12)

        # Two consecutive warn-level breaches -> NORMAL -> WARN
        ev1 = det.ingest(51.2, timestamp=13.0)
        self.assertEqual(ev1.state, AlertState.NORMAL)
        ev2 = det.ingest(51.3, timestamp=14.0)
        self.assertEqual(ev2.state, AlertState.WARN)
        self.assertTrue(ev2.transitioned)

        # Hysteresis deadband sample [recovery_z, warn_z): stays WARN, does not recover.
        # Baseline std is ~0.25, mean ~50.0, so 50.5 gives z ~ 2.0 (between 1.5 and 2.5).
        deadband_ev = det.ingest(50.5, timestamp=15.0)
        self.assertEqual(deadband_ev.state, AlertState.WARN)
        self.assertEqual(deadband_ev.reason, "hysteresis_deadband")

        # Three consecutive critical breaches -> WARN -> CRITICAL
        c1 = det.ingest(55.0, timestamp=16.0)
        c2 = det.ingest(56.0, timestamp=17.0)
        c3 = det.ingest(57.0, timestamp=18.0)
        self.assertEqual(c1.state, AlertState.WARN)
        self.assertEqual(c2.state, AlertState.WARN)
        self.assertEqual(c3.state, AlertState.CRITICAL)
        self.assertTrue(c3.transitioned)

        # Sustained anomaly stays CRITICAL (baseline frozen during alert)
        c4 = det.ingest(57.2, timestamp=19.0)
        self.assertEqual(c4.state, AlertState.CRITICAL)

        # Cooldown recovery: 3 consecutive normal samples -> CRITICAL -> WARN
        r1 = det.ingest(50.0, timestamp=20.0)
        r2 = det.ingest(50.1, timestamp=21.0)
        r3 = det.ingest(50.0, timestamp=22.0)
        self.assertEqual(r1.state, AlertState.CRITICAL)
        self.assertEqual(r2.state, AlertState.CRITICAL)
        self.assertEqual(r3.state, AlertState.WARN)
        self.assertEqual(r3.reason, "cooldown_to_warn")

        # 3 more consecutive normal samples -> WARN -> NORMAL
        det.ingest(50.0, timestamp=23.0)
        det.ingest(49.9, timestamp=24.0)
        r6 = det.ingest(50.0, timestamp=25.0)
        self.assertEqual(r6.state, AlertState.NORMAL)
        self.assertEqual(r6.reason, "recovered_to_normal")


class TestMultiStreamRegistryAndCli(unittest.TestCase):
    def test_multi_stream_isolation_and_reset(self) -> None:
        cfg = DetectorConfig(warmup_samples=5, warn_consecutive=2, critical_consecutive=2, cooldown_samples=2)
        registry = StreamRegistry(default_config=cfg)

        for i in range(8):
            registry.ingest("stream-alpha", 10.0 + (0.1 if i % 2 == 0 else -0.1), timestamp=float(i))
            registry.ingest("stream-beta", 100.0 + (0.2 if i % 2 == 0 else -0.2), timestamp=float(i))

        # Spike stream-alpha only
        registry.ingest("stream-alpha", 25.0, timestamp=9.0)
        ev_alpha = registry.ingest("stream-alpha", 26.0, timestamp=10.0)
        ev_beta = registry.ingest("stream-beta", 100.1, timestamp=10.0)

        self.assertEqual(ev_alpha.state, AlertState.CRITICAL)
        self.assertEqual(ev_beta.state, AlertState.NORMAL)
        self.assertEqual(registry.get_state("stream-alpha"), AlertState.CRITICAL)
        self.assertEqual(registry.get_state("stream-beta"), AlertState.NORMAL)

        registry.reset("stream-alpha")
        self.assertEqual(registry.get_state("stream-alpha"), AlertState.NORMAL)

    def test_cli_simulation_deterministic(self) -> None:
        result = run_simulation(seed=42)
        summary = result["summary"]
        self.assertEqual(summary["edge-gateway-cpu"]["state"], "NORMAL")
        self.assertGreaterEqual(summary["edge-gateway-cpu"]["transitions"], 4)
        self.assertEqual(summary["turbine-01-temp"]["state"], "CRITICAL")
        self.assertEqual(summary["battery-pack-mv"]["state"], "NORMAL")
        self.assertEqual(summary["battery-pack-mv"]["transitions"], 0)

        report = format_report(result)
        self.assertIn("edge-gateway-cpu", report)
        self.assertIn("Alert Transition Timeline:", report)


if __name__ == "__main__":
    unittest.main()
