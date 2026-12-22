from queue import Queue
from types import SimpleNamespace
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from serve.server import StrataEngine, helper_gpus
from serve.telemetry import _Amd


class RadeonMonitor(unittest.TestCase):
    def test_prefill_mode_is_out_of_band(self):
        proc = SimpleNamespace(stdout=["PREFILL_MODE dual_cached 57898 3091 2048\n",
                                       "PREFILL_MODE broken x 3 4\n", "PP 60989 60989 1000 3091\n"])
        engine = SimpleNamespace(proc=proc, lines=Queue(), slot_q=[], slot_busy=[])
        StrataEngine._pump(engine)
        self.assertEqual(engine.prefill_mode, dict(reason="dual_cached", start=57898, rows=3091, minimum=2048))
        self.assertEqual(engine.lines.get_nowait(), proc.stdout[-1])
        self.assertIsNone(engine.lines.get_nowait())

    def test_split_prompt_and_next_request(self):
        snapshots = []

        def frames():
            yield "PREFILL_MODE begin 0 0 8192 13755\n"
            yield "PREFILL_MODE dual_fresh 0 7000 8192 13755\n"
            snapshots.append(engine.prefill_mode)
            yield "PREFILL_MODE dual_carry 7000 6750 8192 13755\n"
            yield "PREFILL_MODE windows 13750 4 8192 13755\n"
            snapshots.append(engine.prefill_mode)
            yield "PREFILL_MODE begin 13905 0 8192 6250\n"
            yield "PREFILL_MODE below_threshold 13905 6246 8192 6250\n"
            snapshots.append(engine.prefill_mode)
            yield "PREFILL_MODE reuse 20154 0 8192 1\n"

        proc = SimpleNamespace(stdout=frames())
        engine = SimpleNamespace(proc=proc, lines=Queue(), slot_q=[], slot_busy=[])
        StrataEngine._pump(engine)
        first, full, followup = snapshots
        self.assertEqual(len(first["segments"]), 1)
        self.assertEqual(full["total"], 13755)
        self.assertEqual(full["dual_rows"], 13750)
        self.assertEqual(full["rows"], 7000)
        self.assertEqual([x["reason"] for x in full["segments"]], ["dual_fresh", "dual_carry", "windows"])
        self.assertEqual(followup["dual_rows"], 0)
        self.assertEqual(followup["reason"], "below_threshold")
        self.assertEqual(followup["segment_count"], 1)
        self.assertEqual(engine.prefill_mode["segments"], [])
        self.assertIsNone(engine.lines.get_nowait())

    def test_replica_mapping(self):
        env = {"HIP_VISIBLE_DEVICES": "3,2", "STRATA_PROMPT_REPLICA": "24"}
        self.assertEqual(helper_gpus({"backend": "hip"}, env), [(2, "prompt replica")])
        del env["STRATA_PROMPT_REPLICA"]
        self.assertEqual(helper_gpus({"backend": "hip"}, env), [])

    def test_labels_and_missing_sensors(self):
        with tempfile.TemporaryDirectory() as dev, patch("serve.telemetry.amd_device_dir", return_value=dev):
            hw = Path(dev, "hwmon/hwmon1")
            hw.mkdir(parents=True)
            for key, value in {"temp3_label": "junction", "temp3_input": "95500", "temp2_label": "mem",
                               "temp2_input": "80000", "fan1_input": "0"}.items():
                (hw / key).write_text(value)
            card = _Amd(0)
            r = card.read()
            self.assertEqual((r["hotspot"], r["mem_temp"], r["fan_rpm"]), (95.5, 80, 0))
            (hw / "temp3_input").unlink()
            self.assertIsNone(card.read()["hotspot"])
