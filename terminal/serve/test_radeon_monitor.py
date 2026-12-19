import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from serve.server import helper_gpus
from serve.telemetry import _Amd


class RadeonMonitor(unittest.TestCase):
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
