"""Local HIP launcher. No GPU work, downloads or real config writes."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import setup
from serve import server


class HybridSetup(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.dual = root / "build-dual"
        self.hybrid = self.dual / "hybrid/long/strata"
        self.hybrid.parent.mkdir(parents=True)
        for file in [self.hybrid, self.dual / "strata"]:
            file.touch(mode=0o755)
        self.root = root / "terminal"
        self.root.mkdir()
        self.enterContext(patch.object(setup, "ROOT", self.root))
        self.cards = [dict(index=i, arch=arch, name=arch, vram_gb=gb)
                      for i, arch, gb in [(0, "gfx1100", 20), (1, "gfx1200", 16)]]
        self.a = SimpleNamespace(gpus="0,1", layer_split=None)
        self.cfg = dict(model_name="qwen4-35b-a3b-ukisai-gsq-rco-iq3_s", gpu=0,
                        backend="hip", host="0.0.0.0", port=1234, qwen4_mtp="draft",
                        args=setup.qwen4_family.gguf_engine_args("trunk", "ple", pack="pack",
                              ctx=1048576, vram_gb=20, ram_gb=92, backend="hip"),
                        env={"STRATA_SPEC_COST": "1"})

    def apply(self, cfg):
        setup.qwen4_local_split(self.a, "hip", self.cards, cfg)

    def test_roundtrip(self):
        self.cfg.update(setup.qwen4_card_keys(self.a, self.cards[0], multi=self.cards))
        p = self.root / "model.json"
        p.write_text(json.dumps({"env": {"STRATA_PROMPT_REPLICA": "24", "HIP_VISIBLE_DEVICES": "0,1",
                                          "CUSTOM": "kept"}}))
        setup.write_setup_config(p, self.cfg, after_carry=self.apply)
        c = json.loads(p.read_text())
        self.assertEqual((c["exe"], c["gpu"], c["host"], c["port"]), (str(self.hybrid), 0, "0.0.0.0", 1234))
        self.assertFalse(server.layer_split_of(c))
        env = server.child_env(c)
        self.assertEqual([env[k] for k in ("HIP_VISIBLE_DEVICES", "STRATA_PROMPT_REPLICA",
                          "STRATA_PROMPT_FULL_KV", "STRATA_SPEC_COST", "CUSTOM")], ["0,1", "24", "1", "1", "kept"])
        self.assertEqual(server.helper_gpus(c, env), [(1, "prompt replica")])

    def test_hybrid_loop_preserves_saved_effort(self):
        family = setup.qwen4_family
        loop_engine = self.dual / "hybrid/loop/strata"
        loop_engine.parent.mkdir()
        loop_engine.touch(mode=0o755)
        self.a.loop = self.a.mtp = "on"
        self.cfg.update(arch=family.ARCH, effort="low", backend="hip")
        self.cfg[family.LOOP_CONFIG_KEY] = "adapter"
        tag = self.cfg["model_name"]
        previous = self.root / f"strata-{tag}.json"
        previous.write_text(json.dumps(dict(self.cfg, effort="high")))
        with patch.object(setup, "home", return_value=self.root):
            saved = setup.write_qwen4_setup_config(self.a, tag, self.cfg, None, True, finish=self.apply)
        c = json.loads(saved.read_text())
        self.assertEqual(c["effort"], "high")
        self.assertTrue(family.radeon_loop_config(c))
        self.assertEqual(c["exe"], str(loop_engine))
        self.assertEqual(c["env"]["STRATA_PROMPT_REPLICA"], "28")
        self.assertEqual(c["env"]["STRATA_REPLICA_INDEX"], "auto")

    def test_overrides(self):
        for gpus, split, mtp in [("0,1", "30", True), ("1,0", None, True), ("0,1", None, False),
                                  (None, None, True)]:
            with self.subTest(gpus=gpus, split=split, mtp=mtp):
                self.a.gpus, self.a.layer_split = gpus, split
                c = dict(self.cfg, mtp=mtp, env={"STRATA_PROMPT_REPLICA": "24", "HIP_VISIBLE_DEVICES": "0,1",
                                               "STRATA_PROMPT_FULL_KV": "1"})
                self.apply(c)
                self.assertEqual(c["env"], {})
                if gpus:
                    self.assertEqual(c["layer_split"], split or "auto")
                    self.assertTrue(server.layer_split_of(c))
