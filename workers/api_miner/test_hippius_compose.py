"""Public-only rendering checks. No cloud account is used."""
import hashlib
import json
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parent
render = runpy.run_path(str(ROOT / "hippius-compose.py"))["render"]


class RenderTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "hippius.example.json").read_text())

    def test_owner_secrets_and_upgrade(self):
        first = render(self.config)
        self.assertIn('secrets_source: "owner"', first)
        self.assertEqual(first.count("APP_MASTER_SEED"), 1)
        self.assertIn("derive_key: true", first)
        self.assertIn("quote: true", first)
        self.assertIn('user: "10001:10001"', first)
        self.assertIn('read_only: true', first)
        self.assertEqual(first.count("ATLASCLOUD_API_KEY"), 2)
        self.assertNotIn("upgrade_from", first)
        self.config["image"] = self.config["image"].split("@")[0] + "@sha256:" + "b" * 64
        upgrade = render(self.config, first.encode())
        self.assertIn(hashlib.sha256(first.encode()).hexdigest(), upgrade)
        self.assertIn("b" * 64, upgrade)
        self.assertIn('secrets_persistence: "sealed"', upgrade)

    def test_only_publish_valid_offers(self):
        offer = self.config["offers"][0].copy()
        del offer["quoteMicrousd"]
        render({**self.config, "offers": [{**offer, "quotesByDuration": {"10": 100}}]})
        for price in [{}, {"quoteMicrousd": True}, {"quoteMicrousd": -1},
                      {"quotesByDuration": {"31": 1}}, {"quotesByDuration": {"5": {"secret": 1}}},
                      {"quoteMicrousd": 1, "provider": "unknown"}]:
            with self.assertRaises(ValueError):
                render({**self.config, "offers": [{**offer, **price}]})
        with self.assertRaises(ValueError):
            render({**self.config, "offers": self.config["offers"] * 2})

    def test_reject_unsafe_inputs(self):
        for changes in [{"image": "example:latest"}, {"coordinator": "http://example.org"},
                        {"minerId": "a\nb"}, {"workerId": "too-short"}, {"extra": "field"}, {"ownerPublicKey": "bad"}]:
            with self.assertRaises(ValueError):
                render({**self.config, **changes})
        self.config["offers"][0]["apiKey"] = "fixture"
        with self.assertRaises(ValueError):
            render(self.config)


if __name__ == "__main__":
    unittest.main()
