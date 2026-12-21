"""Deployment safety tests with a simulated Hippius CLI and disposable keys."""
import hashlib
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import Mock, patch

DEPLOY = runpy.run_path(str(Path(__file__).with_name("hippius-deploy.py")))
TEMPLATE = DEPLOY["TEMPLATE"]


class DeployTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name) / "app"
        with patch("builtins.print"):
            DEPLOY["init"](self.directory)
        self.public = self.directory / "public.json"
        self.config = json.loads(self.public.read_text())
        self.hip = Mock(side_effect=self.reply)
        context = patch.dict(DEPLOY["prepare"].__globals__, hip=self.hip)
        context.start()
        self.addCleanup(context.stop)

    def reply(self, command, *args, stdin=None):
        path = self.directory / "worker.yaml"
        digest = hashlib.sha256(stdin if stdin else path.read_bytes()).hexdigest()
        if command == "validate":
            return {"compose_sha256": digest, "issues": [], "secrets_source": "owner",
                    "secrets_persistence": "sealed",
                    "services": [{"name": "worker", "image": TEMPLATE["image"]}]}
        if args[0] == "create":
            return {"vm_id": "vm-test", "compose_sha256": digest}
        if args[0] == "push-secrets":
            return {}
        self.fail("unexpected CLI command")

    def test_reject_example_and_unreviewed_settings(self):
        for changes in [{}, {"image": "example.org/m@sha256:" + "a" * 64},
                        {"coordinator": "https://example.org"}, {"ownerPublicKey": TEMPLATE["ownerPublicKey"]}]:
            config = dict(self.config)
            if changes:
                config.update(minerId="test", workerId="22222222-2222-4222-8222-222222222222")
            self.public.write_text(json.dumps({**config, **changes}))
            with self.assertRaises(ValueError):
                DEPLOY["prepare"](self.directory)
        self.hip.assert_not_called()

    @patch("builtins.print")
    def test_no_spend_until_values_complete_and_no_double_launch(self, _):
        self.config.update(minerId="test", workerId="22222222-2222-4222-8222-222222222222")
        self.public.write_text(json.dumps(self.config))
        with self.assertRaises(ValueError):
            DEPLOY["launch"](self.directory, "test", "FR")
        self.assertEqual(self.hip.call_count, 1)
        path = self.directory / "values.json"
        values = json.loads(path.read_text())
        values.update(ATLASCLOUD_API_KEY="fixture-value")
        path.write_text(json.dumps(values))
        DEPLOY["launch"](self.directory, "test", "FR")
        with self.assertRaises(FileExistsError):
            DEPLOY["launch"](self.directory, "test", "FR")
        self.assertEqual(sum(call.args[:2] == ("apps", "create") for call in self.hip.call_args_list), 1)
        for value in values.values():
            self.assertNotIn(value, str(self.hip.call_args_list))
            self.assertNotIn(value, (self.directory / "worker.yaml").read_text())

    def test_reject_changed_workload_or_unbound_attestation(self):
        worker = {"name": "worker", "status": "running", "image_digest": TEMPLATE["image"].split("@")[1]}
        obs = {"state": "running", "services": [worker], "foreign": 0}
        facts = {"channel_bound": True, "vm_id": "vm-test", "compose_sha256": "abc", "observation": obs,
                 "manifest_trust": "index"}
        verdict = {"format": "hippius.app-verdict.v1", "level": "running", "facts": facts}
        DEPLOY["check_verdict"](verdict, "vm-test", "abc")
        for obj, change in [(facts, {"manifest_trust": "unknown"}), (facts, {"channel_bound": False}), (facts, {"vm_id": "vm-other"}),
                            (facts, {"compose_sha256": "abc2"}), (obs, {"foreign": 1}),
                            (worker, {"image_digest": "sha256:" + "a" * 64})]:
            with patch.dict(obj, change), self.assertRaises(ValueError):
                DEPLOY["check_verdict"](verdict, "vm-test", "abc")


if __name__ == "__main__":
    unittest.main()
