import io
import json
import secrets
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from wsp_cli.cli import main
from wsp_cli.package_format import build_wsp_archive


class PatchInfoTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.patch = Path(directory.name) / "local patch.wsp"

    def run_command(self, command):
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main([command, str(self.patch)]), 0)
        return output.getvalue()

    def test_info_summarizes_signed_patch_without_writing_files(self):
        archive, signed, _ = build_wsp_archive(
            manifest={
                "patch_id": "example",
                "version": "1.2.3",
                "publisher_key_id": "test-publisher",
                "supernova_creator_id": "first\nsecond",
                "compatibility": {"hf_repo_id": "org/base", "base_repo_revision": "v4"},
                "tensor_modifications": [{"tensor_name": "a"}, {"tensor_name": "b"}],
            },
            deltas_bytes=bytes(4096),
            private_seed_hex=secrets.token_hex(32),
            out_path=self.patch,
        )
        modified = self.patch.stat().st_mtime_ns
        summary = self.run_command("info")

        self.assertRegex(summary, r"Patch ID +example\n")
        self.assertRegex(summary, r"Version +1\.2\.3\n")
        self.assertRegex(summary, r"Schema +2\.1\.0\n")
        self.assertRegex(summary, r"Base repository +org/base\n")
        self.assertRegex(summary, r"Base revision +v4\n")
        self.assertIn(r"first\nsecond", summary)
        self.assertRegex(summary, r"Ed25519 key ID +test-publisher\n")
        self.assertRegex(summary, r"Delta tensors +2\n")
        self.assertRegex(summary, r"Delta bytes +4,096\n")
        self.assertRegex(summary, rf"Archive bytes +{len(archive):,}\n")
        self.assertIn("wsp verify", summary)
        self.assertNotIn(signed["signature_ed25519"], summary)
        self.assertEqual(self.patch.read_bytes(), archive)
        self.assertEqual(self.patch.stat().st_mtime_ns, modified)
        self.assertEqual(list(self.patch.parent.iterdir()), [self.patch])

    def test_config_only_patch_and_json_inspection(self):
        _, signed, _ = build_wsp_archive(
            manifest={
                "patch_id": "settings",
                "patch_tier": "P0_CONFIG",
                "publisher_key_id": "test-publisher",
                "config_modifications": [{"file": "config.json"}],
            },
            deltas_bytes=b"",
            config_blobs={"config.json": b"{}"},
            private_seed_hex=secrets.token_hex(32),
            out_path=self.patch,
        )
        summary = self.run_command("info")
        self.assertRegex(summary, r"Tier +P0_CONFIG\n")
        self.assertRegex(summary, r"Base revision +-\n")
        self.assertRegex(summary, r"Config changes +1\n")
        self.assertRegex(summary, r"Delta tensors +0\n")
        self.assertRegex(summary, r"Delta bytes +0\n")
        self.assertEqual(json.loads(self.run_command("inspect"))["manifest"], signed)
