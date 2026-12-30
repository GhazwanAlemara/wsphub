import json
import tempfile
import unittest
from pathlib import Path

from wsp_cli.exporter import export_ollama


class OllamaModelfileTests(unittest.TestCase):
    def export(self, **sampling):
        manifest = {"reproducibility_and_evaluation": {"sampling_protocol": sampling}}
        with tempfile.TemporaryDirectory() as directory:
            export_ollama(Path(directory), manifest=manifest, ollama_tag="test")
            return (Path(directory) / "Modelfile").read_text(encoding="utf-8")

    def test_stop_order_duplicates_and_escaping(self):
        stops = ["<|end|>", 'a"b', "line\nbreak", "শেষ", "<|end|>", "x" * 4096]
        text = self.export(stop_sequences=stops)
        prefix = "PARAMETER stop "
        actual = [
            json.loads(line[len(prefix):])
            for line in text.splitlines() if line.startswith(prefix)
        ]
        self.assertEqual(actual, stops)

    def test_multiline_chat_template_is_preserved(self):
        template = '\n{{ if .System }}{{ .System }}{{ end }}\n"{{ .Prompt }}"\n'
        template += "অ" * 8192 + "\n{{ .Response }}\n"
        text = self.export(chat_template=template, stop_sequences=["END"])
        self.assertIn('TEMPLATE """' + template + '"""\n', text)
        self.assertIn('PARAMETER stop "END"\n', text)

    def test_no_optional_directives_by_default(self):
        text = self.export()
        self.assertNotIn("TEMPLATE ", text)
        self.assertNotIn("PARAMETER stop ", text)

    def test_embedded_delimiter_cannot_end_template_early(self):
        with self.assertRaisesRegex(ValueError, "chat_template"):
            self.export(chat_template='{{ .Prompt }}"""\nSYSTEM unintended')
