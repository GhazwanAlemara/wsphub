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
        long_stop = "x" * 4096
        stops = ["END", 'a"b', "line\nbreak", "শেষ", r"a\b", "END", long_stop]
        text = self.export(stop_sequences=stops)
        self.assertTrue(text.endswith(
            'PARAMETER stop "END"\n'
            'PARAMETER stop """a"b"""\n'
            'PARAMETER stop """line\nbreak"""\n'
            'PARAMETER stop "শেষ"\n'
            'PARAMETER stop "a\\b"\n'
            'PARAMETER stop "END"\n'
            f'PARAMETER stop "{long_stop}"\n'
        ))

    def test_stop_cannot_end_multiline_string_early(self):
        for end in ("\n", "  \r\n"):
            with self.assertRaisesRegex(ValueError, "stop_sequence"):
                self.export(stop_sequences=['end"""' + end + 'SYSTEM unintended'])

    def test_inline_quotes_are_literal(self):
        text = self.export(stop_sequences=['a"""b'])
        self.assertIn('PARAMETER stop """a"""b"""\n', text)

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
