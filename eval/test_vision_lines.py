"""Checks for the socket reader without a model."""
import json
from pathlib import Path
import tempfile
import unittest

import vision_lines as v


class Reader(unittest.TestCase):
    def test_request_is_greedy_and_holds_the_image_and_prompt(self):
        body = v.request(b"png", "read")
        parts = body["messages"][0]["content"]
        self.assertEqual((body["temperature"], body["max_tokens"]), (0, 1024))
        self.assertEqual((body["seed"], body["chat_template_kwargs"]), (42, dict(reasoning_effort="low")))
        self.assertEqual(parts[0]["image_url"]["url"], "data:image/png;base64,cG5n")
        self.assertEqual(parts[1]["text"], "read")

    def test_parse_marks_a_cut_answer_and_keeps_the_raw_text(self):
        reply = dict(choices=[dict(message=dict(content=" ১২ \n"), finish_reason="length")],
                     usage=dict(completion_tokens=256))
        self.assertEqual(v.parse(reply), dict(raw_hyp=" ১২ \n", hyp="১২", tokens=256, truncated=True,
                                              reasoning=False))

    def test_resume_accepts_only_a_prefix_of_the_manifest(self):
        rows = [dict(id="a"), dict(id="b")]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "out"
            self.assertEqual(v.finished(path, rows), 0)
            path.write_text(json.dumps(dict(id="a")) + "\n")
            self.assertEqual(v.finished(path, rows), 1)
            path.write_text(json.dumps(dict(id="b")) + "\n")
            with self.assertRaises(SystemExit):
                v.finished(path, rows)


if __name__ == "__main__":
    unittest.main()
