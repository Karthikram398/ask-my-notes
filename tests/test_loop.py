import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import demo
from local_rag import Settings, ask, model, store


class DemoTests(unittest.TestCase):
    """The README shows this output, so it has to stay true."""

    def test_refuses_without_calling_the_model(self):
        _, question, replies = demo.CASES[0]
        answer = demo.run(question, replies)
        self.assertFalse(answer.answered)
        self.assertEqual(answer.model_calls, 0)

    def test_answers_in_one_call(self):
        _, question, replies = demo.CASES[1]
        answer = demo.run(question, replies)
        self.assertTrue(answer.answered, answer.reason)
        self.assertEqual(answer.model_calls, 1)

    def test_catches_a_wrong_number_and_retries_once(self):
        _, question, replies = demo.CASES[2]
        answer = demo.run(question, replies)
        self.assertTrue(answer.answered, answer.reason)
        self.assertEqual(answer.model_calls, 2)
        self.assertIn("28", answer.steps[3].detail)

    def test_gives_up_when_the_retry_is_wrong_too(self):
        _, question, _ = demo.CASES[2]
        answer = demo.run(question, [demo.WRONG, demo.WRONG])
        self.assertFalse(answer.answered)
        self.assertEqual(answer.text, "")

    def test_a_dead_model_is_reported_not_hidden(self):
        question = demo.CASES[1][1]
        with patch("local_rag.loop.model.complete_json", side_effect=model.ModelError("down")):
            answer = ask(question, Settings(notes=demo.NOTES))
        self.assertFalse(answer.answered)
        self.assertIn("down", answer.reason)

    def test_a_marker_without_a_quote_is_rejected(self):
        question = demo.CASES[1][1]
        quote = {"evidence": "E1", "quoted_span": ""}
        first = store.search(question, demo.NOTES, k=Settings().context_k)[0]
        quote["quoted_span"] = first.snippet.strip().splitlines()[-1][:40]
        reply = {"answered": True, "answer": "It is true [E1]. So is this [E2].", "citations": [quote]}
        answer = demo.run(question, [reply, reply])
        self.assertFalse(answer.answered)
        self.assertIn("E2", answer.reason)


class ServerTests(unittest.TestCase):
    """A bad server should give a clear message, never a traceback."""

    def test_timeout(self):
        with patch("urllib.request.urlopen", side_effect=TimeoutError()):
            with self.assertRaises(model.ModelError):
                model.complete("s", "u")

    def test_reply_that_is_not_json(self):
        with patch("urllib.request.urlopen") as opened:
            opened.return_value.__enter__.return_value.read.return_value = b"<html>"
            with self.assertRaises(model.ModelError):
                model.complete("s", "u")


class SearchTests(unittest.TestCase):
    def test_best_note_comes_first(self):
        hits = store.search("Why did people stop at the photo step?", demo.NOTES)
        self.assertEqual(hits[0].source, "onboarding-interviews.md")

    def test_common_words_do_not_count_as_a_match(self):
        self.assertEqual(store.search("what is the", demo.NOTES), [])

    def test_empty_folder_finds_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(store.search("photo step", folder), [])

    def test_headings_become_titles_not_chunks(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "n.md").write_text("# Tyres\n\nPump to 80 psi.", encoding="utf-8")
            hits = store.search("tyres", folder)
            self.assertEqual([(h.title, h.snippet) for h in hits], [("Tyres", "Pump to 80 psi.")])


if __name__ == "__main__":
    unittest.main()
