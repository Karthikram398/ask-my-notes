import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from local_rag import loop, model, store


class ReasoningStripTests(unittest.TestCase):
    def test_removes_a_think_block(self):
        self.assertEqual(
            model.strip_reasoning("<think>let me see\nhmm</think>The answer is 4."),
            "The answer is 4.",
        )

    def test_removes_a_multiline_think_block_with_json_after(self):
        raw = '<think>\nplanning\n</think>\n{"answered": true}'
        self.assertEqual(model.strip_reasoning(raw), '{"answered": true}')

    def test_removes_a_stray_closing_tag(self):
        self.assertEqual(model.strip_reasoning("</think>  Answer."), "Answer.")

    def test_leaves_normal_text_alone(self):
        self.assertEqual(model.strip_reasoning("  Plain answer.  "), "Plain answer.")


class LabelTests(unittest.TestCase):
    HANDLES = {
        "E1": store.Hit("a.md#1", "a.md", "A", "text", 1.0),
        "E2": store.Hit("b.md#1", "b.md", "B", "text", 1.0),
    }

    def read(self, label):
        payload = {"citations": [{"evidence": label, "quoted_span": "some words here"}]}
        return loop._citations(payload, self.HANDLES)

    def test_maps_a_label_back_to_its_chunk(self):
        citations, unknown = self.read("E2")
        self.assertEqual((citations[0].chunk_id, unknown), ("b.md#1", []))

    def test_ignores_case(self):
        self.assertEqual(self.read("e1")[0][0].chunk_id, "a.md#1")

    def test_flags_a_label_the_model_was_never_shown(self):
        self.assertEqual(self.read("E7"), ([], ["E7"]))


if __name__ == "__main__":
    unittest.main()
