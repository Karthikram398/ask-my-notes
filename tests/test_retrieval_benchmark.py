import unittest

from benchmark import run


class BenchmarkTests(unittest.TestCase):
    def test_replay(self):
        questions, docs = run.inputs()
        rows = run.evaluate(questions, docs, run.cached(questions, docs))
        for method, complete, relevant, returned, missing in (
            ("BM25", 8, 12, 20, 3), ("MiniLM", 14, 18, 32, 4), ("Hybrid", 13, 17, 32, 4)
        ):
            counts = run.metrics(rows, method)
            self.assertEqual([counts[key] for key in (
                "complete", "answerable", "multiple_hits", "relevant", "returned",
                "any_candidate", "unsupported"
            )], [complete, 16, 2, relevant, returned, missing, 4])

    def test_fusion_tie_break(self):
        self.assertEqual(run.fuse(["z", "a"], ["a", "z"]), ["a", "z"])
        self.assertEqual(run.fuse([], ["a"]), ["a"])

    def test_no_free_credit_for_empty_or_partial_evidence(self):
        rows = [
            ("multiple", "two", {"a", "b"}, {"m": ["a", "c", "b"]}),
            ("missing", "none", set(), {"m": []}),
        ]
        counts = run.metrics(rows, "m")
        self.assertEqual(counts["answerable"], 1)
        self.assertEqual(counts["complete"], 0)
        self.assertEqual(counts["relevant"], 1)
        self.assertEqual(counts["any_candidate"], 0)
        self.assertEqual(run.metrics(rows, "m", k=3)["complete"], 1)

    def test_fails_closed_when_inputs_change(self):
        questions, docs = run.inputs()
        with self.assertRaises(ValueError):
            run.cached(questions[::-1], docs)
        with self.assertRaises(ValueError):
            run.cached(questions, {**docs, "new": "updated text"})
