import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from local_rag import verify
from local_rag.verify import Citation


class NumberBoundaryTests(unittest.TestCase):
    """The false positives this guard exists to stop."""

    def test_does_not_match_inside_a_longer_integer(self):
        self.assertFalse(verify.number_present("12", "we reviewed 112 appeals"))

    def test_does_not_match_inside_a_decimal(self):
        self.assertFalse(verify.number_present("12", "precision was 0.12 overall"))

    def test_does_not_match_an_ordinal_suffix(self):
        self.assertFalse(verify.number_present("12", "the 12th cohort"))

    def test_matches_a_standalone_integer(self):
        self.assertTrue(verify.number_present("12", "we reviewed 12 appeals"))

    def test_matches_a_percentage(self):
        self.assertTrue(verify.number_present("97.5", "citation validity 97.5% held"))

    def test_thousands_separator_matches_plain_form(self):
        self.assertTrue(verify.number_present("1,200", "a sample of 1200 cases"))
        self.assertTrue(verify.number_present("1200", "a sample of 1,200 cases"))

    def test_extracts_decimals_and_thousands(self):
        found = verify.numbers_in("precision rose from 0.64 to 0.71 across 1,200 cases")
        self.assertIn("0.64", found)
        self.assertIn("0.71", found)
        self.assertIn("1,200", found)

    def test_catches_numbers_glued_to_letters(self):
        note = "18 of 240 visitors bought it"
        for wrong in ("28k visitors", "$28M revenue", "28x growth", "the 28th visitor", "In 1999"):
            token = verify.numbers_in(wrong)
            self.assertTrue(token, wrong)
            self.assertFalse(verify.number_present(token[0], note), wrong)

    def test_accepts_the_same_number_written_differently(self):
        self.assertTrue(verify.number_present("28k", "we had 28,000 visitors"))
        self.assertTrue(verify.number_present("2.5M", "about 2.5 million rows"))
        self.assertTrue(verify.number_present("24GB", "it needs 24 GB"))
        self.assertTrue(verify.number_present("1200", "a sample of 1,200 cases"))

    def test_does_not_match_inside_a_thousands_figure(self):
        self.assertFalse(verify.number_present("200", "a sample of 1,200 cases"))

    def test_ignores_evidence_labels(self):
        self.assertEqual(verify.numbers_in("18 bought it [E1]."), ["18"])


class CitationTests(unittest.TestCase):
    EV = {"c1": "An eval set is a collection of examples that start an agent run.",
          "c2": "Production traces and bug reports are worth more than the rest combined."}

    def test_accepts_a_verbatim_span(self):
        verdict = verify.verify(
            "Eval sets collect examples [E1].",
            [Citation("c1", "a collection of examples")],
            self.EV,
        )
        self.assertTrue(verdict.ok, verdict.reason)

    def test_rejects_a_span_that_is_not_in_the_chunk(self):
        verdict = verify.verify(
            "Eval sets collect examples.",
            [Citation("c1", "a collection of counterexamples")],
            self.EV,
        )
        self.assertFalse(verdict.ok)
        self.assertEqual(verdict.code, "P01")

    def test_rejects_a_chunk_that_was_never_retrieved(self):
        verdict = verify.verify(
            "Something.", [Citation("c9", "whatever text here")], self.EV
        )
        self.assertFalse(verdict.ok)
        self.assertEqual(verdict.code, "P07")

    def test_rejects_an_answer_with_no_citations(self):
        verdict = verify.verify("Confident prose.", [], self.EV)
        self.assertFalse(verdict.ok)
        self.assertEqual(verdict.code, "P07")

    def test_rejects_a_too_short_span(self):
        verdict = verify.verify("x", [Citation("c1", "An eval")], self.EV)
        self.assertFalse(verdict.ok)

    def test_all_or_nothing_one_bad_citation_fails_the_answer(self):
        """A good citation must not rescue an answer carrying a bad one."""
        verdict = verify.verify(
            "Two claims.",
            [Citation("c1", "a collection of examples"), Citation("c2", "invented wording")],
            self.EV,
        )
        self.assertFalse(verdict.ok)
        self.assertEqual(verdict.valid_citations, [])

    def test_span_survives_whitespace_and_smart_quotes(self):
        evidence = {"c3": "The  team’s  north-star   metric\nwas weekly actives."}
        verdict = verify.verify(
            "North star [E1].", [Citation("c3", "team's north-star metric was weekly")], evidence
        )
        self.assertTrue(verdict.ok, verdict.reason)

    def test_span_survives_markdown_emphasis(self):
        """The real failure from the first live run: the model drops ** around a phrase."""
        evidence = {"c4": "**Production traces and bug reports** are worth more than the rest combined."}
        verdict = verify.verify(
            "Traces matter most [E1].",
            [Citation("c4", "Production traces and bug reports are worth more than the rest combined.")],
            evidence,
        )
        self.assertTrue(verdict.ok, verdict.reason)

    def test_span_survives_a_heading_marker(self):
        evidence = {"c5": "### The eval set\n\nAn eval set is a collection of examples."}
        verdict = verify.verify(
            "Definition [E1].", [Citation("c5", "The eval set An eval set is a collection")], evidence
        )
        self.assertTrue(verdict.ok, verdict.reason)

    def test_number_not_in_evidence_is_rejected(self):
        verdict = verify.verify(
            "Roughly 42% of runs failed.",
            [Citation("c2", "Production traces and bug reports")],
            self.EV,
        )
        self.assertFalse(verdict.ok)
        self.assertEqual(verdict.unsupported_numbers, ["42"])

    def test_number_check_can_be_disabled(self):
        verdict = verify.verify(
            "Roughly 42% of runs failed.",
            [Citation("c2", "Production traces and bug reports")],
            self.EV,
            check_numbers=False,
        )
        self.assertTrue(verdict.ok, verdict.reason)


if __name__ == "__main__":
    unittest.main(verbosity=2)
