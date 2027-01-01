"""Regression fixtures for verifiable count pairs. No model or network needed."""
from pathlib import Path
import unittest

import demo
from local_rag.verify import Citation, verify


PARAGRAPH = Path(demo.NOTES, 'pricing-test.md').read_text(encoding='utf-8').split('\n\n')[1]


class CountPairTests(unittest.TestCase):
    def test_true_pairs_including_both_groups(self):
        for text in ('18 of 240', '11 out of 236', '18/240 vs. 11/236', '18 **of** 240'):
            with self.subTest(text=text):
                self.assertTrue(verify(text, [Citation('c', PARAGRAPH)], {'c': PARAGRAPH}).ok)

    def test_rejects_mixing_groups_even_in_one_quote(self):
        for text in ('11 of 240', '18 out of 236', '240/18', '18/240 vs. 11/240'):
            with self.subTest(text=text):
                self.assertFalse(verify(text, [Citation('c', PARAGRAPH)], {'c': PARAGRAPH}).ok)

    def test_right_pair_elsewhere_in_chunk_cannot_rescue_wrong_quote(self):
        result = verify('11 of 236', [Citation('c', demo.QUOTE)], {'c': PARAGRAPH})
        self.assertFalse(result.ok)

    def test_cannot_join_unrelated_quotes(self):
        evidence = {'a': 'We had 18 buyers.', 'b': 'A poll had 240 voters.'}
        quotes = [Citation(k, v) for k, v in evidence.items()]
        self.assertFalse(verify('18 of 240', quotes, evidence).ok)

    def test_comma_formatting(self):
        quote = '18 of 1,240 visitors participated.'
        self.assertTrue(verify('18/1240', [Citation('c', quote)], {'c': quote}).ok)

    def test_partial_quote_cannot_cut_off_a_digit(self):
        # Both 18 and 240 occur separately, but the quoted 18 is the tail of 118.
        source = '118 of 240 visitors bought it. Another 18 left.'
        self.assertFalse(verify('18 of 240', [Citation('c', demo.QUOTE)], {'c': source}).ok)

    def test_pair_check_follows_number_switch(self):
        self.assertTrue(verify('11/240', [Citation('c', demo.QUOTE)],
                               {'c': PARAGRAPH}, check_numbers=False).ok)

    def test_wrong_group_triggers_one_rewrite(self):
        question = 'How many visitors bought the yearly plan?'
        wrong = {**demo.FIXED, 'answer': '11 of 240 visitors bought the yearly plan [E1].'}
        fixed = demo.run(question, [wrong, demo.FIXED])
        self.assertTrue(fixed.answered)
        self.assertEqual(fixed.model_calls, 2)
        self.assertIn('11 of 240', fixed.steps[3].detail)
        refused = demo.run(question, [wrong, wrong])
        self.assertFalse(refused.answered)
        self.assertEqual(refused.model_calls, 2)
