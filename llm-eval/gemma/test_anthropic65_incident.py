"""Invented checks for missing-response accounting."""
import unittest

import anthropic65_incident as inc


class IncidentTests(unittest.TestCase):
    def test_roster(self):
        self.assertEqual([len(inc.roster(n)) for n in (274, 278, 480)], [547, 554, 958])
        for stem in ("136-sonnet", "138-sonnet"):
            self.assertIn(stem+".start", inc.roster(480))
            self.assertNotIn(stem+".json", inc.roster(480))
            self.assertIn(stem.replace("sonnet", "haiku")+".json", inc.roster(480))
        self.assertEqual(inc.slot(139), ("sonnet", "haiku"))

    def test_missing_has_no_usage(self):
        replies = [dict(index=i, seconds=1.0, stop="end_turn", parts=1, text="{}",
                        usage=dict(input_tokens=2, output_tokens=1, cache_creation_input_tokens=0,
                                   cache_read_input_tokens=0), cost_micro=7, rate_delays=[])
                   for i in range(240)]
        replies[136] = replies[138] = None
        translated, run = inc.observed(replies)
        self.assertEqual((len(translated), run["requests"], run["unconfirmed"]), (240, 238, 2))
        self.assertEqual(run["usage"]["input_tokens"], 476)
        self.assertEqual(run["cost_micro"], 238*7)
        self.assertEqual(run["segments"]["139-239"]["requests"], 101)
        self.assertFalse(translated[136]["stopped"])
        self.assertIsNone(translated[138]["tokens"])
        self.assertIsNone(inc.guard.metrics.parse(translated[138]["text"]))

    def test_best_case_only_replaces_missing(self):
        pages = [(None, dict(group=i, state=a, order=b)) for i in range(4)
                 for a, b in inc.guard.metrics.SLOTS]

        def readings(missed):
            result = {}
            for i in range(4):
                success = [i*4+j not in missed for j in range(4)]
                result[i] = dict(pages=success, fields=success*3, groups=(all(success),))
            return result

        core = {"control": readings({8, 13}), "sonnet": readings({1, 4, 6, 8})}
        bound = inc.sensitivity(core, pages, {1, 4})
        self.assertEqual((bound["affected_groups"], bound["intact_groups"], bound["sonnet_best_groups"]),
                         (2, 2, 2))
        self.assertEqual(bound["intact"]["control"]["groups"],
                         dict(n=2, correct=0, gained_by_sonnet=1, lost_by_sonnet=0))
        self.assertEqual(inc.sensitivity(core, pages, {4, 6})["affected_groups"], 1)


if __name__ == "__main__":
    unittest.main()
