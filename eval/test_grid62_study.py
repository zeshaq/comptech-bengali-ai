"""Readout bookkeeping on invented pages without reading stored material."""
from collections import Counter
import unittest
from unittest.mock import patch

import grid62_study as study
from test_grid62_metrics import observation, source


class TestContent(unittest.TestCase):
    def test_unsupported(self):
        route, _ = observation(source())
        for i, crop in enumerate(route["crops"]):
            crop["eligible"] = i >= 1
        expected = [dict(crop=i-1) for i in range(1,len(route["crops"]))]
        with patch.object(study.grid,"readings",return_value=(expected,Counter())) as mock:
            lines, reasons = study.project(None,route,{})
        self.assertEqual(len(mock.call_args[0][1]["crops"]),len(expected))
        self.assertEqual([r["crop"] for r in lines],list(range(1,len(route["crops"]))))
        self.assertEqual(reasons,Counter({"unsupported dimensions":1}))

    def test_single_bad_crop(self):
        page = source()
        route, lines = observation(page)
        records = [dict(page=page, routes=dict.fromkeys(study.metrics.METHODS,route))]
        outcomes = [(lines,Counter()),(lines,Counter(format=1)),(lines,Counter())]
        with patch.object(study,"project",side_effect=outcomes):
            raw, held, report = study.content(None,records,None)
        self.assertEqual(raw[0]["lines"]["small"],lines)
        self.assertEqual(held[0]["lines"]["small"],[])
        self.assertEqual(held[0]["lines"]["closed"],lines)
        self.assertEqual(report["tables"]["small"]["activity"]["withheld"],1)
        self.assertEqual(report["tables"]["small"]["activity"]["withheld_regions"],len(lines))
        self.assertEqual(report["tables"]["small"]["rejected"]["format"],1)

    def test_no_calls_not_accepted(self):
        page = source("control",control="blank")
        routes = {k:dict(crops=[]) for k in study.metrics.METHODS}
        _, _, report = study.content(None,[dict(page=page,routes=routes)],{})
        self.assertEqual(report["controls"]["small"]["activity"]["available"],0)
        self.assertEqual(report["blank"]["small"]["activity"]["blank_no_calls"],1)


if __name__ == "__main__":
    unittest.main()
