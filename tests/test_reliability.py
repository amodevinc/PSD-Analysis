import csv
import json
import tempfile
import unittest
from itertools import combinations
from pathlib import Path
from xml.etree import ElementTree as ET

from build_explorer import DOCS, outputs
from reliability import (
    LOCATIONS,
    SUMMARY,
    YEARS,
    Curve,
    conditional_failure,
    read_curves,
)


class ConditionalRisk(unittest.TestCase):
    def test_risk_is_relative_to_the_survivors(self):
        self.assertAlmostEqual(conditional_failure(0.8, 0.6), 0.25)

    def test_endpoints(self):
        self.assertEqual(conditional_failure(1, 1), 0)
        self.assertEqual(conditional_failure(0.1, 0), 1)

    def test_impossible_inputs(self):
        for a, b in (
            (0, 0),
            (1.1, 1),
            (0.4, 0.5),
            (0.3, -0.01),
            (float("nan"), 0),
            (1, float("inf")),
        ):
            with self.subTest(values=(a, b)), self.assertRaises(ValueError):
                conditional_failure(a, b)

    def test_input_years_must_be_ordered_observation_times(self):
        sample = read_curves()["Motor", "Overall"]
        for a, b in [(3, 3), (5, 3), (1, 4), (0, 3)]:
            with self.assertRaises(ValueError):
                sample.risk(a, b)


class PublishedTable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.curves = read_curves()
        with SUMMARY.open(encoding="utf-8-sig", newline="") as f:
            cls.source = list(csv.DictReader(f))

    def test_location_counts_reconcile(self):
        self.assertEqual(len(self.curves), 27)
        counts = [
            sum(c.records for c in self.curves.values() if c.location == loc)
            for loc in LOCATIONS
        ]
        self.assertEqual(counts, [10078, 8341, 1734])
        unknown = sum(
            int(r["Group_Size"])
            for r in self.source
            if r["Location_Type_EN"] == "Unknown"
        )
        self.assertEqual(counts[0], counts[1] + counts[2] + unknown)
        self.assertEqual(unknown, 3)

    def test_featured_comparison(self):
        for name, want in [
            ("Entry/Exit Sensor", "47.8%"),
            ("Obstacle Sensor", "23.6%"),
        ]:
            self.assertEqual(f"{self.curves[name, 'Overall'].risk(3, 5):.1%}", want)
        self.assertEqual(self.curves["Entry/Exit Sensor", "Underground"].records, 8)

    def test_all_intervals_match_source_and_embedded_data(self):
        html = (DOCS / "explorer.html").read_text(encoding="utf-8")
        payload = json.loads(
            html.split('id="curves" type="application/json">')[1].split("</script>")[0]
        )
        data = {(r["name"], r["location"]): r for r in payload["series"]}
        self.assertEqual(set(data), set(self.curves))
        self.assertEqual(payload["years"], list(YEARS))
        n = 0
        for row in self.source:
            key = (row["Component_EN"], row["Location_Type_EN"])
            if key[1] == "Unknown":
                continue
            self.assertEqual(data[key]["count"], int(row["Group_Size"]))
            for start, end in combinations(YEARS, 2):
                a, b = (float(row[f"Survival_Prob_{t * 365}d"]) for t in (start, end))
                with self.subTest(key=key, years=(start, end)):
                    self.assertAlmostEqual(
                        self.curves[key].risk(start, end), (a - b) / a
                    )
                    self.assertEqual(data[key]["survival"][YEARS.index(start)], a)
                    self.assertEqual(data[key]["survival"][YEARS.index(end)], b)
                n += 1
        self.assertEqual(n, 405)

    def test_bad_curve_rejected(self):
        with self.assertRaises(ValueError):
            Curve.from_row(dict(self.source[0], Survival_Prob_1825d="1"))

    def test_duplicate_or_incomplete_groups_rejected(self):
        for rows in (
            self.source + [self.source[0]],
            self.source[1:],
            [dict(self.source[0], Group_Size="1")] + self.source[1:],
        ):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "sample.csv"
                with path.open("w", newline="") as f:
                    out = csv.DictWriter(f, fieldnames=rows[0].keys())
                    out.writeheader()
                    out.writerows(rows)
                with self.assertRaises(ValueError):
                    read_curves(path)

    def test_saved_charts_and_explorer_are_current(self):
        for file, rendered in outputs():
            self.assertEqual(file.read_text(encoding="utf-8"), rendered)
            if file.suffix == ".svg":
                labels = list(ET.fromstring(rendered).itertext())
                self.assertIn("47.8%", labels)
                self.assertIn("23.6%", labels)
