"""Run the dashboard with aggregate files and optional fictional station rows."""

import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from reliability import SUMMARY

try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None


@unittest.skipUnless(AppTest, "Install requirements.txt to exercise Streamlit")
class Dashboard(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name in (
            "failure_dashboard.py",
            "component_regression_params.json",
            SUMMARY.name,
        ):
            shutil.copyfile(SUMMARY.parent / name, self.root / name)

    def run_app(self):
        app = AppTest.from_file(
            str(self.root / "failure_dashboard.py"), default_timeout=45
        ).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        return app

    def test_summary_only(self):
        app = self.run_app()
        self.assertEqual(len(app.tabs), 4)
        self.assertTrue(app.info)
        self.assertEqual(app.selectbox(key="risk_start").value, 3)
        self.assertEqual(app.selectbox(key="risk_end_3").value, 5)
        bars = json.loads(app.get("plotly_chart")[0].proto.spec)["data"][0]
        self.assertEqual([s.split("%")[0] for s in bars["text"]], ["23.6", "47.8"])
        app.selectbox(key="risk_start").select(7).run()
        self.assertEqual(app.selectbox(key="risk_end_7").value, 10)
        app.sidebar.selectbox[0].select("Underground").run()
        self.assertFalse(app.exception)
        self.assertIn("8 records", app.get("plotly_chart")[0].proto.spec)

    def test_korean_and_custom_model(self):
        app = self.run_app()
        app.radio[0].set_value("ko").run()
        self.assertEqual(app.tabs[0].label, "사용 연수별 고장 위험")
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric), 7)

    def test_lookup_treats_brackets_as_text(self):
        app = self.run_app()
        self.assertFalse(app.text_input)
        with (self.root / "psd_failures_cleaned_filtered.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "Component_EN",
                    "Component",
                    "Station",
                    "Station_EN",
                    "Station_Daily_Runs",
                ]
            )
            writer.writerow(["Motor", "모터", "가상역", "Example [West]", 105])
        app.run()
        app.text_input[0].set_value("[").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe), 1)
        self.assertEqual(len(app.dataframe[0].value), 1)
