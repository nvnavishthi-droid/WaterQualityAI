"""Offline checks for saved-lake navigation, aligned overlays, and summary exports.

Run from the repository root: python -m unittest discover -s tests
"""

import json
from pathlib import Path
import unittest

import numpy as np
import rasterio
from streamlit.testing.v1 import AppTest

from dashboard_ui import load_layers, overlay_water, summary_bytes


class DashboardTests(unittest.TestCase):
    def test_overlay_preserves_original_pixels_outside_water(self):
        for folder in sorted(Path("outputs/locations").iterdir()):
            if not folder.is_dir():
                continue
            with self.subTest(lake=folder.name):
                rgb, mask = load_layers(str(folder / "rgb.png"), str(folder / "water_mask.png"), ())
                with rasterio.open(folder / "water_mask.tif") as source:
                    expected_water = source.read(1) > 0
                np.testing.assert_array_equal(mask, expected_water)
                np.testing.assert_array_equal(np.asarray(overlay_water(rgb, mask, 0)), np.asarray(rgb))
                overlay = np.asarray(overlay_water(rgb, mask, 100))
                np.testing.assert_array_equal(overlay[~mask], np.asarray(rgb)[~mask])
                self.assertTrue(np.all(overlay[mask] == [0, 157, 190]))

    def test_summary_exports_selected_values_and_scope(self):
        for path in Path("outputs/locations").glob("*/analysis.json"):
            analysis = json.loads(path.read_text())
            exported = json.loads(summary_bytes(analysis, None))
            self.assertEqual(exported["analysis"]["study_area"], analysis["study_area"])
            self.assertEqual(exported["analysis"]["indices"], analysis["indices"])
            self.assertIn("laboratory measurements", exported["scientific_scope"])
            self.assertNotIn("outputs", exported["analysis"])

    def test_saved_lakes_render_correct_metrics_and_controls(self):
        app = AppTest.from_file("waterqualityai_final.py", default_timeout=30).run()
        self.assertEqual(list(app.exception), [])
        self.assertEqual([tab.label for tab in app.tabs],
                         ["Overview", "Satellite view", "Compare lakes", "Trends", "Research"])
        lake_selector = next(item for item in app.selectbox if item.label == "Select saved lake")
        for lake in lake_selector.options:
            app.sidebar.selectbox[0].select(lake).run()
            self.assertEqual(list(app.exception), [])
            analysis = next(json.loads(p.read_text()) for p in Path("outputs/locations").glob("*/analysis.json")
                            if json.loads(p.read_text())["study_area"] == lake)
            self.assertEqual(app.metric[0].value,
                             f"{analysis['water_detection']['water_area_percentage']:.2f}%")
        app.slider(key="mask_opacity").set_value(0).run()
        self.assertEqual(list(app.exception), [])
        app.radio(key="satellite_display").set_value("Original").run()
        self.assertEqual(list(app.exception), [])

    def test_custom_location_empty_state_does_not_start_satellite_processing(self):
        app = AppTest.from_file("waterqualityai_final.py", default_timeout=30).run()
        app.sidebar.radio[0].set_value("Custom location").run()
        self.assertEqual(list(app.exception), [])
        self.assertTrue(any(button.label == "Analyze custom location" for button in app.button))
        self.assertEqual(len(app.status), 0)
        self.assertTrue(any("Enter a lake name" in info.value for info in app.info))

    def test_missing_historical_data_renders_recovery_message(self):
        app = AppTest.from_string(
            "import pandas as pd\n"
            "import dashboard_ui as ui\n"
            "from unittest.mock import patch\n"
            "with patch.object(ui, 'read_csv', return_value=pd.DataFrame()):\n"
            "    ui.render_trends('Unknown lake')\n",
            default_timeout=30,
        ).run()
        self.assertEqual(list(app.exception), [])
        self.assertTrue(any("Historical observations are unavailable" in info.value for info in app.info))

    def test_custom_connection_failure_has_an_explicit_error_state(self):
        source = Path("waterqualityai_final.py").read_text().replace(
            "page_intro()\n",
            "page_intro()\ninitialize_gee = lambda: (False, 'Offline test connection failure')\n",
            1,
        )
        app = AppTest.from_string(source, default_timeout=30).run()
        app.sidebar.radio[0].set_value("Custom location").run()
        app.sidebar.button[0].click().run()
        self.assertEqual(list(app.exception), [])
        self.assertTrue(any("initialization failed" in error.value for error in app.error))
        self.assertEqual(app.status[0].proto.label, "Analysis could not be completed")

    def test_custom_success_preserves_result_when_overlay_control_changes(self):
        setup = '''
_fixture = load_json("outputs/locations/Chembarambakkam_Lake/analysis.json")
initialize_gee = lambda: (True, None)
find_best_sentinel_image = lambda *args: {
    "image": None, "study_region": None, "image_date": "2025-10-31",
    "cloud": 0.04, "coverage": 100, "image_id": "offline-fixture", "selection_rule": "offline fixture"
}
create_live_analysis = lambda **kwargs: {**_fixture, "study_area": kwargs["study_area"]}
download_visual_images = lambda *args: {
    "rgb_png": "outputs/locations/Chembarambakkam_Lake/rgb.png",
    "water_mask_png": "outputs/locations/Chembarambakkam_Lake/water_mask.png",
    "rgb_array": np.zeros((128, 128, 3), dtype=np.uint8)
}
'''
        source = Path("waterqualityai_final.py").read_text().replace("page_intro()\n", "page_intro()\n" + setup, 1)
        source = source.replace("land_cover_context = None\n",
                                "classify_rgb = lambda image: None\nland_cover_context = None\n", 1)
        app = AppTest.from_string(source, default_timeout=30).run()
        app.sidebar.radio[0].set_value("Custom location").run()
        app.sidebar.button[0].click().run()
        self.assertEqual(list(app.exception), [])
        self.assertEqual(app.status[0].proto.label, "Satellite analysis complete")
        self.assertTrue(any(header.value == "My Custom Lake" for header in app.header))
        app.slider(key="mask_opacity").set_value(75).run()
        self.assertEqual(list(app.exception), [])
        self.assertTrue(any(header.value == "My Custom Lake" for header in app.header))
        self.assertEqual(app.metric[0].value, "21.39%")


if __name__ == "__main__":
    unittest.main()
