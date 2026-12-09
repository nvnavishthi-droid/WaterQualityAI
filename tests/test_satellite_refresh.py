import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock

from satellite_refresh import (ObservationService, RefreshError, SENTINEL_COLLECTION,
                               REFRESH_SECONDS, RETRY_SECONDS, location_key,
                               next_check_at, search_window)

PNG = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII=')


class RefreshTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.now = datetime(2026, 12, 9, 8, tzinfo=timezone.utc)
        self.scene_date = '2026-11-20'
        self.initialize = Mock(return_value=(True, None))
        self.select = Mock(side_effect=self.scene)
        self.analyze = Mock(side_effect=self.analysis)
        self.download = Mock(side_effect=self.images)
        self.service = ObservationService(self.root, self.initialize,
            selector=self.select, analyzer=self.analyze, downloader=self.download,
            clock=lambda: self.now)
        self.args = ('Puzhal Lake', 13.19, 80.17, 5)

    def scene(self, *args, **kwargs):
        return {'image': self.scene_date, 'study_region': 'region',
                'image_id': self.scene_date + '_scene', 'image_date': self.scene_date,
                'cloud': 1, 'coverage': 100, 'local_cloud': 0,
                'search_start': '2026-06-12', 'search_end': '2026-12-10',
                'selection_rule': 'Newest usable scene'}

    @staticmethod
    def analysis(**kw):
        return {'study_area': kw['study_area'], 'latitude': kw['latitude'],
                'longitude': kw['longitude'], 'buffer_km': kw['buffer_km'],
                'sentinel2': {'image_id': SENTINEL_COLLECTION + '/' + kw['image_id'],
                             'image_date': kw['image_date']},
                'water_detection': {'water_area_percentage': 22},
                'indices': {'NDWI': {'mean': .4}}}

    @staticmethod
    def images(image, region, output):
        for name in ['rgb.png', 'water_mask.png']:
            (output / name).write_bytes(PNG)

    def current(self):
        return self.root / location_key(*self.args) / 'current.json'

    def test_date_window_rolls_into_new_year_and_includes_today(self):
        start, end = search_window(datetime(2026, 12, 31, 23, tzinfo=timezone.utc))
        self.assertEqual(end, '2027-01-01')
        self.assertEqual(start, '2026-07-04')
        self.assertEqual(search_window(datetime(2027, 1, 1, tzinfo=timezone.utc))[1], '2027-01-02')

    def test_cache_avoids_reanalysis_until_due(self):
        first = self.service.get(*self.args)
        second = self.service.get(*self.args)
        self.assertEqual(first, second)
        self.assertEqual(self.select.call_count, 1)
        self.assertEqual(self.analyze.call_count, 1)
        self.now += timedelta(seconds=REFRESH_SECONDS)
        third = self.service.get(*self.args)
        self.assertEqual(self.select.call_count, 2)
        self.assertEqual(self.analyze.call_count, 1)
        self.assertNotEqual(first['last_checked_at'], third['last_checked_at'])

    def test_new_scene_replaces_metrics_and_both_images_as_one_bundle(self):
        first = self.service.get(*self.args)
        self.scene_date = '2026-12-02'
        second = self.service.get(*self.args, force=True)
        self.assertEqual(second['analysis']['sentinel2']['image_date'], '2026-12-02')
        self.assertNotEqual(first['rgb_png'], second['rgb_png'])
        self.assertEqual(Path(second['rgb_png']).parent, Path(second['water_mask_png']).parent)
        self.assertEqual(self.download.call_args.args[0], '2026-12-02')
        self.assertTrue(Path(first['rgb_png']).exists())  # readers keep their generation

    def test_force_checks_catalog_but_does_not_recompute_unchanged_scene(self):
        self.service.get(*self.args)
        self.service.get(*self.args, force=True)
        self.assertEqual(self.select.call_count, 2)
        self.assertEqual(self.download.call_count, 1)

    def test_failed_new_download_keeps_original_generation_and_timestamp(self):
        first = self.service.get(*self.args)
        old = json.loads(self.current().read_text())
        self.scene_date = '2026-12-02'
        self.now += timedelta(hours=7)
        self.download.side_effect = OSError('network unavailable')
        result = self.service.get(*self.args)
        self.assertEqual(result['analysis'], first['analysis'])
        self.assertEqual(result['rgb_png'], first['rgb_png'])
        self.assertEqual(result['last_checked_at'], first['last_checked_at'])
        self.assertIn('could not be refreshed', result['refresh_error'])
        self.assertEqual(json.loads(self.current().read_text())['generation'], old['generation'])
        self.assertEqual(list(self.current().parent.glob('.pending-*')), [])
        self.assertEqual(next_check_at(result), (self.now + timedelta(seconds=RETRY_SECONDS)).timestamp())

    def test_failures_without_cache_retry_after_backoff_or_manual_refresh(self):
        self.select.return_value = None
        self.select.side_effect = None
        for _ in range(2):
            with self.assertRaises(RefreshError):
                self.service.get(*self.args)
        self.assertEqual(self.select.call_count, 1)
        with self.assertRaises(RefreshError):
            self.service.get(*self.args, force=True)
        self.assertEqual(self.select.call_count, 2)
        self.now += timedelta(seconds=RETRY_SECONDS)
        with self.assertRaises(RefreshError):
            self.service.get(*self.args)
        self.assertEqual(self.select.call_count, 3)

    def test_corrupted_image_is_never_returned_as_a_good_cache(self):
        first = self.service.get(*self.args)
        Path(first['rgb_png']).write_bytes(b'broken')
        self.select.side_effect = RuntimeError('offline')
        with self.assertRaises(RefreshError):
            self.service.get(*self.args)

    def test_locations_and_custom_coordinates_have_separate_cache_entries(self):
        first = self.service.get(*self.args)
        custom = self.service.get('Marina', 13.05418, 80.28368, 5)
        self.assertEqual(custom['analysis']['study_area'], 'Marina')
        self.assertEqual(custom['analysis']['longitude'], 80.28368)
        self.assertNotEqual(first['rgb_png'], custom['rgb_png'])

    def test_older_or_future_scenes_cannot_replace_a_current_result(self):
        first = self.service.get(*self.args)
        for incorrect_date in ['2026-11-01', '2026-12-10']:
            self.scene_date = incorrect_date
            result = self.service.get(*self.args, force=True)
            self.assertEqual(result['rgb_png'], first['rgb_png'])
            self.assertIsNotNone(result['refresh_error'])

    def test_mismatched_measurements_are_not_published(self):
        self.analyze.side_effect = lambda **kw: {'sentinel2': {'image_id': 'other-scene', 'image_date': '2026-11-20'}}
        with self.assertRaises(RefreshError):
            self.service.get(*self.args)
        self.assertNotIn('generation', json.loads(self.current().read_text()))
        self.assertEqual(self.download.call_count, 0)

    def test_concurrent_requests_only_fetch_a_location_once(self):
        def slow(*args, **kw):
            time.sleep(.05)
            return self.scene(*args, **kw)
        self.select.side_effect = slow
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: self.service.get(*self.args), range(2)))
        self.assertEqual(results[0], results[1])
        self.assertEqual(self.select.call_count, 1)

    def test_invalid_coordinates_never_call_earth_engine(self):
        for args in [('Bad', 91, 80, 5), ('Bad', 13, float('nan'), 5), ('Bad', 13, 80, 0)]:
            with self.assertRaises(ValueError):
                self.service.get(*args)
        self.initialize.assert_not_called()


if __name__ == '__main__':
    unittest.main()
