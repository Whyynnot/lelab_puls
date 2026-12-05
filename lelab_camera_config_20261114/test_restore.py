import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

BUNDLE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('restore', BUNDLE / 'restore_cameras.py')
restore = importlib.util.module_from_spec(spec)
spec.loader.exec_module(restore)
CONFIG = json.loads((BUNDLE / 'camera_config.json').read_text())


class ExportTests(unittest.TestCase):
    def test_historical_controls_and_ranges(self):
        for role, camera in CONFIG['cameras'].items():
            raw = json.loads((BUNDLE / 'evidence' / f'{role}_before.json').read_text())
            actual = restore.parse_controls(raw['all_controls'])
            self.assertEqual(set(actual), set(camera['controls']))
            restore.validate_values(camera, actual)
            self.assertTrue(actual['white_balance_temperature']['inactive'])

    def test_final_targets_match_verified_records(self):
        for role, camera in CONFIG['cameras'].items():
            record = json.loads((BUNDLE / 'evidence' / f'{role}_final.json').read_text())
            for key, value in record['settings'].items():
                self.assertEqual(camera['controls'][key], value)
        self.assertEqual(CONFIG['cameras']['head']['controls']['exposure_time_absolute'], 200)
        self.assertEqual(CONFIG['cameras']['wrist']['controls']['auto_exposure'], 3)

    def test_automatic_values_can_drift_but_manual_values_cannot(self):
        for role, camera in CONFIG['cameras'].items():
            expected = camera['controls']
            actual = {k: {'value': v} for k, v in expected.items()}
            actual['white_balance_temperature']['value'] = 5000
            actual['exposure_time_absolute']['value'] = 80
            mismatches, automatic = restore.verify_controls(expected, actual)
            self.assertIn('white_balance_temperature', automatic)
            self.assertEqual('exposure_time_absolute' in mismatches, role == 'head')
            actual['auto_exposure']['value'] = 0
            self.assertIn('auto_exposure', restore.verify_controls(expected, actual)[0])

    def test_automatic_modes_restored_after_write_failure(self):
        calls = []
        def setter(device, name, value):
            calls.append((name, value))
            if name == 'brightness':
                raise RuntimeError('disconnected')
        with patch.object(restore, 'set_control', setter):
            with self.assertRaisesRegex(RuntimeError, 'disconnected'):
                restore.write_controls('fake', CONFIG['cameras']['wrist']['controls'])
        self.assertEqual(calls[-2:], [('white_balance_automatic', 1), ('auto_exposure', 3)])

    def test_missing_controls_fail_preflight(self):
        camera = CONFIG['cameras']['head']
        with self.assertRaisesRegex(ValueError, 'Unsupported control'):
            restore.validate_values(camera, {})

    def test_successful_write_order_preserves_final_modes(self):
        calls = []
        with patch.object(restore, 'set_control', lambda d, n, v: calls.append((n, v))):
            restore.write_controls('fake', CONFIG['cameras']['wrist']['controls'])
        self.assertEqual(calls[:2], [('auto_exposure', 1), ('white_balance_automatic', 0)])
        self.assertLess(calls.index(('exposure_time_absolute', 156)), calls.index(('auto_exposure', 3)))
        self.assertEqual(calls[-2:], [('white_balance_automatic', 1), ('auto_exposure', 3)])


if __name__ == '__main__':
    unittest.main(verbosity=2)
