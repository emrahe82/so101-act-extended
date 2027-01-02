from unittest import TestCase
from unittest.mock import Mock, call
from so101_act.release import release

class TestRelease(TestCase):
    def test_release_only(self):
        b=Mock()
        release(b)
        self.assertEqual(b.mock_calls, [call.connect(),call.disable_torque(num_retry=5),call.disconnect(disable_torque=False)])
    def test_failure(self):
        b=Mock()
        b.disable_torque.side_effect=ConnectionError()
        with self.assertRaises(ConnectionError):
            release(b)
        b.disconnect.assert_called_once_with(disable_torque=False)
    def test_busy(self):
        b=Mock()
        b.connect.side_effect=OSError()
        with self.assertRaises(OSError):
            release(b)
        b.disable_torque.assert_not_called()
