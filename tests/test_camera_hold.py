from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock
from so101_act.lerobot_rollout import guarded_scene

class TestHold(TestCase):
    def setUp(self):
        self.pos = dict(zip("abcdef", range(895,901)))
        self.bus = Mock(motors=self.pos)
        self.robot = SimpleNamespace(bus=self.bus, config=SimpleNamespace(disable_torque_on_disconnect=True))
        self.read = Mock(side_effect=RuntimeError("Wrist 202.3 ms"))

    def fault(self):
        with self.assertRaisesRegex(RuntimeError, "Wrist"):
            guarded_scene(self.robot, self.read, [])
        self.assertFalse(self.robot.config.disable_torque_on_disconnect)
        self.bus.disable_torque.assert_not_called()

    def test_timeout(self):
        self.bus.sync_read.side_effect = [self.pos,self.pos]
        self.fault()
        self.bus.sync_write.assert_called_once_with('Goal_Position', self.pos, normalize=False)

    def test_bus_error(self):
        self.bus.sync_read.side_effect = TimeoutError()
        self.fault()
        self.bus.sync_write.assert_not_called()

    def test_partial(self):
        self.bus.sync_read.return_value = {'a':1}
        self.fault()
        self.bus.sync_write.assert_not_called()

    def test_ok(self):
        pair = []
        self.assertEqual(guarded_scene(self.robot,lambda:(1,2,0),pair),1)
        self.assertEqual(pair,[1,2])
        self.assertTrue(self.robot.config.disable_torque_on_disconnect)
        self.bus.sync_write.assert_not_called()

    def test_native_disconnect(self):
        from lerobot.robots.so_follower import SOFollower
        from unittest.mock import PropertyMock, patch
        self.bus.sync_read.side_effect = [self.pos,self.pos]
        self.fault()
        robot = object.__new__(SOFollower)
        robot.bus = self.bus
        robot.config = self.robot.config
        robot.cameras = {}
        robot.id = 'mock'
        with patch.object(SOFollower, "is_connected", new_callable=PropertyMock, return_value=True):
            robot.disconnect()
        self.bus.disconnect.assert_called_once_with(False)
