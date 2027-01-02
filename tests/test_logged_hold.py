from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock
from so101_act.logged_rollout import guarded_scene


class LoggedHold(TestCase):
    def test_readback(self):
        positions = dict(zip("abcdef", range(900, 906)))
        for matched in (True, False):
            with self.subTest(matched=matched):
                bus = Mock(motors=positions)
                bus.sync_read.side_effect = [positions, positions if matched else {}]
                robot = SimpleNamespace(bus=bus, config=SimpleNamespace(disable_torque_on_disconnect=True))
                log = Mock()
                with self.assertRaisesRegex(RuntimeError, "stale"):
                    guarded_scene(robot, Mock(side_effect=RuntimeError("stale")), [], log)
                self.assertFalse(robot.config.disable_torque_on_disconnect)
                bus.sync_write.assert_called_once_with("Goal_Position", positions, normalize=False)
                self.assertEqual(log.event.call_args.args[0],
                                 "hold_goal_matched" if matched else "hold_unconfirmed")
