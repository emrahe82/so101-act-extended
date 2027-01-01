"""Run in a dedicated terminal. Only this program starts real teleoperation."""

import socket
import sys

from .shadow_link import tap

WAIT, START, STOP = 0, 1, 2


def drive(follower, main, sock, command=None):
    sock.setblocking(False)
    original = follower.get_observation
    argv = sys.argv
    try:
        sys.argv = [
            argv[0],
            "--robot.type=so101_follower",
            "--robot.port=COM7",
            "--robot.id=follower_arm_gray",
            "--robot.use_degrees=true",
            "--teleop.type=so101_leader",
            "--teleop.port=COM9",
            "--teleop.id=leader_arm_red",
            "--teleop.use_degrees=true",
            "--display_data=false",
            "--fps=60",
        ]
        publish = tap(original, sock)

        def read(robot, *a, **kw):
            if command is not None and command.value == STOP:
                raise KeyboardInterrupt
            return publish(robot, *a, **kw)

        follower.get_observation = read
        main()
    finally:
        follower.get_observation = original
        sys.argv = argv


def run():
    if len(sys.argv) != 1:
        raise SystemExit("No arguments accepted. Physical teleoperation COM9 -> COM7.")
    from lerobot.robots.so_follower import SOFollower
    from lerobot.scripts.lerobot_teleoperate import main

    print(
        "PHYSICAL TELEOP COM9 -> COM7. Viewer exit does NOT stop the arm.\nKeep this terminal open. Park with mechanical support BEFORE Ctrl+C.\nDisconnect can release torque. No auto-park."
    )
    if input("Type START to begin physical teleoperation: ").strip() != "START":
        return
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        drive(SOFollower, main, sock)


if __name__ == "__main__":
    run()
