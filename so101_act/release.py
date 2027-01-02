"""Release COM7 follower torque only after mechanically supporting arm and payload."""

def release(bus):
    bus.connect()
    try:
        bus.disable_torque(num_retry=5)
    finally:
        bus.disconnect(disable_torque=False)


def main():
    import sys
    if sys.argv[1:]:
        raise SystemExit("After supporting the arm and payload: python -m so101_act.release")
    from lerobot.robots.so_follower import SOFollower, SO101FollowerConfig
    robot = SOFollower(SO101FollowerConfig(port="COM7", id="follower_arm_gray",
                                         use_degrees=True, cameras={}))
    try:
        release(robot.bus)
    except Exception:
        print("RELEASE UNCONFIRMED. Keep arm supported. Some motors may still have torque.", flush=True)
        raise
    print("COM7: disable_torque completed without driver errors. Verify physically before removing support.")


if __name__ == "__main__":
    main()
