"""One-way loopback telemetry. The robot side does not listen for commands."""

import math
import struct
import time

ADDRESS = ("127.0.0.1", 51471)
JOINTS = tuple(
    k + ".pos"
    for k in (
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    )
)
PACKET = struct.Struct("!B7d")


def tap(read, sock):
    def observe(robot, *args, **kwargs):
        start = time.perf_counter()
        obs = read(robot, *args, **kwargs)
        try:
            end = time.perf_counter()
            if end - start < 0.10 and robot.config.use_degrees:
                data = PACKET.pack(
                    0, (start + end) * 0.5, *(float(obs[k]) for k in JOINTS)
                )
                sock.sendto(data, ADDRESS)
        except Exception:  # noqa: BLE001, S110 - optional telemetry must never interrupt control
            pass
        return obs

    return observe


class Receiver:
    def __init__(self, sock):
        self.sock = sock
        sock.bind(ADDRESS)
        sock.setblocking(False)

    def latest(self):
        sample = None
        for _ in range(64):
            try:
                data, _ = self.sock.recvfrom(1024)
            except BlockingIOError:
                break
            if len(data) != PACKET.size:
                continue
            sim, stamp, *values = PACKET.unpack(data)
            if 0 <= time.perf_counter() - stamp < 0.12 and all(
                map(math.isfinite, values)
            ):
                sample = (stamp, values, sim)
        return sample


if __name__ == "__main__":
    import socket

    print("Synthetic encoder samples only. No hardware. Ctrl+C to stop.")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        try:
            while True:
                now = time.perf_counter()
                sender.sendto(
                    PACKET.pack(1, now, 15 * math.sin(now), -45, 40, 45, 0, 20), ADDRESS
                )
                time.sleep(1 / 60)
        except KeyboardInterrupt:
            pass
