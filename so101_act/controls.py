"""LeRobot keyboard control aliases. No pose commands, no deletion of saved episodes."""

import time

HELP = "Right / N / F = finish phase | Left / B / R = retry current episode | Esc / Q = stop"


def dispatch(key, events):
    key = key.lower()
    if key in ("left", "b", "r"):
        events["rerecord_episode"] = True
        print(
            "[RETRY] Current unsaved episode only. Reset the scene manually.",
            flush=True,
        )
    elif key in ("esc", "q"):
        events["stop_recording"] = True
        print("[STOP] LeRobot may save the current partial episode.", flush=True)
    elif key in ("right", "n", "f"):
        print("[NEXT] Ending current record/reset phase.", flush=True)
    else:
        return
    events["exit_early"] = True


def listener(*, reserved_keys=()):
    try:
        from lerobot.utils.keyboard_input import create_key_listener
    except ImportError:
        from pynput import keyboard

        def create_key_listener(callback, controls_help):
            def on_press(key):
                name = getattr(key, "char", None) or getattr(key, "name", "")
                if name:
                    callback(name)

            obj = keyboard.Listener(on_press=on_press)
            obj.start()
            return obj

    events = dict(exit_early=False, rerecord_episode=False, stop_recording=False)
    reserved = {k.lower() for k in reserved_keys}
    last = [0.0]

    def callback(name):
        if name.lower() in reserved:
            return
        t = time.monotonic()
        if name.lower() not in ("esc", "q") and t - last[0] < 0.4:
            return
        if name.lower() in ("right", "n", "f", "left", "b", "r", "q", "esc"):
            last[0] = t
            dispatch(name, events)

    print(HELP, flush=True)
    obj = create_key_listener(callback, controls_help=HELP)
    if obj is None:
        raise RuntimeError("Keyboard listener unavailable")
    return obj, events
