# Autopilot field report · 2 January 2027

[Back to README](../README.md) · [Watch the 11.8-second trial](auto/pick-place.mp4?raw=true)

## What happened on the table

The arm rises, reaches forward, then descends toward the tube. Around 4–5 seconds the fingers close near the cap. The arm lifts the tube, releases it over the bin at about 7.5 seconds and withdraws. The video retains the full picture at 1080p with audio removed.

This clip documents one successful attempt. The operator described unusually smooth motion and frequent misses across attempts. Neither a trial count nor synchronized command data for this clip is available. We cannot attribute the motion quality to FK, temporal ensembling or USB placement individually.

| Split | Episodes | Frames |
| --- | ---: | ---: |
| Training | 48 | 15,712 |
| Validation | 6 | 1,947 |
| Test | 6 | 1,784 |
| Total | 60 | 19,443 |

The three trimmed groups contributed 10, 20 and 30 episodes. Each episode has two camera streams. The rollout logs identify the checkpoint as `ACT_C_best_4K.zip`. The filename alone does not verify the optimizer step.

## Control path

The [logged runner](../so101_act/logged_rollout.py) uses the project's FK C loader and RGB adapter with LeRobot's synchronous rollout loop. It relies on LeRobot 0.7.1 internals, including scoped factory overrides. Two warm-up predictions are discarded before each run.

At a target of 30 Hz, the model receives the XIMEA scene, C270 wrist image and follower state with derived FK features. With `--chunk 50` the policy queues up to 50 actions per prediction. With `--temporal-ensemble 0.01` it predicts on each step and combines overlapping predictions for the current action. The two flags are mutually exclusive. The logged runner does not add the early prototype's STEP or LEAD restrictions. MuJoCo preview limits do not certify a physical trajectory.

## USB and camera timing

During a live run before rewiring, the logger recorded a camera fault after 82.1 ms of waiting. XIMEA frame age reached 200.1 ms while C270 age was 24.1 ms. The goal registers subsequently matched the requested hold. A separate earlier run stopped on a stale C270 frame. Identify the affected stream for each incident.

We moved XIMEA from the hub to a laptop USB-A port. The C270 shared the hub with the keyboard and mouse. Both tests below used real cameras, simulated motors, 20 seconds and temporal ensembling at 0.01.

| Measurement | Before · 17:24:30 | After · 17:55:51 |
| --- | ---: | ---: |
| Simulated sends | 575 | 600 |
| XIMEA age p95 | 25.29 ms | 26.11 ms |
| C270 age p95 | 52.92 ms | 47.98 ms |
| Absolute camera timestamp difference p95 | 39.55 ms | 34.36 ms |
| Maximum pair wait | 0.07 ms | 0.02 ms |
| Dropped log events | 0 | 0 |

The second loop ran at 29.97 Hz with 17 of 599 measured cycles above 33.3 ms. Mean work took 31.3 ms, leaving about 2 ms per cycle. Neither bench run reproduced the live timeout. XIMEA p95 age rose slightly. These two runs cannot isolate a hub fault or establish reliability under motor load. The wrist timestamp comes from the host, so the timestamp difference does not measure exposure synchronization.

## Camera faults and torque

The [camera adapter](../so101_act/rollout_rgb.py) accepts ages up to 100 ms for XIMEA and 150 ms for the wrist. It can wait up to 100 ms for fresh data and resets policy history after recovery. Missing frames, stream errors or ages above 200/250 ms respectively can terminate the wait earlier.

**Support the arm and payload before disconnecting or releasing torque.** Normal shutdown requests torque release. The live camera-read exception handler instead requests that torque remain enabled on disconnect, copies measured raw positions into goal registers and checks readback. Matching registers cannot verify a physical hold. If verification fails, previous goals may remain active. Other failures can follow different shutdown paths. The arm can fall when torque is lost.

The live configuration targets `follower_arm_gray` on COM7. The interactive session waits for `/start`. A timed segment can finish while the arm is still holding. The session ends with `/stop`. After a camera fault and process exit, the [release utility](../so101_act/release.py) targets that same port. Use it only with the arm and payload supported and the port identity verified.

## Reading the log

Each run writes under `local/rollout_logs/` with an event stream, summary and ZIP. Keep logs private when sharing the repository. They contain joint positions, checkpoint names and possible local paths in errors. The logger does not save camera images.

1. In `events.jsonl`, select a `run` through its `run_end` using monotonic `t_ms`. Session summaries include warm-up. Compare control-loop timing separately.
2. Inspect `pair`, `camera_fault` and the final error text. Initial ages can differ from the ages at timeout. Check for `hold_goal_matched` or `hold_unconfirmed`.
3. Compare `observe.positions`, `send.requested` and `send.positions`. These are measured state, requested action and returned target. The returned target does not verify motion.
4. Treat `predict_host` as nested within inference. A scheduler gap alone cannot identify a USB or CPU fault. The default 15% FPS warning filter changes console output only. Use `--fps-tolerance 0` for all warnings. The dropped counter tracks logger events.

For the next comparison, keep the checkpoint and tube poses fixed. Count approaches, successful lifts and placements separately. Record the direction of each miss before collecting corrective demonstrations in Episode Studio. Keep validation and test episodes unchanged.
