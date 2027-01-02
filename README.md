# SO101 ACT Extended

**Can a robot grasp objects more reliably if it knows where its fingertips are?**

We study this question on an SO-101 arm that learns from human demonstrations. The first task is to pick up an object from a table and place it in a bin. A scene camera shows the workspace, a wrist camera captures the grasp, and six motor readings let us calculate the position of each fingertip relative to the robot base.

**Live teleoperation · FK C in Shadow Mode**

![FK C simulated gripper reaching toward the tube over the real XIMEA image](docs/shadow/fkc-reach.webp)

*The operator controls the black arm. The yellow arm shows a MuJoCo preview 1.56 seconds into a 3.33-second prediction. ACT sends no commands to the follower.*

We trained FK C on **two demonstrations** and used a third for validation. The best checkpoint reached **0.51321 validation L1 at step 3,200**. [See the training curves](#extended-act) or [compare the 3D path and simulation](#shadow-mode).

[Autopilot](#05--autopilot) · [Extended ACT training](#extended-act) · [Live attention](#attention) · [Vanilla ACT](#vanilla-act) · [Shadow Mode](#shadow-mode) · [Episode Studio](#episode-studio) · [Live FK results](#live-fk-results) · [Camera setup and rates](#cameras-and-frame-rates) · [Quick start](#quick-start) · [ACT and FK](#act-and-fk) · [System architecture](#architecture) · [Experiment design](#experiment) · [Code map](#code-map)

## ACT and FK

### Why use ACT?

**Action Chunking with Transformers (ACT)** learns to imitate an operator from recorded demonstrations. Each training example pairs camera images and measured follower joint positions with a sequence of upcoming joint targets. Given the current observation, ACT predicts several targets together. This short sequence is an *action chunk*.

Consider a grasp. The arm approaches the object, the fingers close and the wrist lifts. Closing too early or lifting too soon can spoil an otherwise accurate approach. We chose ACT because it can learn the timing of these movements from demonstrations and use multiple camera views. In our early trials, the arm could reach the object but struggled to grasp it consistently. That led us to ask how the model represents the position of the gripper.

### What does “Extended” mean?

We use the geometry of the arm to convert joint readings into fingertip positions. The experiment asks whether giving ACT these coordinates explicitly helps it learn to grasp.

| Input | What it tells the model |
| --- | --- |
| XIMEA scene image | Where the object, arm and target bin are relative to one another |
| C270 wrist image | How the fingers line up with the object at close range |
| Six encoder readings | Joint configuration and gripper opening |
| XYZ coordinates from FK | Seven points in the robot base frame, including both fingertips |

Forward kinematics (FK) turns the same encoder readings into 21 coordinate tokens. The [two-demo experiment](#extended-act) tests how the model uses these features. Grasp success remains unmeasured.

**Why use the robot base frame?** If the camera shifts a few centimeters while the arm stays still, the fingertips move in the image but their base-frame coordinates stay the same. The policy still sees a different image, so we check camera alignment separately.

## Quick start

Run these commands from the project root with Python 3.10 or later. The checks run without a robot connected.

```cmd
python -m pip install -e ".[fk]"
python -m unittest discover -s tests
```

### Inspect a LeRobot recording

Place a recording at `local/episode.zip` or substitute your own path.

```cmd
python -m so101_act "local\episode.zip"
```

The tool reads Parquet data directly from the ZIP archive. It checks episode and frame counts, frame order, and whether each state and action contains six finite values. When D50 sidecar logs are present, it compares states and actions frame by frame. `d50_checked: false` means no sidecar logs were found. `video_files` counts MP4 files. Video content and physical camera synchronization require separate checks.

### Compute calibrated fingertip positions

Copy `calibration.json` and `skeleton.xml` from a D50 One profile into `local/settings/`. Pass the motor readings from one observation and the measured fingertip offsets to the function below.

```python
from so101_act.kinematics import RobotFK

fk = RobotFK("local/settings")

def jaw_features(state, offsets_m):
    points = fk.tips(state, offsets_m)
    return points["gripper"], points["moving_jaw_so101_v1"]
```

- Use the motor names from the profile as `state` keys, such as `shoulder_pan.pos` and `gripper.pos`. Supply values in the recorded units. The profile handles conversion.
- `fk.poses(state)` returns each body's origin and orientation. The fingertip contact point can lie some distance from that origin.
- In `offsets_m`, provide a three-component offset for each of `gripper` and `moving_jaw_so101_v1`, measured in its own body frame. Both offsets and output positions are in meters.

**Do not send the virtual angle corrections used by FK to the motors.**

## Cameras and frame rates

The scene and wrist cameras run on separate clocks. The scene camera supplies the same RAW8 format to two processing paths. Calibration keeps full pixel coordinates for marker detection. The policy input path reduces the image to 640 × 480 RGB. The wrist camera looks directly at the grasp and runs in its own DirectShow reader thread on Windows.

| Camera | Input to the host | Rate and role |
| --- | --- | --- |
| XIMEA MC031CG-SY-UB | xiAPI over USB, 2048 × 1536 BGGR Bayer RAW8, one byte per pixel | Target about 45 FPS for the scene and optical measurements |
| Logitech C270 | OpenCV DirectShow, 640 × 480 BGR after decoding | Request 30 FPS for the wrist view |

The XIMEA uses a hardware crop at (8, 4) on a 2064 × 1544 sensor. The driver requests 10 ms exposure, gain 10, an initial 1152 Mbit/s bandwidth limit and recent-frame delivery. It reads the frame ID and camera timestamp and records host arrival time separately. The crop, Bayer pattern and intrinsics belong to this setup. Check them before switching cameras or changing the lens.

```mermaid
flowchart TD
    X["XIMEA RAW8"] --> G["Full-resolution grayscale"]
    G --> A["ArUco table corners"]
    G --> L["Brightness 0.90 and gamma 2.40"]
    L --> C["Cuco face corners and D50 pose"]
    X --> B["Combine each 2 × 2 Bayer cell"]
    B --> R["Resize and apply RGB lookup table"]
    W["C270 DirectShow"] --> H["Latest BGR frame"]
    H --> J["Convert BGR to RGB"]
    R --> P["Dual-camera preflight"]
    J --> P
```

The color path averages the two green samples in each Bayer cell, keeps red and blue, then resizes the 1024 × 768 image. The default lookup table uses unit RGB gains, brightness 0.90 and gamma 1.55. The recorder estimates RGB gains from the startup preview and locks them for the session. RGB gains do not affect the Cuco grayscale lookup table.

### What we measured

| Dual-camera run | XIMEA device FPS | Scene host Hz | Wrist host Hz |
| --- | ---: | ---: | ---: |
| Earlier prototype, first run | 44.70 | 44.33 | 29.88 |
| Earlier prototype, second run | 44.70 | 41.19 | 30.00 |
| Integrated preflight, 10 s, 2026-12-31 | 10.28 | 10.28 | 29.94 |

**The integrated run fell short of the 45 FPS scene target.** The XIMEA device reported a median frame period of 97.315 ms with zero gaps in frame IDs. The host kept pace with that stream. The wrist frame age was 14.28 ms at the median and 32.84 ms at the 95th percentile.

In a subsequent 10-second run, tuning accepted 1152 Mbit/s on the first attempt. Both tuned and fixed runs measured 44.70 device FPS with zero frame ID gaps. Wrist rates were 29.83 and 30.03 Hz respectively.

The earlier prototype measured the device rate during bandwidth tuning. The 10.28 FPS run used a fixed 1152 Mbit/s limit before tuning was restored. The cause of the lower rate remains open. Check the device rate before collecting demonstrations. At 10.28 FPS, a 30 Hz recorder cannot receive a new scene frame on every tick.

In a separate prototype run, Cuco processed about 45 frames per second while the viewer refreshed at about 14 Hz. Full-frame calibration runs a different workload.

The recorder targets 30 Hz. A faster scene stream allows newer frames to be selected at each recording tick. Host timestamps do not establish exposure synchronization. The wrist reader keeps only its latest frame. The reported wrist age measures time since the host read completed and excludes sensor and driver latency.

### Camera checks and calibration

For a fresh Python environment, install the calibration dependencies with `python -m pip install -e ".[calibration]"`. In an existing LeRobot environment with NumPy, PyArrow, SciPy, MuJoCo and GUI-enabled OpenCV with ArUco already installed, use `python -m pip install -e . --no-deps` to preserve those versions. Live XIMEA access also requires the vendor driver and Python xiAPI bindings.

```cmd
python -m so101_act.calibration --self-test
python -m so101_act.cameras --wrist 0 --seconds 10
python -m so101_act.calibration --preview
```

The driver disables xiAPI automatic bandwidth calculation (ABC) before opening the camera. The application measures 50 RAW8 frames per trial, skips the first five and adjusts the bandwidth limit toward 45 FPS (1010–1350 Mbit/s). Each trial prints requested and actual limits, frame ID gaps and timing. Acquisition restarts after each trial. If none of three trials reaches 40–50 FPS, startup stops. This applies to preview and calibration too.

The timed preflight starts after tuning. Check `device_rate_in_range` again after the restart. For a camera-only comparison, append `--fixed` to the dual-camera command to bypass tuning and request 1152 Mbit/s. ABC stays disabled in both modes.

The self-test runs offline. The second command checks both streams and reports device FPS, frame ID gaps, host rates and wrist age percentiles. The third opens the XIMEA marker preview. Press **Q** to close it. None of these commands starts teleoperation. Both live commands accept `--serial` to select a specific XIMEA device.

### D50 Studio camera preview

![D50 Studio showing four ArUco table markers in cyan and two visible Cuco faces on the moving jaw in green](docs/d50-camera-preview.webp)

The preview detected all four table markers and Cuco faces 1 and 4 in this frame. Cyan outlines in the sidebar identify the faces currently visible. The counters track **saved observations**. Preview mode saves no poses, so all eleven rows still show 0/3 and the coverage warning is expected.

The Windows run passed all 10 offline tests and the calibration self-test. The self-test deliberately creates a face with only two observations to exercise the warning. Neither check changes the active calibration.

### Capture a new session

**Capture a new calibration only when needed.** The following command starts physical LeRobot teleoperation. It uses the existing LeRobot IDs `leader_arm_red` and `follower_arm_gray`. Check the arm identities and ports before starting.

```cmd
python -m so101_act.calibration --teleop --leader COM9 --follower COM7
```

Every run starts at zero in a new folder under `local/sessions/`. Hold the arm still and press **S** when ready. Press **Q** to finish. Red rows show faces below three observations. Those faces retain nominal CAD geometry. Amber indicates 3–9 observations. ArUco visibility does not block D50 capture. The session folder holds the RAW8 arrays, shot records and Turkish HTML report. The ZIP includes measurements and fit results but omits raw arrays.

### Fit a candidate profile offline

Use a completed session ZIP containing `candidate.json` and a compatible local SO-101 MuJoCo skeleton. Substitute the actual input paths and choose a new output folder.

```cmd
python -m so101_act.calibration.solve "local/sessions/SESSION.zip" "local/settings/skeleton.xml" "local/candidate"
```

The solver estimates the layout of four 50 mm ArUco markers (DICT_4X4_50, IDs 0–3) with ID 0 as the origin. All four must appear across the selected views. The robot fit needs at least 12 paired poses with at least three markers each, encoder age within 120 ms, table reprojection RMS below 1.5 px and maximum corner error below 4 px. Include varied arm orientations. The mapping assumes five joint readings in degrees and a 0–100 gripper reading mapped to −10° through 100° before scale correction.

Review `D50_jaw_results.json` for range flags and four-fold FK errors before selecting the candidate. Table and D50 geometry stay fixed across folds. These errors measure agreement with optical estimates. The solver writes `calibration.json` and `skeleton.xml` to the new folder for `RobotFK`. Existing profiles stay untouched.

<a id="architecture"></a>
## System architecture

Run FK Validation before recording if desired. Episode Studio prepares the training set locally. Bring the trained checkpoint back from Colab to inspect predictions on the robot.

```mermaid
flowchart TD
    C["01 · Calibration"] --> P[("Calibration profile")]
    P --> V["02 · FK Validation"]
    P --> D["03 · Data Collection"]
    V -.->|Optional approval| D
    D --> E["Episode Studio · Review and trim"]
    E --> T["Colab · Vanilla or FK Extended ACT"]
    T --> B["FK C · evaluate every 200 steps"]
    B --> M[("Best checkpoint and processors")]
    T -->|Vanilla export| S
    M --> S["04 · Shadow Mode"]
    P --> S
    H["Leader"] --> F["Follower"]
    F -->|Encoder readings| S
    Cams["Scene and wrist RGB"] --> S
    S --> G["MuJoCo simulation and live Ghost Overlay"]
    S --> A["3D command path and camera attention"]
```

### 01 · Calibration

The XIMEA camera observes fixed ArUco markers on the table and a D50 dodecahedron mounted on the moving jaw. Eleven of its twelve faces carry Cuco markers. ArUco provides a reference for the camera pose relative to the table. Cuco provides the D50 pose relative to the camera.

```mermaid
flowchart TD
    X["XIMEA RAW8"] --> AR["ArUco corners"]
    X --> CU["Grayscale · Gamma 2.4"]
    CU --> G["Cuco face geometry"]
    G --> O["Optical D50 pose via PnP"]
    AR --> T["Camera pose relative to table"]
    I["Camera intrinsics"] --> T
    I --> O
    T --> W["D50 pose in table frame"]
    O --> W
    E["Follower encoder readings"] --> F["MuJoCo FK"]
    F --> B["Fit 17 parameters"]
    W --> B
    B --> CV["Validate on held-out poses"]
    CV --> P[("Calibration profile")]
```

The fit uses 17 parameters. Six describe the base-to-table transform, six describe the moving-jaw-to-D50 mount, four correct joint zero offsets and one scales the gripper reading. The D50 face geometry can also be estimated independently. That step accepts captures even when the ArUco markers are out of view.

### 02 · FK Validation

At startup, check whether the camera mount has shifted and whether FK still agrees with the optical measurement. This is especially useful when reusing a calibration from an earlier session.

![FK validation workflow from ArUco alignment through pose comparison and operator approval](docs/fk-validation.png)

[Editable Mermaid source](docs/fk-validation.mmd)

Camera alignment assumes the table markers stay fixed relative to the robot base. If a marker moves, its apparent shift can be mistaken for camera motion. The FK–Cuco difference measures agreement between two estimates. It cannot establish absolute physical accuracy on its own.

#### Live FK results

**Camera alignment.** The camera-only check detected all four table markers and locked after 10 stable views. The ArUco corner reprojection RMS was **0.380 px**. The subsequent teleoperation session estimated its own alignment at **0.355 px RMS**.

![Four ArUco markers outlined in cyan with 10 stable views and a 0.380 px alignment RMS](docs/validation/alignment.webp)

**Three still poses during teleoperation.** The green square tracks the predicted D50 center. In the enlarged 384 × 384 crop, cyan outlines show detected Cuco corners and yellow outlines show the MuJoCo FK projection. Click a pose to inspect the original screenshot.

| Pose | Cuco face IDs | Position difference | Rotation difference | Cuco reprojection RMS |
| --- | --- | ---: | ---: | ---: |
| [A](docs/validation/pose-a.webp) | 1, 4, 6 | 5.3 mm | 2.45° | 1.45 px |
| [B](docs/validation/pose-b.webp) | 2, 4 | 13.3 mm | 2.73° | 1.38 px |
| [C](docs/validation/pose-c.webp) | 4, 6, 10 | 3.2 mm | 4.70° | 2.26 px |

![Pose A with three visible Cuco faces and a 5.3 mm FK difference](docs/validation/pose-a.webp)

Pose B has the lowest reprojection error and the largest position difference of these three examples. Reprojection measures how well the optical pose fits the image. The millimeter value measures how closely FK and the optical estimate agree on the D50 center.

| B · Arm extended to the right | C · Gripper near the front of the table |
| --- | --- |
| ![Pose B with two visible faces and a 13.3 mm position difference](docs/validation/pose-b.webp) | ![Pose C with three visible faces and a 3.2 mm position difference](docs/validation/pose-c.webp) |

At the time of screenshot C, **2,364 of 2,584 processed frames (91.5%)** had a valid paired measurement. This running counter includes motion. The three rows above are individual still frames. Use the session report for aggregate errors and the final valid-frame fraction.

#### Run the optional check

The default local profile lives in `local/d50_one/`. Keep calibration data out of Git. The offline replay requires the original D50 One `validation.json` and `check_roi.npz` alongside `calibration.json` and `skeleton.xml`. Live modes only require the latter two files and accept a new candidate profile via `--settings local/candidate`.

```cmd
python -m so101_act.validation --replay
python -m so101_act.validation --align
```

Replay uses recorded Cuco corners and the stored camera pose for each observation. On the 100 reference poses, all corners fit inside the predicted 384 × 384 ROI and all 100 optical solves succeeded. FK and the re-solved optical estimates differed by 5.67 mm RMS and 1.92° RMS. These are in-sample checks. A separate RAW8 crop tests actual decoding.

The camera-only check estimates the table pose from at least three common ArUco IDs in ten consecutive frames. Each frame must pass the table reprojection checks. Corners must stay within 3 px of their median. Press **Q** after lock. The reference applies only to that session.

**Physical teleoperation** starts automatically when the startup alignment locks in the following mode. Confirm the leader and follower ports and existing LeRobot identities first. The viewer uses the same arm IDs as calibration. No autonomous pose sequence runs.

```cmd
python -m so101_act.validation --teleop --leader COM9 --follower COM7
```

Move the leader through representative task poses. The green box follows the projected D50 center. The enlarged crop overlays measured Cuco corners in cyan and MuJoCo FK predictions in yellow. The XYZ difference is FK minus optical in camera axes. Hold still for at least 0.35 s and press **S** to mark a pose. The viewer requires two readable faces and a reprojection RMS at or below 5 px. The 60 s startup timeout includes camera tuning and alignment.

Press **Q** to end the session. Review `report.json` under `local/validation/` for all frames, still frames and marked poses separately. Frame counts refer to processed frames after follower telemetry begins. Motion and camera latency can increase the discrepancy. The decision prompt records your choice locally. It never changes calibration, starts a new run or launches another application.

### 03 · Data Collection

The operator moves the leader arm. The recorder stores the commanded targets separately from the follower's measured joint positions. Continuous Cuco detection, FK computation and MuJoCo rendering stay outside the recording loop to keep it lightweight.

```mermaid
flowchart TD
    X["XIMEA RAW8 · Target 45 FPS"] --> RGB["Block RGB, initial white balance and LUT"]
    RGB --> ENV["Scene · 640 × 480"]
    W["C270 · Target 30 FPS"] --> WR["Wrist · 640 × 480"]
    L["Leader arm"] --> A["Joint targets"]
    A --> F["Follower arm"]
    F --> Q["Measured joint positions"]
    ENV --> R["LeRobot · Record at 30 Hz"]
    WR --> R
    Q --> R
    A --> R
    R --> UI["Preview and episode controls"]
    R --> Z[("Raw dataset")]
    P["Timestamps and profile snapshot"] --> Z
    Z --> V["Check integrity and export ZIP"]
```

Saving a copy of the calibration profile with each recording lets us derive different FK features from the same demonstrations. Review proposed trim points before removing initial alignment movements and idle time.

#### Three pick-and-place demonstrations

https://github.com/user-attachments/assets/bb79fd2b-d665-4c0d-9519-a5b7c8a8f5be

*Three teleoperated pick-and-place demonstrations · Scene camera on the left, wrist camera on the right · 51.1 s*


[**Watch all three episodes with side-by-side camera views** · MP4 · 51.1 s](docs/collection/SO101-3-Episode.mp4?raw=true)

The operator used the leader arm to pick up a tube and place it in a clear bin. The left view shows the approach and transport across the table. The wrist view on the right shows the fingers closing around the tube. The video pairs the two views by dataset frame index and includes the initial pauses.

**Before recording** · With the motors off, the preview showed 44.70 FPS from the XIMEA and 29.9 FPS from the C270. The operator checked framing and white balance before pressing Enter.

![Camera preview with the tube and clear bin on the left and the open gripper on the right](docs/collection/preflight.webp)

**During recording** · The preview below shows frame 264 of the first episode. Click the image to open the full recording. The live display counts episodes from 1, while the dataset and video start at 0.

[![First demonstration with the gripper around the tube, seen from the scene and wrist cameras](docs/collection/recording.webp)](docs/collection/SO101-3-Episode.mp4?raw=true)

| Episode ID | Video start | Frames | Motor rate | Scene repeats | Wrist repeats |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 00:00.00 | 554 | 29.97 Hz | 0 | 6 |
| 1 | 00:18.47 | 505 | 29.98 Hz | 0 | 15 |
| 2 | 00:35.30 | 474 | 29.98 Hz | 0 | 3 |

Both 640 × 480 H.264 streams decoded to **1,533 frames each** at 30 FPS. All 1,533 state and action pairs matched the corresponding timestamp logs. A repeat means the recorder reused the previous camera frame at the next tick. This happened 24 times for the wrist camera and never for the scene camera. The checks verify frame counts and record consistency. They do not measure exposure synchronization.

#### Record a demonstration

Use the Windows LeRobot environment with the existing XIMEA driver, C270 and SO-101 configuration. The adapter expects the LeRobot recorder with streaming H.264 support and the six standard SO-101 joint names. The default profile is `local/d50_one`. Run this camera-only preflight first.

```cmd
python -m so101_act.collect --preflight --wrist 0
```

Check the scene and wrist views and press **Q** to exit. The scene reader verifies 40–50 FPS after tuning. The preview estimates RGB gains from unsaturated pixels. Use `--no-awb` for unit gains. The recorder waits for fresh frames and a wrist rate of at least 25 Hz.

Choose one of the following recording commands. Check the ports first. Defaults are COM9 for the leader and COM7 for the follower.

**Direct recording** opens the dual-camera preview. Press **Enter** when ready to start physical teleoperation and recording. **Q** cancels before startup.

```cmd
python -m so101_act.collect --record --episodes 1 --wrist 0
```

**Optional FK validation** starts physical teleoperation as soon as the ArUco alignment locks, before the recording preview. Mark at least one still pose with **S** and end validation with **Q**. At the terminal, **A** accepts the report and opens the recording preview, **R** repeats validation, and any other response cancels recording. Press **Enter** in the ready preview to begin recording. The camera reopens between stages. Leave the mount and table markers in place.

```cmd
python -m so101_act.collect --record --validate --episodes 1 --wrist 0
```

| During recording | Action |
| --- | --- |
| N / Right | Finish the recording or reset phase early |
| R / Left | Request a retry of the unsaved episode. Reset the scene manually |
| Q / Escape | Stop LeRobot. It may save the partial episode |

Closing the recording preview only hides the window. Use the stop key to end the session. Defaults are 20 seconds per episode and 15 seconds for reset. Override them with `--duration` and `--reset`. Each run creates a new folder under `local/datasets/` without Hub uploads.

The adapter reads follower positions during the native motor read. It saves the two latest RGB frames, timestamps and actions, and checks the recorded state against the motor read. Per-episode summaries report observed motor rate and repeated camera frames. The recorder copies the profile and any accepted FK report into `d50/settings/`. No live FK, Cuco or trimming runs during recording.

After shutdown, the exporter decodes both videos, checks frame counts and dimensions, and compares Parquet states and actions with the timestamp logs. It publishes the local ZIP only after validation. To retry export from an existing folder, use `python -m so101_act.collect --pack "local/datasets/SESSION"` with the actual session path.

#### Episode Studio

Review a demonstration before it reaches ACT. Episode Studio lines up the scene and wrist videos with the six motor commands, measured joint positions and the 3D FK trajectory in the robot base frame. It runs locally with the motors and cameras disconnected.

![Episode Studio showing trim controls on the left, both cameras and the 3D FK path in the middle, and six motor traces on the right](docs/collection/episode-studio.webp)

*Three episodes reviewed, 1,126 frames selected. Episode 2 keeps frames 67–431 inclusive, or 365 frames (12.17 seconds at 30 Hz).*

Run these commands from the repository root in the activated Python environment.

```shell
python -m pip install -e ".[fk]" imageio-ffmpeg
python episode_studio.py
```

The browser opens a local recording picker. Keep the terminal open and press **Ctrl+C** to stop the server. Studio reads unpacked 30 Hz dual-camera recordings from `local/datasets/` and uses each session’s own `d50/settings/` calibration. Use `python episode_studio.py --parent "path/to/session"` to open another recording folder. Preview and export use FFmpeg from the system path or the executable supplied by `imageio-ffmpeg`.

1. **Inspect the motion.** Click a motor trace to seek, then step through individual frames. Pink bands mark calibrated joint angles outside the MuJoCo model range. A band alone does not establish a hardware limit violation.
2. **Trim or exclude.** Press **I** at the first frame and **O** at the last. Loop the selection to check both boundaries. Pink dots trace discarded motion. Excluding an episode makes its entire trajectory dotted and keeps it out of the export. Mark an untrimmed episode as reviewed if it needs no edits.
3. **Save the selection.** Choose **Seçimleri kaydet** to write all decisions to `studio/trim.json` inside the recording folder. The previous plan is backed up as `studio/trim.previous.json`. Each new session opens with full ranges. Choose **Seçimleri yükle** to restore saved decisions before editing or exporting.
4. **Build the training dataset.** Choose **Eğitim klasörü oluştur** to create a timestamped folder under `local/datasets/training/` for the default layout. Studio keeps every non-excluded episode, including unreviewed ones. Check the review counter first.

| Episode button | Meaning |
| --- | --- |
| Gray circle | Awaiting review |
| Amber with a dot | Unsaved edit |
| Green check | Reviewed and saved |
| Red cross | Excluded and saved |

The export trims both camera streams, reindexes frames and episodes, recalculates statistics and retains D50 settings, selected logs and the source selection plan. The original recordings remain intact. Use the exported LeRobot v3 directory for training. The optional CSV contains motor and FK data for analysis only.

<a id="vanilla-act"></a>
### Vanilla ACT training in Colab

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/emrahe82/so101-act-extended/blob/main/notebooks/SO101_Vanilla_ACT_Colab_v1_1.ipynb)

[View the notebook on GitHub](notebooks/SO101_Vanilla_ACT_Colab_v1_1.ipynb) · Turkish instructions · LeRobot 0.7.1

1. Zip one Episode Studio training export with `meta/info.json`, `data/` and `videos/`. A saved trim plan alone does not contain the training data.
2. Select a GPU runtime. Leave `DATA_PATH` empty to upload the ZIP. Start with `STEPS = 2` and `BATCH = 2` to test both video streams, training, checkpoint loading and offline inference.
3. For a longer run, change `STEPS` and rerun training and the remaining cells. The notebook uses LeRobot's `lerobot-train` and plots total loss, L1 and KL. Set `DOWNLOAD = True` in the final cell to download the inference ZIP. Keep the full checkpoints separately to resume training.

The first pipeline check read **3 episodes and 1,140 frames**. This verifies the data and inference path. Grasp success on unseen episodes remains unmeasured.

<a id="extended-act"></a>
## Extended ACT training in Colab

The FK C run used **1,140 frames from three demonstrations**. We held out the last demonstration as a complete sequence. Training started once with seed 1000. The earlier Vanilla run used all three demonstrations for training.

| Split | Episode IDs | Frames | Role |
| --- | --- | ---: | --- |
| Train | 0, 1 | 768 | Fit the policy and compute state and action normalization |
| Validation | 2 | 372 | Select the checkpoint on unseen frames |

Each observation has up to 100 action targets from its own episode. The evaluator ignores padding at the end. The 372 validation frames yield 32,250 valid frame–target pairs because prediction windows overlap.

[Open in Colab](https://colab.research.google.com/github/emrahe82/so101-act-extended/blob/main/notebooks/SO101_ACT_2Train_1Val_Colab.ipynb) · [Training notebook](notebooks/SO101_ACT_2Train_1Val_Colab.ipynb) · [Motor and FK analysis](notebooks/SO101_ACT_C_Motor_Attention.ipynb)

1. Select a GPU runtime and upload the three-episode training ZIP exported by Episode Studio. Include the recorded calibration profile and both camera streams.
2. Choose `VARIANT = 'C'` to reproduce the run below. The notebook uses LeRobot 0.7.1 ACTPolicy with a custom training loop. Episodes 0 and 1 supply 768 training frames. Episode 2 supplies 372 validation frames. The split stays fixed throughout one run.
3. Train for 4,000 steps with batch size 8. Every 200 steps the notebook evaluates action predictions with the latent vector set to zero. The lowest normalized validation L1 wins. Download `ACT_C_best.zip` for Shadow Mode and keep `ACT_C_last.zip` for comparison.

### Where the extra tokens go

The model keeps the original six-value motor token. FK computes XYZ at the shoulder lift, elbow, wrist flex, wrist roll, gripper hinge and two fingertip references. The fingertips use collision sphere centers in the Menagerie model, so their coordinates estimate where the fingers are without measuring contact.

Each coordinate gets a sinusoidal encoding in millimeters and learned point and axis identifiers. Variant C carries the coordinate signal in token content. Variant B puts it in the positional embedding. With two 300-token camera views, one motor token, one latent token and 21 FK tokens, the encoder receives **623 tokens**. ACT still predicts 100 sets of six motor references at 30 Hz.

### Two training episodes and one validation episode

| Checkpoint | Step | Train probe L1 | Validation L1 | Joint MAE | Gripper MAE (0–100) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Best | 3,200 | 0.10753 | **0.51321** | 12.07° | 8.36 |
| Last | 4,000 | 0.09834 | 0.52168 | 12.18° | 8.49 |

![FK C training and validation curves with the selected checkpoint at step 3200](docs/shadow/fk-c-validation.webp)

**How to read the curves.** Train probe and validation L1 use the same inference procedure on a fixed training subset and the held-out episode. Both average absolute errors over six normalized outputs. The center panel tracks the CVAE objective, which combines reconstruction error and a weighted KL penalty. The right panel converts errors for the five arm joints back to degrees. Gripper error uses the 0–100 opening scale.

Validation L1 fell from 0.6880 at step 200 to 0.5307 at step 1,200. Later gains were smaller. From step 3,200 to 4,000 the training probe improved while validation L1 rose by 0.00847. We kept **ACT_C_best.zip** for Shadow Mode. This episode guided selection, leaving no independent test episode.

<a id="shadow-mode"></a>
## 04 · Live teleoperation with FK C

The leader drives the physical follower. Shadow reads both cameras and the follower encoders. Press **G** to switch between a simulation of the next 3.33 seconds and the 100 motor references plotted in 3D. Press **A** to inspect the camera features receiving attention.

### Two views of the approach

![FK C reference path rising above the starting point and descending toward the table](docs/shadow/fkc-arc.webp)

*Pose 1 · The measured D50 center is at (202.8, 44.2, 94.3) mm, the same readout as in the opening overlay. The purple curve rises to Z = 236.8 mm at 1 s and descends to 80.9 mm at 3.3 s. The orange first reference is 88.6 mm from the green measured point.*

![FK C command path bending near the bottom with the measured trail in green](docs/shadow/fkc-turn.webp)

*Pose 2 · With the follower closer to the tube, the predicted D50 height falls to 70.1 mm at 2 s and rises to 112.1 mm at 3.3 s. The first reference is 103.2 mm from the measured point.*

![Fading yellow MuJoCo gripper near the tube over the XIMEA camera view](docs/shadow/fkc-close.webp)

*Pose 2 in Ghost Overlay · Both views report (272.6, 111.8, 101.8) mm. At 2.61 s the simulated gripper appears near the tube at 28% opacity. The screenshots were captured separately.*

**Path smoothness.** The first arc looks more continuous than the [earlier Vanilla example](docs/shadow/live.webp). The second still shows small bends near the bottom. The curve connects FK samples from motor references. To test smoothness, compare both models on identical inputs at 30 Hz and measure changes in velocity and acceleration separately for the raw commands and the simulated motion. These screenshots alone cannot establish a reduction in jerk or isolate the effect of FK.

<details>
<summary>Earlier Vanilla ACT run · three training demonstrations</summary>

With the tube on the table, the simulated arm appeared to reach toward it. When the operator held the tube in the gripper, the preview moved toward the bin.

![Live Ghost Overlay with the tube on the table and the simulated yellow arm approaching it](docs/shadow/ghost-approach.webp)

*Approach preview, 0.61 seconds into the simulated motion.*

After the operator released the tube into the bin, the preview appeared to move back toward the starting pose.

![Tube in the bin with the simulated arm moving away from the physical gripper](docs/shadow/ghost-reset.webp)

*Return preview, 0.70 seconds into a separate prediction.*

These are qualitative observations from a human-operated session. The tube and bin appear in the camera images but have no simulated contact geometry. We have yet to measure autonomous grasp success or generalization to new scenes.

</details>

### How the preview works

1. Hold the follower still for 250 ms. ACT uses the scene image, wrist image and six encoder readings to produce 100 joint references at 30 Hz.
2. MuJoCo starts at the calibrated joint positions with zero initial velocity. It applies each reference in sequence and integrates the motion over 3.33 seconds.
3. The yellow arm fades from 82% to 13% opacity, holds the last pose for 300 ms and repeats the same prediction. Moving a joint by more than 1° or the gripper by more than 2 LeRobot units clears the preview. Press **Space** for a fresh prediction if only the scene changed.

[Watch two offline replay cycles (MP4)](docs/shadow/ghost-replay.mp4?raw=true) · This example uses a recorded frame and the simplified model. The live screenshots above use the Menagerie model.

### Why keep the 3D view?

Press **G** to inspect the reference sequence. The purple line connects the FK positions of the commanded angles. A servo can receive its next reference before reaching the previous one. Ghost Overlay shows how the simulated arm responds over time, while this view lets us inspect the commands themselves.

The dotted line measures the gap to the first reference. A gap can exist even when every reference falls inside the joint limits. The input and encoder timestamps can also differ. In the first example the display reports 159 ms and 11 ms respectively.

| Display | How to read it |
| --- | --- |
| Green point and trail | Current position and recent motion from measured joints |
| Orange 0 | First absolute motor target converted to XYZ |
| Purple path | Predicted targets in the robot base frame |
| Live to ACT[0] | Straight-line distance in mm between the displayed points |
| Model limits | Number of predicted poses outside at least one MuJoCo joint range |

FK C uses the seven FK points as model inputs. Both Vanilla and FK C use FK for visualization. The D50 center is attached to the moving jaw. It is distinct from the fingertip contact point. ArUco markers align the display with the scene camera at startup.

### Run Shadow Mode on Windows

Use a configured LeRobot environment and a calibrated profile in `local/d50_one/`. Replace the example filename with the downloaded checkpoint ZIP. First check rendering without connecting hardware.

```cmd
conda activate lerobot
cd /d C:\so101-act-extended
set "ACT=%USERPROFILE%\Downloads\ACT_C_best.zip"
python -m so101_act.shadow --check --model "%ACT%"
start local\shadow\preview.png
```

*Earlier Vanilla rendering example with synthetic inputs.*

![Offline CUDA and Menagerie render check with two black synthetic camera inputs](docs/shadow/offline.webp)

Black images are expected in this test. To replay a recorded frame, append `--dataset "path_to_export" --episode 0 --frame 100` to the check command.

For live use, keep three or four table markers visible during preview. The example uses leader COM9 and follower COM7. Verify both assignments first.

```cmd
python -m so101_act.shadow --teleop --model "%ACT%" --wrist 0
```

**Enter starts physical teleoperation.** Park the arm on a stable support before pressing **Q**, then **Y** to disconnect. Torque can release. Closing the display with **X** leaves teleoperation running. If the display is gone, support the arm before pressing **Ctrl+C** in the original terminal.

Press **G** to switch between Ghost Overlay and the 3D view. In 3D, press **M** for model or skeleton, **D** for D50 center or gripper origin and **R** to restore the camera view. Drag to orbit and scroll to zoom. See the [Shadow Mode guide](docs/shadow-mode.md) for model paths, camera recovery and observer-only mode.

### Check the simulation against recorded motion

Run `python -m so101_act.replay_dynamics --dataset "PATH_TO_RAW_RECORDING"` with the local Menagerie scene. This offline check replays recorded motor references and compares the simulated motion with measured joints. It writes a [report and per-episode CSV files](docs/dynamics-replay.md) under `local/dynamics/`. It requires no robot, cameras or ACT checkpoint.

<a id="attention"></a>
### Shadow v8 · Live attention with FK C

![FK C attention while approaching the tube, with the strongest wrist response on the finger](docs/shadow/fkc-attention.webp)

*At this pose the wrist map highlights the finger. The FK group receives 2.816% across 21 tokens (0.84× uniform), while the motor token receives 0.152% (0.95× uniform). Compare the cap region in the next view.*

![FK C camera views and decoder attention near the tube cap and bin](docs/shadow/attention-cap.webp)

During teleoperation the operator saw the simulated arm approach the tube and turn toward the bin after grasping. The wrist map sometimes highlights the white cap. In the scene view, the bin and arm often stand out more than the tube. These are qualitative observations from a human-controlled session. The preview does not establish autonomous pick-and-place success.

<details>
<summary>Compare the tube on the table, in the gripper and in the bin</summary>

![Tube on the table beside the open gripper](docs/shadow/attention-table.webp)

![Tube held between the fingers](docs/shadow/attention-grasp.webp)

![Tube inside the bin](docs/shadow/attention-bin.webp)

</details>

**Offline check.** From the project root in the LeRobot environment, substitute the extracted dataset directory below. Open `local\shadow\attention.png` to inspect the result.

```cmd
set "ACT=%USERPROFILE%\Downloads\ACT_C_best.zip"
python -m so101_act.shadow --check --attention --sticks --model "%ACT%" --dataset "C:\path\to\dataset" --episode 2 --frame 186
```

**Live session.** Enter starts physical leader control. ACT only supplies the display. X closes the display while teleoperation continues. Support the arm before ending teleoperation with Q and Y.

```cmd
python -m so101_act.shadow --teleop --model "%ACT%" --wrist 0 --attention-hz 6
```

| Key | View |
| --- | --- |
| A / G | Toggle attention / switch between Ghost Overlay and 3D |
| L | Switch the top row between live video and the exact frames used for inference |
| H / T | Cycle decoder heads / action queries |
| [ / ] / 0 | Step through queries / restore averages |

The lower row always uses the frames that produced the prediction. Both maps show final decoder cross-attention on a shared scale that saturates at twice the uniform weight. **Share** sums weights across a group. **vs uniform** accounts for its token count. A 21-token FK group can collect much more total weight than the single motor token even when individual tokens receive similar weights.

To check whether predictions change, run the [intervention notebook](notebooks/SO101_ACT_C_Motor_Attention.ipynb) with the same dataset and best checkpoint. It swaps motor and FK inputs separately while keeping the images fixed. These swaps can create inconsistent poses, so interpret them as sensitivity checks. See the [Turkish controls and timing guide](docs/shadow-attention.md).

## 05 · Autopilot

[![SO-101 grasping the tube, carrying it to the bin and releasing it](docs/auto/demo.gif)](docs/auto/pick-place.mp4?raw=true)

[Watch the autonomous pick-and-place trial · MP4 · 11.8 s · 8.7 MB](docs/auto/pick-place.mp4?raw=true) · [Rollout report, USB tests and log guide](docs/autopilot.md)

In this trial the arm grasps the tube near its cap, carries it over the bin and releases it. The operator also reported frequent misses in other trials despite smooth motion. We have no measured success rate yet.

This later FK C experiment used **48 training, 6 validation and 6 test episodes**. The two-demonstration results above describe the earlier Shadow experiment. In Shadow the operator drives the arm. In live Autopilot the policy sends targets to the follower.

To check the cameras and policy with simulated motors, run the following in the configured Windows environment. This test leaves any existing motor torque unchanged.

```cmd
set "ACT=%USERPROFILE%\Downloads\ACT_C_best_4K.zip"
python -m so101_act.logged_rollout --camera-test --model "%ACT%" --seconds 20 --temporal-ensemble 0.01
```

The direct-USB camera test reached **29.97 Hz** over 20 seconds. It did not exercise the motor bus. Read the [camera fault and torque notes](docs/autopilot.md#camera-faults-and-torque) before using hardware.


<a id="experiment"></a>
## Measuring the contribution of FK

For a controlled comparison, we will train two models on the same demonstrations with the same episode split. All frames from a given episode stay in one split to prevent leakage between training and evaluation.

| Model | Inputs |
| --- | --- |
| Baseline ACT | Both camera views and motor states |
| Extended ACT | Baseline inputs plus 21 XYZ tokens for seven points |

Our primary metric is the fraction of trials in which the robot grasps the object and releases it inside the target bin. We will count failures separately for approach, grasp, transport and release. We will repeat the evaluation after small camera shifts and changes to the object's starting position.

## Code map

| File | Purpose |
| --- | --- |
| [logged_rollout.py](so101_act/logged_rollout.py) and [flightlog.py](so101_act/flightlog.py) | Run ACT and record camera, inference and command timing |
| [shadow_fk.py](so101_act/shadow_fk.py) | Prepare FK inputs for Extended ACT |
| [shadow_attention.py](so101_act/shadow_attention.py) | Capture decoder attention and render camera overlays |
| [Vanilla ACT notebook](notebooks/SO101_Vanilla_ACT_Colab_v1_1.ipynb) | Train with LeRobot and export a local checkpoint |
| [shadow_ghost.py](so101_act/shadow_ghost.py) | Manage the fading preview and reset it when the physical arm moves |
| [replay_dynamics.py](so101_act/replay_dynamics.py) | Step MuJoCo through joint references and evaluate recorded episodes |
| [shadow.py](so101_act/shadow.py) and [guide](docs/shadow-mode.md) | Compare the follower with ACT predictions in MuJoCo |
| [episode_studio.py](episode_studio.py) and [viewer](episode_studio.html) | Review, trim and exclude demonstrations locally |
| [studio_export.py](studio_export.py) | Build a separate LeRobot v3 training dataset from the saved selections |
| [collect.py](so101_act/collect.py) | Records demonstrations with optional FK validation and verifies the local ZIP |
| [validation.py](so101_act/validation.py) | Replays measurements and compares optical and FK poses during teleoperation |
| [cameras.py](so101_act/cameras.py) | Captures RAW8 and wrist frames, converts pixels and measures stream rates |
| [calibration](so101_act/calibration/) | Captures D50 observations and fits marker, table and robot geometry |
| [test_calibration.py](tests/test_calibration.py) | Checks image conversion, frame timing, camera cleanup and calibration behavior |
| [dataset.py](so101_act/dataset.py) | Checks ZIP archives, Parquet records and D50 sidecar logs |
| [kinematics.py](so101_act/kinematics.py) | Computes body and fingertip positions in the robot base frame using MuJoCo |
| [`__main__.py`](so101_act/__main__.py) | Runs dataset checks from the command line |
| [test_dataset.py](tests/test_dataset.py) | Tests valid, missing and duplicate frames |
| [tests.yml](.github/workflows/tests.yml) | Runs offline tests on GitHub Actions |

Keep calibration profiles, experiment recordings and model weights in `local/` to exclude them from Git.

## References

### ArUco and CucoMarker

We thank the University of Córdoba researchers who developed these marker systems and shared their work. Four **ArUco** markers give us a fixed reference on the table. Eleven pentagonal **CucoMarker** faces on the D50 let us track the moving jaw as it turns. Together they let us compare the pose we see through the camera with the pose we compute from motor readings.

- **ArUco** — S. Garrido-Jurado, R. Muñoz-Salinas, F. J. Madrid-Cuevas and M. J. Marín-Jiménez. [Automatic generation and detection of highly reliable fiducial markers under occlusion](https://doi.org/10.1016/j.patcog.2014.01.005). *Pattern Recognition* 47, 2280–2292 (2014).
- **CucoMarker and the D50 marker design** — [Fiducial Objects software and resources](https://sourceforge.net/projects/fiducialobject/files/). For the design and evaluation of multi-face markers, see P. García-Ruiz, F. J. Romero-Ramirez, R. Muñoz-Salinas, M. J. Marín-Jiménez and R. Medina-Carnicer, [Fiducial Objects: Custom Design and Evaluation](https://doi.org/10.3390/s23249649). *Sensors* 23, 9649 (2023).

### Learning and simulation

- Zhao et al., [Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware](https://arxiv.org/abs/2304.13705) (2023). The original ACT paper.
- [ACT reference implementation](https://github.com/tonyzhaozh/act)
- [Hugging Face LeRobot](https://github.com/huggingface/lerobot)
- [MuJoCo Menagerie · SO-101](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101)
