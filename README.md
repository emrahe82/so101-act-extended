# SO101 ACT Extended

**Can a robot grasp objects more reliably if it knows where its fingertips are?**

We study this question on an SO-101 arm that learns from human demonstrations. The first task is to pick up an object from a table and place it in a bin. A scene camera shows the workspace, a wrist camera captures the grasp, and six motor readings let us calculate the position of each fingertip relative to the robot base.

> **Available now** · LeRobot dataset checks and calibrated forward kinematics (FK). The four hardware applications, Colab training pipeline and extended ACT model below describe the planned system. This version sends no motor commands.

[Quick start](#quick-start) · [ACT and FK](#act-and-fk) · [System architecture](#architecture) · [Experiment design](#experiment) · [Code map](#code-map)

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
| XYZ coordinates from FK | Locations of the fixed and moving fingertips in the robot base frame |

FK derives both positions from the same encoder readings. It makes a known mechanical relationship explicit without adding another sensor. Our first experiment will encode the six coordinates as six separate tokens using sinusoidal positional encoding. We have yet to measure the effect on grasp success.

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

<a id="architecture"></a>
## Planned system architecture

Four applications share a calibration profile. Operators can run FK Validation before recording demonstrations or starting Autopilot. Training runs separately, offline.

```mermaid
flowchart TD
    C["01 · Calibration"] --> P[("Calibration profile")]
    P --> V["02 · FK Validation"]
    P --> D["03 · Data Collection"]
    P --> A["04 · Autopilot"]
    V -.->|Optional approval| D
    V -.->|Optional approval| A
    D --> Z[("LeRobot recordings and profile snapshot")]
    Z --> T["Colab · Trim, compute FK and train ACT"]
    T --> M[("Model and input settings")]
    M --> A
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

### 04 · Autopilot

The trained policy uses both camera views and the current follower state. FK features must use the same units, coordinate frame and token order as training.

```mermaid
flowchart TD
    I["Scene and wrist images"] --> V["Visual tokens"]
    Q["Follower encoder readings"] --> J["Joint inputs"]
    Q --> F["Calibrated FK"]
    F --> XYZ["Fixed and moving fingertip XYZ"]
    XYZ --> PE["Physical position tokens"]
    V --> ACT["Extended ACT"]
    J --> ACT
    PE --> ACT
    ACT --> CH["Action chunk"]
    CH --> S{"Fresh observation and command within limits?"}
    S -->|Yes| R["Send command to follower"]
    S -->|No| STOP["Stop execution"]
    R --> N["Next observation"]
    N --> I
    N --> Q
```

This diagram describes the intended control loop. Command limits, rejection of stale observations and stop behavior still need verification before deployment on hardware.

### Offline training in Colab

```mermaid
flowchart TD
    Z[("Raw ZIP")] --> D["Check integrity and timing"]
    D --> T["Trim and split by episode"]
    T --> V["Two camera views"]
    T --> Q["Measured joint positions"]
    T --> A["Future action chunks"]
    Q --> FK["Shared RobotFK"]
    P["Recorded profile and fingertip offsets"] --> FK
    FK --> E["Base-frame XYZ and positional encoding"]
    V --> M["Train ACT"]
    Q --> M
    E --> M
    A --> M
    M --> O[("Model, normalization and feature order")]
```

<a id="experiment"></a>
## Measuring the contribution of FK

We will train two models on the same demonstrations with the same episode split. All frames from a given episode stay in one split to prevent leakage between training and evaluation.

| Model | Inputs |
| --- | --- |
| Baseline ACT | Both camera views and motor states |
| Extended ACT | Baseline inputs plus XYZ tokens for both fingertips |

Our primary metric is the fraction of trials in which the robot grasps the object and releases it inside the target bin. We will count failures separately for approach, grasp, transport and release. We will repeat the evaluation after small camera shifts and changes to the object's starting position.

## Code map

| File | Purpose |
| --- | --- |
| [dataset.py](so101_act/dataset.py) | Checks ZIP archives, Parquet records and D50 sidecar logs |
| [kinematics.py](so101_act/kinematics.py) | Computes body and fingertip positions in the robot base frame using MuJoCo |
| [`__main__.py`](so101_act/__main__.py) | Runs dataset checks from the command line |
| [test_dataset.py](tests/test_dataset.py) | Tests valid, missing and duplicate frames |
| [tests.yml](.github/workflows/tests.yml) | Runs offline tests on GitHub Actions |

Keep calibration profiles, experiment recordings and model weights in `local/` to exclude them from Git.

## References

- Zhao et al., [Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware](https://arxiv.org/abs/2304.13705) (2023). The original ACT paper.
- [ACT reference implementation](https://github.com/tonyzhaozh/act)
- [Hugging Face LeRobot](https://github.com/huggingface/lerobot)
- [MuJoCo Menagerie · SO-101](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101)
