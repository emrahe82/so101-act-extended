# Shadow v8 · single-command teleoperation

From the configured checkout, run `python -m so101_act.shadow --teleop --model "%USERPROFILE%\Downloads\ACT_C_best.zip" --wrist 0`. Do not run shadow_driver or shadow_link alongside this command. Enter starts physical COM9 to COM7 teleoperation. Park on stable mechanical support before pressing Q then Y. N cancels. Disconnect can release torque. No auto-park. Closing the display with X or losing the camera or model does not request a driver stop. If the viewer is gone, support the arm before Ctrl+C in the original terminal. Keep the terminal open during use. Driver failure and loss of power can still drop the arm. Live Windows teleoperation with CUDA and the Menagerie arm has been demonstrated.

## Live FK C views

[Training and checkpoint selection](../README.md#extended-act) · [Attention controls](shadow-attention.md)

![Simulated FK C approach over XIMEA](shadow/fkc-reach.webp)

Press **G** to inspect the command sequence. Purple is the D50 center computed from each predicted motor reference. Green tracks the measured pose. The orange marker is the first reference. MuJoCo starts from the measured pose and integrates the response to these references.

![Command path in the base frame](shadow/fkc-arc.webp)

Press **A** to inspect decoder attention. The lower row uses the input frames for the displayed prediction. Press **L** to show those same inputs in the upper row.

![Matched attention in both cameras](shadow/fkc-attention.webp)

## Ghost Overlay

The large panel uses the live XIMEA image. With fresh encoders and both cameras, hold still for 250 ms. Shadow takes one ACT chunk and simulates the six calibrated joint references at 30 Hz with MuJoCo. Initial velocity is zero. Simulation is display-only. Opacity falls from 82% to 13% over 3.33 seconds and the final pose holds for 300 ms. Moving a joint more than 1 degree or the gripper more than 2 LeRobot units from the anchor clears the preview. Space refreshes a changed scene without moving the arm. G toggles the previous 3D view. A camera or encoder interruption clears the replay. XIMEA ref is an older viewpoint and may be misaligned if the camera has moved.

The renderer and simulation use the same local Menagerie model when available. The simplified renderer uses contact-free dynamics from replay_dynamics.py. No real objects are reconstructed from the camera. The overlay is an estimate, not a collision or accuracy guarantee. ACT references never enter the motor loop.

Offline example with a LeRobot export including d50/settings:

```cmd
set "ACT=%USERPROFILE%\Downloads\ACT_C_best.zip"
python -m so101_act.shadow --check --dataset "PATH_TO_EXPORT" --frame 100 --model "%ACT%" --movie
```

With a usable camera pose and renderer, this writes two cycles over one recorded image to local/shadow/overlay.mp4. It requires PyAV with libx264 support.

The following separate-terminal modes remain optional.

## No motor test

Activate lerobot and change to the project directory in both terminals. Leave arm power off. In A run:

```bat
python -m so101_act.shadow_link
```

This generates synthetic encoder samples only. In B run:

```bat
python -m so101_act.shadow --watch --model "%USERPROFILE%\Downloads\ACT_C_best.zip" --wrist 0
```

Press G and look for SIMULATION. Close B's display with Q, reopen and verify the sender continues. Stop A with Ctrl+C and check that the viewer clears the prediction. End both programs before any physical operation. Synthetic joints are unrelated to camera images. The model output in this test is only for checking the pipeline.

For a fully offline check use --check instead of --watch. Add --dataset PATH --episode 0 --frame 100 for a LeRobot v3 training export. Otherwise it uses black images and zero joints. Output is local/shadow/preview.png.

## Optional two-terminal physical mode

Only after inspection and supported testing. Use separate terminal windows. Stop the simulator first. Terminal B runs the same watch command. Terminal A runs python -m so101_act.shadow_driver and requires START for real leader COM9 to follower COM7 control. Keep direct sight of the arm, clearance and access to the hardware stop. The driver sends measured joints via nonblocking UDP to 127.0.0.1 port 51471. No receiver on the control side. A lost viewer does not stop motion. Q, Esc and window close affect only B. A failed camera thread may require restarting B. Display redrawing and predictions are best effort. Local telemetry is unauthenticated and only for visualization.

For normal shutdown first park the follower on stable mechanical support using the leader, then Ctrl+C in A. Disconnect may release torque. No automatic parking or guaranteed hold. Driver crash, power loss, USB failure or closing A can still drop the arm. Never rely on the UI as a safety device.

In the 3D view, mouse drag orbits, wheel zooms, R resets, D switches between D50 center and gripper origin. Mint is measured history, orange first target, purple the ACT chunk. Range flags are predictions only.

## Camera recovery

Use --watch without a driver for a camera-only check with the model loaded. No encoder or predictions are expected in this mode unless a driver or simulator is running. The displayed times measure host frame age, not exposure latency. Open # counts C270 capture processes. A wrist frame older than 150 ms pauses prediction and hides only that view. Fresh encoder geometry remains visible. After 2 seconds without new frames following initial acquisition, or 12 seconds without a first frame, Shadow attempts to restart only the wrist reader. A DirectShow read error also triggers a retry. The same index must still identify the wrist camera. Hardware recovery is not guaranteed. No change to calibration, recording or LeRobot disconnect behavior.

## Camera perspective

Show three or four table markers during preview. XIMEA live uses the first stable five-frame ArUco solution within 30 preview frames. XIMEA ref uses the calibration validation pose if available. Orbit is the fallback. Drag to orbit and press R to restore the session view. Projection does not modify FK or calibration. Live to ACT[0] shows the Euclidean gap in mm between the latest encoder point and the first predicted target. It includes timing differences. Faint dots are suppressed below 20 projected pixels and short lines use the numeric readout only.

## MuJoCo visual model in the 3D view

The viewer drives a separate MuJoCo model from the calibrated skeleton's six joint positions, by joint name. It uses forward kinematics only. The camera transform, D50 marker, ACT paths and measured history stay in the original base frame. Press M to toggle the solid arm and the skeleton. Use --sticks to avoid creating an OpenGL context.

The viewer searches for mujoco_menagerie/robotstudio_so101/scene.xml under the working directory, C:/lerobot/so101_alignment, C:/lerobot, the home directory and C:/. Pass --scene "C:/path/to/robotstudio_so101/scene.xml" to select your trusted local model. Keep the referenced XML files and meshes in their original structure. Menagerie assets are not distributed. Without a scene the renderer builds a simplified visual shell with approximate dimensions and moving jaws from skeleton.xml. Do not use it to infer fingertip contacts or collisions. If renderer setup fails, the viewer attempts to use the skeleton. Test the graphics path with --check before live use. No motor commands are derived from the visualization.
