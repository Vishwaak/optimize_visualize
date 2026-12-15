# Shared-autonomy experiments on the RB-Kairos (CBF + vision + haptics + speech)

ROS Noetic code for a user study in which a participant drives an RB-Kairos robot with a PS5 DualSense controller.
A Control Barrier Function (CBF) safety filter modifies the joystick commands. Optional layers add semantic vision
(PIDNet / SegFormer), haptic feedback and spoken descriptions (Qwen vision-language model + text-to-speech).

| Experiment | Components |
|---|---|
| 1 | CBF only |
| 2 | CBF + visual (PIDNet) |
| 3 | CBF + visual (PIDNet) + haptics + speech |

One command starts everything for an experiment and records the data of each participant:

```
./run_experiment1.sh <1|2|3> [participant ID]
```

> **Two launchers exist, they are not the same:**
>
> | Script | Location | Asks for participant ID | Records values, CSV and graphs |
> |---|---|---|---|
> | `run_experiment1.sh` | `cbf/catkin_ws/experiment_tools/` | yes | **yes** (CSV + PNG at the end) |
> | `run_experiment.sh` | `cbf/catkin_ws/` | no | no, it only starts the programs |
>
> Use **`run_experiment1.sh`** for the experiments with participants. `run_experiment.sh` is an earlier version
> that only launches the programs, without the participant ID and without saving any data.

---

## 1. Repository layout (branch `dev_jason`)

```
cbf/
  catkin_ws/
    src/
      improved_cbf/        CBF node, launch files, haptics, speech nodes
        launch/bringup.launch
        src/kairos/        cbf_core8.py, bp_sdf_coeffs_kairos_expanded.json, ...
        src/kairos/capt_Speaking_image_PIDNET/   speech node (Qwen + TTS)
      improved_cbf_bt/     EXPERIMENTAL Bluetooth version (see section 9)
      kairos_laser/        laser scripts
    experiment_tools/      run_experiment1.sh (USE THIS ONE) + the two loggers
    run_experiment.sh      older launcher WITHOUT recording (do not use for the study)
PIDNet/                    PIDNet code with our additions (weights NOT included)
```

Everything that is large, private or generated is **not** in the repository: model weights, datasets, images,
rosbags, participant data and haptic calibration files (see section 8).

---

## 2. Requirements

**Hardware**
- RB-Kairos robot reachable over the network (front laser scan topic, `/robot/joy`)
- PS5 DualSense controller connected by **USB** (haptics and speaker use the controller's USB audio device)
- NVIDIA GPU recommended for PIDNet / SegFormer
- Intel RealSense camera (used by the vision node)

**Software** (tested on Ubuntu 22.04, kernel 6.8, ROS Noetic)
- ROS Noetic, `catkin_tools` or `catkin_make`
- System Python (used by the CBF node and the loggers): `numpy`, `matplotlib`, `scikit-learn`, `pydualsense` (or `hidapi`), `sounddevice`
- A separate environment for PIDNet / SegFormer (PyTorch, torchvision, transformers, opencv, pyrealsense2)
- A separate virtual environment for the speech node (called `~/venvs/robot-tts` on our machine): Pocket TTS, `requests`, `pillow`, `numpy`
- `llama.cpp` server with the Qwen3.5-0.8B vision model (experiment 3)

TODO (author): add the exact `pip` versions with `pip freeze > requirements-*.txt` for each environment and commit them.

---

## 3. Installation

```bash
git clone https://github.com/Vishwaak/optimize_visualize.git
cd optimize_visualize
git checkout dev_jason

# build the ROS workspace
cd cbf/catkin_ws
source /opt/ros/noetic/setup.bash
catkin_make            # or: catkin build
source devel/setup.bash
```

Make the Python nodes executable if needed:

```bash
chmod +x src/improved_cbf/src/kairos/*.py experiment_tools/run_experiment1.sh
```

---

## 4. Files you must add yourself (not in the repository)

| What | Where it goes | Notes |
|---|---|---|
| PIDNet weights (`best.pt` and the Cityscapes / ImageNet weights) | `PIDNet/pretrained_models/...` | TODO (author): add the download link |
| SegFormer-B2 ADE20K weights | `cbf/catkin_ws/src/segformer/segformer-b2-ade/` | Hugging Face model, TODO (author): confirm the exact model name |
| Qwen3.5-0.8B (GGUF + mmproj) | any folder | served with the `llama.cpp` server on port 9931 |
| Datasets (ADE20K, Cityscapes) | `PIDNet/data/` | only needed to re-train or evaluate |
| Haptic calibration | created automatically in `haptic_calibration.json` | one entry per participant ID |

---

## 5. Configuration

All paths and options are in the **config block at the top of `cbf/catkin_ws/experiment_tools/run_experiment1.sh`**.
They are written for our machine, so change them on yours:

| Variable | Meaning | Our value |
|---|---|---|
| `WS` | catkin workspace | `$HOME/cbf/catkin_ws` |
| `PKG` | ROS package | `improved_cbf` |
| `PIDNET_DIR` | folder with the PIDNet inference script | `/home/developer/Desktop/PIDNet/tools` |
| `PIDNET_CMD` | command that starts the vision node | `python3 segformer_B2_V5PIDNET.py` |
| `SPEECH_DIR`, `SPEECH_FILE` | speech node folder and script | `.../capt_Speaking_image_PIDNET`, `robot_vision_speakerv1.03.py` |
| `SPEECH_ARGS` | speech options | `_audio_device:=controller _volume:=2.0` |
| `QWEN_PORT` | port of the Qwen server | `9931` |
| `SCAN_TOPIC` | laser topic | `/robot/front_laser/scan_filtered` |
| `CBF_TYPE`, `BARRIER_MODE`, `HAPTIC_MODE` | CBF settings | `distance_multi_slack_weighted`, `bpsdf`, `bpsdf` |
| `LOG_ROOT` | where participant data is saved | `$HOME/experiment_logs` |
| `STOP_GRACE` | seconds the loggers get to save figures on stop | `60` |

Example for ROS networking (adapt to your setup):

```bash
export ROS_MASTER_URI=http://192.168.0.200:11311   # the robot
export ROS_IP=<your computer's IP>
```

---

## 6. Running an experiment

1. Start the ROS connection to the robot (the script checks that the master and the scan topic are available).
2. Plug in the PS5 controller by USB.
3. Experiment 3 only: start the Qwen server (`llama.cpp`, port 9931). The script checks that the port answers.
4. Run:

```bash
cd cbf/catkin_ws/experiment_tools
./run_experiment1.sh 3            # asks for the participant ID
./run_experiment1.sh 2 P01        # ID given directly
./run_experiment1.sh 1 P01 --dry-run   # print what would start, start nothing
```

Options: `--dry-run` (show only), `-y` (do not ask for confirmation). IDs may contain letters, digits, `-` and `_`.

What the script starts:

| Experiment | Programs |
|---|---|
| 1 | `bringup.launch` (haptics off), CBF node, live logger, map logger |
| 2 | 1 + PIDNet / SegFormer vision node |
| 3 | 2 + haptics on (`haptic_mode:=bpsdf`) + speech node |

Before starting it checks: ROS master, scan topic, controller on USB, `/dev/input/js0`, Python modules,
speech file and Pillow, Qwen port, audio sink and the haptic calibration of that participant.

**Driving:** hold **R1** (dead-man) to move. The CBF node only publishes while R1 is held, so the loggers record only while driving.

**Stopping:** press **Ctrl-C once** in the script terminal and wait. The loggers need a few seconds to write their figures (up to 60 s).

---

## 7. Output

Data of each participant and experiment are saved to

```
~/experiment_logs/<ID>/exp<N>_<date>_<time>/
    exp<N>_<ID>_<date>_<time>_live.csv         live CBF values
    exp<N>_<ID>_<date>_<time>_live.png         live plot
    exp<N>_<ID>_<date>_<time>_map.csv          map / trajectory
    exp<N>_<ID>_<date>_<time>_map.png          map figure
    exp<N>_<ID>_<date>_<time>_map_timeseries.png
    info.txt                                    settings used
    program_logs/                               log of every program
```

At the end the script prints each of the five files as OK or MISSING.

---

## 8. What is not published (and why)

The repository is public. It contains no participant data, no calibration files, no model weights, no images,
no rosbags, and no credentials. `.gitignore` excludes `experiment_logs/`, `haptic_calibration.json`, `*.pt`, `*.pth`,
`*.onnx`, `*.gguf`, `*.safetensors`, `*.ckpt`, `*.bag`, `*.png`, `*.jpg` and `data/` folders.

---

## 9. Known issues

- **USB haptics start only after re-plugging the controller.** The cable must be unplugged and plugged in again
  before the vibration starts. Cause not yet found.
- **Speaker needs an extra node.** To hear the controller speaker run `rosrun improved_cbf revSpeakerEnable.py`
  (`bringup.launch` starts it automatically after 10 s when haptics are on).
- **Bluetooth package (`improved_cbf_bt`) is experimental.** Haptics work, but the speech over Bluetooth is distorted.
  Use USB for the experiments. The Bluetooth sender was written from the packet layouts documented by open-source
  DualSense projects (AGPL / MPL licences), so check the licence before reusing it.
- The Qwen server start command is not part of the script (`QWEN_CMD` is empty): start it yourself.

---

## 10. Troubleshooting

| Problem | Check |
|---|---|
| Robot does not move | Is R1 held? Does `rostopic echo /joy_ps5` show data? Does `rostopic echo /robot/joy` show output? Is the CBF node running? |
| `cbf_core8` not found | Run the CBF node through `rosrun improved_cbf cbf_joy10_ros1_1.py` after `source devel/setup.bash` |
| "Controller is on Bluetooth" | Connect the controller with the USB cable |
| Speech node stops with "Pillow is missing" | `pip install pillow` inside the speech environment |
| No participant files | Look in `program_logs/` of that run; loggers only record while R1 is held |

---

## 11. Credits and licences

- PIDNet: Xu et al., original repository https://github.com/XuJiacong/PIDNet (see `PIDNet/LICENSE`).
- SegFormer: NVIDIA, via Hugging Face.
- Qwen: Alibaba Cloud. Pocket TTS and `llama.cpp`: see their own licences.

Author: Jason-Stephane (branch `dev_jason`). TODO: add contact e-mail and the project licence.
