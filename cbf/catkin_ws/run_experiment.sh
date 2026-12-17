#!/usr/bin/env bash
# =================================================================================================
# run_experiment.sh  -  start one of the three experiments (USB PS5 controller)
#
#   ./run_experiment.sh 1 [P01]   CBF only
#   ./run_experiment.sh 2 [P01]   CBF + visual (PIDnet)
#   ./run_experiment.sh 3 [P01]   CBF + visual (PIDnet) + haptics + speech
#
#   Options:  --dry-run   only print what would be started (nothing runs, no checks)
#             -y|--yes    do not wait for Enter before starting
#   The second argument is the participant id (default P01). It selects the haptic calibration
#   and the visual (PIDnet) calibration profile  <PIDNET_DIR>/profiles/<id>.yaml  (experiments 2 and 3).
#   Stop everything with Ctrl-C. Logs are written to ~/experiment_logs/<date>_exp<N>_<id>/
#
# BEFORE THE FIRST USE fill in the line marked  <<< FILL IN  below (how the Qwen server is started).
# The robot's own drivers (base, LiDARs, TF) are NOT started here: they run on the robot.
# =================================================================================================
set -u

# ----------------------------------------------------------------------------- CONFIG ----------
WS="${WS:-$HOME/cbf/catkin_ws}"                     # catkin workspace
ROS_SETUP="${ROS_SETUP:-/opt/ros/noetic/setup.bash}"
SYSFS_HID="${SYSFS_HID:-/sys/class/hidraw}"
JS_DEV="${JS_DEV:-/dev/input/js0}"
PKG="improved_cbf"                                   # package with bringup.launch + CBF node
PIDNET_DIR="${PIDNET_DIR:-/home/developer/Desktop/PIDNet/tools}"
PIDNET_CMD="${PIDNET_CMD:-cd \"$PIDNET_DIR\" && python3 segformer_B2_V5PIDNET.py}"   # same command you run by hand

# Speech (experiment 3). Uses whatever "python3" your terminal has: run this script from the same
# kind of terminal in which you run these commands by hand (activate the environment first if you use one).
SPEECH_DIR="${SPEECH_DIR:-$WS/src/improved_cbf/src/kairos/capt_Speaking_image_PIDNET}"
SPEECH_FILE="robot_vision_speakerv1.03.py"
SPEECH_ARGS="_audio_device:=controller _volume:=2.0" # controller speaker over the USB cable

QWEN_CMD="${QWEN_CMD:-}"        # <<< FILL IN  (optional) command that starts the Qwen server on QWEN_PORT.
                   #              Leave empty if you start the Qwen server yourself in another terminal.
QWEN_PORT=9931

CBF_TYPE="distance_multi_slack_weighted"
BARRIER_MODE="bpsdf"
HAPTIC_MODE="bpsdf"                                  # bpsdf | cbf | proximity | proximity_single
SCAN_TOPIC="/robot/front_laser/scan_filtered"        # used only to check the robot is publishing
# -------------------------------------------------------------------------------------------------

usage() { sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; }
say()  { printf '\033[1m%s\033[0m\n' "$*"; }
warn() { printf '\033[33mWARNING: %s\033[0m\n' "$*"; }
die()  { printf '\033[31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

EXP=""; PARTICIPANT="P01"; DRY=0; YES=0
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --dry-run) DRY=1 ;;
    -y|--yes)  YES=1 ;;
    *) if [ -z "$EXP" ]; then EXP="$1"; else PARTICIPANT="$1"; fi ;;
  esac
  shift
done
case "$EXP" in 1|2|3) ;; *) usage; exit 1 ;; esac

USE_PIDNET=0; USE_HAPTICS=0; USE_SPEECH=0
[ "$EXP" -ge 2 ] && USE_PIDNET=1
[ "$EXP" -eq 3 ] && { USE_HAPTICS=1; USE_SPEECH=1; }
case "$EXP" in 1) NAME="CBF only";; 2) NAME="CBF + visual (PIDnet)";; 3) NAME="CBF + visual (PIDnet) + haptics + speech";; esac

RUN_DIR="$HOME/experiment_logs/$(date +%Y%m%d_%H%M%S)_exp${EXP}_${PARTICIPANT}"
PROFILE="$PIDNET_DIR/profiles/$PARTICIPANT.yaml"   # visual calibration of this participant (segformer_cali_v5_PIDNET.py)
PIDS=(); NAMES=(); CRIT=()

# ------------------------------------------------------------------ ROS environment -------------
if [ "$DRY" -eq 0 ]; then
  set +u
  # shellcheck disable=SC1091
  source "$ROS_SETUP" 2>/dev/null || die "cannot source $ROS_SETUP"
  # shellcheck disable=SC1091
  source "$WS/devel/setup.bash" 2>/dev/null || die "cannot source $WS/devel/setup.bash (run catkin_make?)"
  set -u
fi

# ------------------------------------------------------------------ helpers ---------------------
start_bg() {   # start_bg <name> <critical 0/1> <command string>
  local name="$1" crit="$2" cmd="$3"
  if [ "$DRY" -eq 1 ]; then echo "  [would start] $name: $cmd"; return 0; fi
  mkdir -p "$RUN_DIR"
  setsid bash -c "$cmd" >"$RUN_DIR/$name.log" 2>&1 &
  PIDS+=("$!"); NAMES+=("$name"); CRIT+=("$crit")
  say "  started $name (pid $!)  log: $RUN_DIR/$name.log"
}

cleanup() {
  trap - INT TERM EXIT
  [ "${#PIDS[@]}" -eq 0 ] && return
  echo; say "Stopping everything..."
  local p
  for p in "${PIDS[@]}"; do kill -INT -- "-$p" 2>/dev/null; done
  sleep 3
  for p in "${PIDS[@]}"; do kill -TERM -- "-$p" 2>/dev/null; done
  sleep 1
  for p in "${PIDS[@]}"; do kill -KILL -- "-$p" 2>/dev/null; done
  say "Stopped. Logs: $RUN_DIR"
}

wait_for() {   # wait_for <seconds> <description> <command...>
  local secs="$1" what="$2"; shift 2
  local i
  for ((i = 0; i < secs; i++)); do
    if "$@" >/dev/null 2>&1; then return 0; fi
    sleep 1
  done
  warn "timed out after ${secs}s waiting for: $what"
  return 1
}

usb_controller_present() {
  local u
  for u in "$SYSFS_HID"/hidraw*/device/uevent; do
    [ -r "$u" ] && grep -q "HID_ID=0003:0000054C:00000CE6" "$u" && return 0
  done
  return 1
}
bt_controller_present() {
  local u
  for u in "$SYSFS_HID"/hidraw*/device/uevent; do
    [ -r "$u" ] && grep -q "HID_ID=0005:0000054C:00000CE6" "$u" && return 0
  done
  return 1
}
port_open() { ss -ltn 2>/dev/null | grep -q ":$1 "; }
topic_listed() { rostopic list 2>/dev/null | grep -qx "$1"; }

# ------------------------------------------------------------------ pre-flight checks -----------
say "Experiment $EXP: $NAME   participant: $PARTICIPANT"
if [ "$DRY" -eq 0 ]; then
  say "Pre-flight checks..."
  ERR=0
  command -v roslaunch >/dev/null || { warn "roslaunch not found"; ERR=1; }
  echo "  ROS master: ${ROS_MASTER_URI:-<not set>}"
  if ! timeout 10 rostopic list >/dev/null 2>&1; then
    warn "cannot reach the ROS master (is the robot on and ROS_MASTER_URI correct?)"; ERR=1
  elif ! topic_listed "$SCAN_TOPIC"; then
    warn "robot topic $SCAN_TOPIC not found: are the robot drivers running?"; ERR=1
  fi
  if usb_controller_present; then echo "  controller: USB cable OK"
  else
    if bt_controller_present; then warn "the controller is connected by BLUETOOTH. Plug in the USB cable (and disconnect Bluetooth)."
    else warn "no PS5 controller found. Plug in the USB cable."; fi
    ERR=1
  fi
  [ -e "$JS_DEV" ] || { warn "$JS_DEV is missing (joystick not detected)"; ERR=1; }

  if [ "$USE_PIDNET" -eq 1 ]; then
    [ -f "$PIDNET_DIR/segformer_B2_V5PIDNET.py" ] || { warn "PIDnet script not found in $PIDNET_DIR"; ERR=1; }
    if [ -f "$PROFILE" ]; then
      echo "  visual calibration: $PROFILE"
    else
      warn "no visual calibration for ID '$PARTICIPANT' ($PROFILE not found). PIDnet would use DEFAULT colors."
      if [ "$YES" -eq 0 ]; then
        read -r -p "  Continue anyway with default visual settings? [y/N] " ans
        case "$ans" in y|Y) ;; *) die "cancelled: calibrate first:  cd \"$PIDNET_DIR\" && python3 segformer_cali_v5_PIDNET.py --id $PARTICIPANT";; esac
      fi
    fi
  fi
  if [ "$USE_SPEECH" -eq 1 ]; then
    [ -f "$SPEECH_DIR/$SPEECH_FILE" ] || { warn "$SPEECH_FILE not found in $SPEECH_DIR"; ERR=1; }
    if ! python3 -c "import PIL, numpy" 2>/dev/null; then
      warn "this terminal's python3 lacks Pillow/numpy (activate your environment first, or: python3 -m pip install pillow)"; ERR=1
    fi
    if ! port_open "$QWEN_PORT" && [ -z "$QWEN_CMD" ]; then
      warn "nothing is listening on port $QWEN_PORT: start the Qwen server, or set QWEN_CMD in this script."; ERR=1
    fi
    pactl list short sinks 2>/dev/null | grep -qi "Sony" || warn "no Sony controller sound output found (speech/vibration may be silent)"
  fi
  if [ "$USE_HAPTICS" -eq 1 ]; then
    CAL="$(ls "$HOME/.ros/haptic_calibration.json" 2>/dev/null || find "$WS/src" -name haptic_calibration.json 2>/dev/null | head -1)"
    if [ -n "$CAL" ]; then echo "  calibration file: $CAL"
    else warn "haptic_calibration.json not found: the participant calibration will NOT be applied"; fi
  fi
  [ "$ERR" -eq 0 ] || die "pre-flight failed, fix the points above and run again."
  say "Pre-flight OK."
  if [ "$YES" -eq 0 ]; then
    read -r -p "Press Enter to START experiment $EXP for $PARTICIPANT (Ctrl-C to cancel) " _
  fi
  mkdir -p "$RUN_DIR"
  {
    echo "experiment: $EXP ($NAME)"; echo "participant: $PARTICIPANT"; echo "started: $(date -Is)"
    echo "ROS_MASTER_URI: ${ROS_MASTER_URI:-}"; echo "cbf_type: $CBF_TYPE  barrier_mode: $BARRIER_MODE"
    [ "$USE_HAPTICS" -eq 1 ] && echo "haptic_mode: $HAPTIC_MODE"
    [ "$USE_PIDNET" -eq 1 ] && echo "visual profile: $PROFILE"
  } > "$RUN_DIR/info.txt"
  trap 'cleanup; exit 130' INT TERM
  trap cleanup EXIT
fi

# ------------------------------------------------------------------ start ----------------------
say "Starting..."

# 1) controller input (joy_node + joy_repacker, plus the haptic node and rev-beep for experiment 3)
if [ "$USE_HAPTICS" -eq 1 ]; then
  start_bg bringup 1 "roslaunch $PKG bringup.launch haptic_mode:=$HAPTIC_MODE participant_id:=$PARTICIPANT"
else
  start_bg bringup 1 "roslaunch $PKG bringup.launch haptic_mode:=off participant_id:=$PARTICIPANT"
fi
if [ "$DRY" -eq 0 ]; then
  echo "  waiting for the controller input (/joy_ps5)... (press a button on the controller if it waits)"
  wait_for 40 "/joy_ps5" topic_listed /joy_ps5 || warn "no /joy_ps5: check $RUN_DIR/bringup.log"
fi

# 2) CBF safety filter (the robot moves from this)
start_bg cbf 1 "rosrun $PKG cbf_joy10_ros1_1.py _cbf_type:=$CBF_TYPE _barrier_mode:=$BARRIER_MODE"
if [ "$DRY" -eq 0 ]; then
  wait_for 40 "CBF node" bash -c "rosnode list 2>/dev/null | grep -qi cbf" || warn "CBF node not up: check $RUN_DIR/cbf.log"
fi

# 3) visual: PIDnet
if [ "$USE_PIDNET" -eq 1 ]; then
  start_bg pidnet 0 "$PIDNET_CMD _profile_path:=\"$PROFILE\""
fi

# 4) speech: Qwen server + speech node
if [ "$USE_SPEECH" -eq 1 ]; then
  if [ "$DRY" -eq 1 ] || ! port_open "$QWEN_PORT"; then
    [ -n "$QWEN_CMD" ] && start_bg qwen 0 "$QWEN_CMD"
    if [ "$DRY" -eq 0 ]; then
      echo "  waiting for the Qwen server on port $QWEN_PORT (can take a minute)..."
      wait_for 180 "Qwen server" port_open "$QWEN_PORT" || die "Qwen server did not start: see $RUN_DIR/qwen.log"
    fi
  fi
  start_bg speech 0 "cd \"$SPEECH_DIR\" && python3 \"$SPEECH_FILE\" $SPEECH_ARGS _save_dir:=\"$RUN_DIR/frames\""
fi

[ "$DRY" -eq 1 ] && { say "Dry run finished: nothing was started."; exit 0; }

# ------------------------------------------------------------------ monitor --------------------
echo
say "Experiment $EXP is RUNNING ($NAME). Hold R1 to drive. Ctrl-C stops everything."
declare -A REPORTED=()
while true; do
  sleep 2
  for i in "${!PIDS[@]}"; do
    p="${PIDS[$i]}"; n="${NAMES[$i]}"
    if ! kill -0 "$p" 2>/dev/null && [ -z "${REPORTED[$n]:-}" ]; then
      REPORTED[$n]=1
      if [ "${CRIT[$i]}" = "1" ]; then
        printf '\033[31m\n!!! %s STOPPED. The experiment is NOT running correctly. Last log lines:\033[0m\n' "$n"
      else
        printf '\033[33m\n%s stopped. Last log lines:\033[0m\n' "$n"
      fi
      tail -n 8 "$RUN_DIR/$n.log" | sed 's/^/    /'
    fi
  done
done
