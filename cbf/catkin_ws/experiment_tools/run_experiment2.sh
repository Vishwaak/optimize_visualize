#!/usr/bin/env bash
# =================================================================================================
# run_experiment.sh  -  start one of the three experiments (USB PS5 controller) and RECORD it
#
#   ./run_experiment.sh <1|2|3> [participant ID]
#     1  CBF only
#     2  CBF + visual (PIDnet)
#     3  CBF + visual (PIDnet) + haptics + speech
#
#   The participant ID is asked at the start (or give it as the 2nd argument).
#   Every experiment also records the two loggers, for that participant:
#     exp<N>_<ID>_<date>_<time>_live.csv / _live.png            (h, velocities, delta over time)
#     exp<N>_<ID>_<date>_<time>_map.csv / _map.png / _map_timeseries.png   (trajectory map, h, displacement)
#   They are saved in   ~/experiment_logs/<ID>/exp<N>_<date>_<time>/   together with the program logs.
#   Stop an experiment with Ctrl-C: wait until it says "Stopped" (the figures are made then, ~10-30 s).
#
#   Options:  --dry-run   only print what would be started (nothing runs, no checks)
#             -y|--yes    do not ask for confirmation (the participant ID must then be given)
#   Keep this file together with cbf_live_logger_exp.py and cbf_mapping_logger_exp.py.
#
# BEFORE THE FIRST USE fill in the line marked  <<< FILL IN  below (how the Qwen server is started).
# The robot's own drivers (base, LiDARs, TF) are NOT started here: they run on the robot.
# =================================================================================================
set -u
set -m      # job control: every background program gets its OWN process group and a normal Ctrl-C (SIGINT)

# ----------------------------------------------------------------------------- CONFIG ----------
WS="${WS:-$HOME/cbf/catkin_ws}"                     # catkin workspace
ROS_SETUP="${ROS_SETUP:-/opt/ros/noetic/setup.bash}"
SYSFS_HID="${SYSFS_HID:-/sys/class/hidraw}"
JS_DEV="${JS_DEV:-/dev/input/js0}"
PKG="improved_cbf"                                   # package with bringup.launch + CBF node
TOOLS_DIR="${TOOLS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"   # folder of this script (loggers live here)
LIVE_LOGGER="cbf_live_logger_exp.py"
MAP_LOGGER="cbf_mapping_logger_exp.py"
SHOW_LIVE_WINDOW=1          # 1 = show the live graph window for the operator, 0 = no window (figure still saved)
STOP_GRACE=60               # seconds to wait for the loggers to save their figures when stopping
LOG_ROOT="${LOG_ROOT:-$HOME/experiment_logs}"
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

usage() { sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'; }
say()  { printf '\033[1m%s\033[0m\n' "$*"; }
warn() { printf '\033[33mWARNING: %s\033[0m\n' "$*"; }
die()  { printf '\033[31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

EXP=""; PARTICIPANT=""; DRY=0; YES=0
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

# ------------------------------------------------------------------ participant ID ---------------
if [ -z "$PARTICIPANT" ]; then
  if [ "$YES" -eq 1 ] || [ "$DRY" -eq 1 ]; then
    [ "$DRY" -eq 1 ] && PARTICIPANT="DRYRUN" || die "give the participant ID as the 2nd argument when using -y"
  else
    while true; do
      read -r -p "Participant ID: " PARTICIPANT
      case "$PARTICIPANT" in
        "") echo "  the ID cannot be empty" ;;
        *[!A-Za-z0-9_-]*) echo "  use only letters, digits, - and _" ;;
        *) break ;;
      esac
    done
  fi
fi
case "$PARTICIPANT" in *[!A-Za-z0-9_-]*|"") die "invalid participant ID '$PARTICIPANT' (use letters, digits, - and _)";; esac
PROFILE="$PIDNET_DIR/profiles/$PARTICIPANT.yaml"   # visual calibration of this participant (segformer_cali_v5_PIDNET.py)

STAMP="$(date +%Y%m%d_%H%M%S)"
BASE="exp${EXP}_${PARTICIPANT}_${STAMP}"
RUN_DIR="$LOG_ROOT/$PARTICIPANT/exp${EXP}_${STAMP}"
LOGS_DIR="$RUN_DIR/program_logs"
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
  mkdir -p "$LOGS_DIR"
  bash -c "$cmd" </dev/null >"$LOGS_DIR/$name.log" 2>&1 &     # own process group (set -m), Ctrl-C works normally
  PIDS+=("$!"); NAMES+=("$name"); CRIT+=("$crit")
  disown "$!" 2>/dev/null      # no "[n] Interrupt" job messages
  say "  started $name (pid $!)  log: $LOGS_DIR/$name.log"
}

cleanup() {
  trap - INT TERM EXIT
  [ "${#PIDS[@]}" -eq 0 ] && return
  echo; say "Stopping... saving the figures, please wait (up to ${STOP_GRACE}s). Do not close this window."
  local p i alive
  for p in "${PIDS[@]}"; do kill -INT -- "-$p" 2>/dev/null; done
  for ((i = 0; i < STOP_GRACE * 2; i++)); do
    alive=0
    for p in "${PIDS[@]}"; do kill -0 "$p" 2>/dev/null && alive=1; done
    [ "$alive" -eq 0 ] && break
    sleep 0.5
  done
  for p in "${PIDS[@]}"; do kill -TERM -- "-$p" 2>/dev/null; done
  sleep 1
  for p in "${PIDS[@]}"; do kill -KILL -- "-$p" 2>/dev/null; done
  echo; say "Stopped. Saved for participant $PARTICIPANT, experiment $EXP:"
  local f missing=0
  for f in live.csv live.png map.csv map.png map_timeseries.png; do
    if [ -s "$RUN_DIR/${BASE}_$f" ]; then echo "  OK       ${BASE}_$f"
    else echo "  MISSING  ${BASE}_$f"; missing=1; fi
  done
  [ "$missing" -eq 1 ] && warn "some files are missing (the participant may not have driven with R1 held, or a logger failed). See $LOGS_DIR"
  echo "  folder: $RUN_DIR"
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
if [ -d "$LOG_ROOT/$PARTICIPANT" ]; then
  echo "  already recorded for $PARTICIPANT: $(ls "$LOG_ROOT/$PARTICIPANT" | sed 's/_[0-9]*_[0-9]*$//' | sort -u | tr '\n' ' ')"
  if ls -d "$LOG_ROOT/$PARTICIPANT"/exp${EXP}_* >/dev/null 2>&1 && [ "$YES" -eq 0 ] && [ "$DRY" -eq 0 ]; then
    read -r -p "  Experiment $EXP was already recorded for $PARTICIPANT. Record it AGAIN as a new run? [y/N] " ans
    case "$ans" in y|Y) ;; *) echo "Cancelled."; exit 0 ;; esac
  fi
fi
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

  for f in "$LIVE_LOGGER" "$MAP_LOGGER"; do
    [ -f "$TOOLS_DIR/$f" ] || { warn "$f not found next to this script ($TOOLS_DIR)"; ERR=1; }
  done
  if ! python3 -c "import matplotlib, sklearn, numpy" 2>/dev/null; then
    warn "this terminal's python3 lacks matplotlib/scikit-learn (needed for the logger figures): python3 -m pip install matplotlib scikit-learn"; ERR=1
  fi
  if [ "$SHOW_LIVE_WINDOW" -eq 1 ] && [ -z "${DISPLAY:-}" ]; then
    warn "no screen (DISPLAY not set): the live graph window will be skipped, figures are still saved"
  fi
  if [ "$USE_PIDNET" -eq 1 ]; then
    [ -f "$PIDNET_DIR/segformer_B2_V5PIDNET.py" ] || { warn "PIDnet script not found in $PIDNET_DIR"; ERR=1; }
    if [ -f "$PROFILE" ]; then
      echo "  visual calibration: $PROFILE"
    else
      warn "no visual calibration for ID '$PARTICIPANT' ($PROFILE not found). PIDnet would use DEFAULT colors."
      if [ "$YES" -eq 0 ]; then
        read -r -p "  Continue anyway with default visual settings? [y/N] " ans
        case "$ans" in y|Y) ;; *) die "cancelled: run the visual calibration for this participant first (cd \"$PIDNET_DIR\" && python3 segformer_cali_v5_PIDNET.py --id $PARTICIPANT)";; esac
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
    if [ -n "$CAL" ]; then
      echo "  calibration file: $CAL"
      if ! python3 -c "import json,sys; sys.exit(0 if sys.argv[2] in json.load(open(sys.argv[1])) else 1)" "$CAL" "$PARTICIPANT" 2>/dev/null; then
        KEYS="$(python3 -c "import json,sys; print(', '.join(json.load(open(sys.argv[1]))))" "$CAL" 2>/dev/null)"
        warn "no haptic calibration for ID '$PARTICIPANT' in $CAL (it has: $KEYS). The vibration would use DEFAULT settings."
        if [ "$YES" -eq 0 ]; then
          read -r -p "  Continue anyway with default haptic settings? [y/N] " ans
          case "$ans" in y|Y) ;; *) die "cancelled: run the calibration for this participant first (haptic_calibrate.py)";; esac
        fi
      fi
    else warn "haptic_calibration.json not found: the participant calibration will NOT be applied"; fi
  fi
  [ "$ERR" -eq 0 ] || die "pre-flight failed, fix the points above and run again."
  say "Pre-flight OK."
  if [ "$YES" -eq 0 ]; then
    read -r -p "Press Enter to START experiment $EXP for $PARTICIPANT (Ctrl-C to cancel) " _
  fi
  mkdir -p "$RUN_DIR" "$LOGS_DIR"
  {
    echo "experiment: $EXP ($NAME)"; echo "participant: $PARTICIPANT"; echo "started: $(date -Is)"; echo "files: ${BASE}_*"
    echo "ROS_MASTER_URI: ${ROS_MASTER_URI:-}"; echo "cbf_type: $CBF_TYPE  barrier_mode: $BARRIER_MODE"
    [ "$USE_HAPTICS" -eq 1 ] && echo "haptic_mode: $HAPTIC_MODE"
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
  wait_for 40 "/joy_ps5" topic_listed /joy_ps5 || warn "no /joy_ps5: check $LOGS_DIR/bringup.log"
fi

# 2) CBF safety filter (the robot moves from this)
start_bg cbf 1 "rosrun $PKG cbf_joy10_ros1_1.py _cbf_type:=$CBF_TYPE _barrier_mode:=$BARRIER_MODE"
if [ "$DRY" -eq 0 ]; then
  wait_for 40 "CBF node" bash -c "rosnode list 2>/dev/null | grep -qi cbf" || warn "CBF node not up: check $LOGS_DIR/cbf.log"
fi

# 2b) recording: live telemetry logger + map/trajectory logger (stopped with the experiment)
NOWIN=""; [ "$SHOW_LIVE_WINDOW" -eq 0 ] && NOWIN="--no-window"
start_bg live_logger 1 "python3 \"$TOOLS_DIR/$LIVE_LOGGER\" --id \"$PARTICIPANT\" --exp $EXP --outdir \"$RUN_DIR\" --stamp $STAMP $NOWIN"
start_bg map_logger 1 "python3 \"$TOOLS_DIR/$MAP_LOGGER\" --id \"$PARTICIPANT\" --exp $EXP --outdir \"$RUN_DIR\" --stamp $STAMP"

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
      wait_for 180 "Qwen server" port_open "$QWEN_PORT" || die "Qwen server did not start: see $LOGS_DIR/qwen.log"
    fi
  fi
  start_bg speech 0 "cd \"$SPEECH_DIR\" && python3 \"$SPEECH_FILE\" $SPEECH_ARGS _save_dir:=\"$RUN_DIR/frames\""
fi

[ "$DRY" -eq 1 ] && { say "Dry run finished: nothing was started."; exit 0; }

# ------------------------------------------------------------------ monitor --------------------
echo
say "Experiment $EXP is RUNNING for participant $PARTICIPANT. Hold R1 to drive. Ctrl-C stops and SAVES everything."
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
      tail -n 8 "$LOGS_DIR/$n.log" | sed 's/^/    /'
    fi
  done
done
