#!/bin/bash
# ---------------------------------------------------------------------------
# Creates the ros-noetic container for the FIRST time.
# Run this once. After that, use:  docker start -i ros-noetic
# To recreate from scratch:        docker rm ros-noetic  (then run this again)
# ---------------------------------------------------------------------------
# Allow GUI apps (RViz, Gazebo) from the container to reach the host display.
xhost +local:docker >/dev/null 2>&1
docker run -it \
  --privileged \
  -v /dev:/dev \
  --group-add audio \
  --dns=8.8.8.8 \
  --net=host \
  --env="DISPLAY=$DISPLAY" \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  -v /home/developer/kairos_ws:/home/kairos_ws \
  -e PULSE_SERVER=unix:/run/user/1001/pulse/native \
  -v /run/user/1001/pulse:/run/user/1001/pulse \
  -v ~/.config/pulse/cookie:/root/.config/pulse/cookie:ro \
  --name ros-noetic \
  ros-noetic-ds \
  bash
