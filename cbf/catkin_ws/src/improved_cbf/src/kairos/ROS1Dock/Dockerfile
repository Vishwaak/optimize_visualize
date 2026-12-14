FROM osrf/ros:noetic-desktop-full
# ---- System + Python dependencies (baked into the image, never reinstalled) ----
# python3-pip          : pip for Python 3 (Noetic is Python 3.8)
# libhidapi-hidraw0    : hidraw backend used by pydualsense
# libhidapi-libusb0    : libusb backend used by pydualsense
RUN apt-get update && apt-get install -y \
    python3-pip \
    libhidapi-hidraw0 \
    libportaudio2 \
    pulseaudio-utils\
    libhidapi-libusb0 \
    ros-noetic-joy \
    && rm -rf /var/lib/apt/lists/*
# ---- Python packages ----
# Pinned to the versions verified working, so rebuilds don't drift.
# numpy is pulled in by scipy, but pinning avoids surprise version bumps that
# can clash with ROS Noetic packages built against the system numpy.
# quadprog : QP solver used by the CBF safety filter (apcbf_core_ros1.py).
RUN pip3 install \
    pydualsense \
    "numpy==1.24.4" \
    "sounddevice" \
    "scipy==1.10.1" \
    "quadprog==0.1.12"
# ---- Shell setup: runs automatically in every interactive shell ----
# 1) Source the base ROS environment.
# 2) Source the workspace overlay IF it has been built (safe no-op otherwise).
# 3) Provide a `build_ws` alias to rebuild + re-source on demand.
RUN echo "source /opt/ros/noetic/setup.bash" >> /root/.bashrc && \
    echo "if [ -f /home/kairos_ws/optimize_visualize/catkin_ws/devel/setup.bash ]; then source /home/kairos_ws/optimize_visualize/catkin_ws/devel/setup.bash; fi" >> /root/.bashrc && \
    echo "alias build_ws='cd /home/kairos_ws/optimize_visualize/catkin_ws && catkin_make install && source devel/setup.bash'" >> /root/.bashrc
