cmake_minimum_required(VERSION 3.0.2)
project(improved_cbf_bt)
find_package(catkin REQUIRED COMPONENTS rospy std_msgs geometry_msgs sensor_msgs visualization_msgs tf)
catkin_package()
catkin_install_python(PROGRAMS
  scripts/robot_vision_speakerv1.4.py
  scripts/haptic_node7_bt.py
  scripts/cbf_joy10_ros1_1.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
