# improved_cbf_bt - everything for the PS5 controller over BLUETOOTH
Run:  roslaunch improved_cbf_bt bringup_bt.launch  [participant_id:=P01 haptic_mode:=bpsdf haptic_gain:=0.5 voice_volume:=1.0]
The USB/audio-jack version stays in improved_cbf (bringup.launch). Do not run both at once.
scripts/
  ds5_bt_speaker.py            sender: speech + vibration packets over Bluetooth (one owner of the controller)
  haptic_core5_bt.py           your engine, Bluetooth output
  haptic_core5.py              copy of the original engine (used by haptic_core5_bt.py)
  haptic_node7_bt.py           ROS haptic node (copy of haptic_node6 with Bluetooth changes)
  cbf_joy10_ros1_1.py          CBF safety filter (copy; finds cbf_core8.py + the BP-SDF json in improved_cbf)
  robot_vision_speakerv1.4.py  speech node (L2 -> camera -> Qwen -> voice) + starts the haptic node

To make the package fully independent, copy cbf_core8.py and bp_sdf_coeffs_kairos_expanded.json
(and any other local .py that cbf_core8.py imports) from improved_cbf/src/kairos into scripts/.
