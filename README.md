# Go2 DRL Navigation

Code for the paper **"Reinforcement Learning for Obstacle-Avoiding Navigation on the Unitree Go2: A Dual-pipeline RL Architecture"**
Jiancai Hou, Sudhir Kumar Mohapatra, Aki Happonen, Jukka Heikkonen, Rajeev Kanth.
Presented at ICECC 2026 (Yokohama, Japan, March 2026); accepted for publication in Springer *Lecture Notes in Electrical Engineering*.

This repository holds the model inference and deployment code that runs a trained TD3 navigation policy on the Unitree Go2 quadruped robot with ROS 2 Humble.

## Packages (`src`)

| Package | Purpose |
| --- | --- |
| `go2_agent` | TD3 networks, trained weights (`model/`) and the DRL inference node, which reads the state on `/drl_state` and publishes actions on `/drl_action` |
| `go2_cmd_processor` | Turns velocity commands into Unitree sport-mode requests; services for stand up, lay down, recover stand and damping |
| `pointcloud_to_laserscan` | Converts the 3D LiDAR point cloud into a 2D laser scan for the policy |

## Dependencies

```bash
sudo apt install ros-humble-gazebo-ros2-control ros-humble-xacro \
  ros-humble-robot-localization ros-humble-ros2-controllers ros-humble-ros2-control \
  ros-humble-velodyne ros-humble-velodyne-gazebo-plugins ros-humble-velodyne-description
```

The TD3 weights are stored with Git LFS. Run `git lfs pull` after cloning.

## Usage

```bash
colcon build && source install/setup.bash
ros2 run go2_agent drl_agent_3_service

# publish a navigation goal on /goal_pose (x, y)
./send_position.sh 2.0 1.0
```
