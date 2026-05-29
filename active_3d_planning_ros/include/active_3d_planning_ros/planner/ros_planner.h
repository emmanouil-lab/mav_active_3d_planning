#ifndef ACTIVE_3D_PLANNING_ROS_PLANNER_ROS_PLANNER_H_
#define ACTIVE_3D_PLANNING_ROS_PLANNER_ROS_PLANNER_H_

#include <ctime>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <nav_msgs/Odometry.h>
#include <ros/ros.h>
#include <std_srvs/SetBool.h>
#include <trajectory_msgs/MultiDOFJointTrajectory.h>
#include <visualization_msgs/MarkerArray.h>

#include "active_3d_planning_core/planner/online_planner.h"

namespace active_3d_planning {
namespace ros {

class RosPlanner : public OnlinePlanner {
 public:
  RosPlanner(const ::ros::NodeHandle& nh, const ::ros::NodeHandle& nh_private,
             ModuleFactory* factory, Module::ParamMap* param_map);

  virtual ~RosPlanner() = default;

  // ros callbacks
  void odomCallback(const nav_msgs::Odometry& msg);

  bool runSrvCallback(std_srvs::SetBool::Request& req,    // NOLINT
                      std_srvs::SetBool::Response& res);  // NOLINT

  bool cpuSrvCallback(std_srvs::SetBool::Request& req,    // NOLINT
                      std_srvs::SetBool::Response& res);  // NOLINT

  void publishVisualization(const VisualizationMarkers& markers) override;

  void planningLoop() override;

  // initialization helper
  static void setupFactoryAndParams(ModuleFactory* factory,
                                    Module::ParamMap* param_map,
                                    const ::ros::NodeHandle& nh_private);

  // logging and printing
  void printInfo(const std::string& text) override;

  void printWarning(const std::string& text) override;

  void printError(const std::string& text) override;

 protected:
  // ros
  ::ros::NodeHandle nh_;
  ::ros::NodeHandle nh_private_;
  ::ros::Subscriber odom_sub_;
  ::ros::Subscriber replan_tracking_odom_sub_;
  ::ros::Publisher target_pub_;
  ::ros::Publisher trajectory_vis_pub_;
  ::ros::ServiceServer run_srv_;
  ::ros::ServiceServer get_cpu_time_srv_;

  // variables
  ::ros::Time ros_timing_;      // track simulated time
  std::clock_t cpu_srv_timer_;  // To get CPU usage for service
  std::map<std::string, int>
      visualization_overwrite_counter_;  // store the previous number of
                                         // visualizations to overwrite in RVIZ
  Eigen::Vector3d replan_tracking_position_;
  Eigen::Quaterniond replan_tracking_orientation_;
  Eigen::Vector3d replan_alignment_translation_;
  Eigen::Quaterniond replan_alignment_rotation_;
  bool has_replan_tracking_odom_;
  bool has_replan_alignment_;
  bool active_target_is_stationary_trajectory_ = false;

  // params
  bool p_publish_trajectory_yaw_;  // publish trajectory orientation or hold current yaw
  bool p_publish_yaw_for_stationary_trajectory_;
  double p_replan_pos_threshold_;  // m, when is the goal considered reached
  double p_replan_yaw_threshold_;  // rad
  double p_stationary_replan_yaw_threshold_;  // rad, used for rotate-in-place scans
  double p_stationary_trajectory_position_threshold_;  // m
  std::string p_visualization_frame_;
  std::string p_replan_tracking_odom_topic_;

  // override/adapt planner methods
  void initializePlanning() override;

  bool requestNextTrajectory() override;

  void requestMovement(const EigenTrajectoryPointVector& trajectory) override;

  void setupFromParamMap(Module::ParamMap* param_map) override;

  void replanTrackingOdomCallback(const nav_msgs::Odometry& msg);

  void updateReachedState(const Eigen::Vector3d& position,
                          const Eigen::Quaterniond& orientation);

  void updateReplanAlignment();
};

}  // namespace ros
}  // namespace active_3d_planning
#endif  // ACTIVE_3D_PLANNING_ROS_PLANNER_ROS_PLANNER_H_
