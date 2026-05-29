#ifndef ACTIVE_3D_PLANNING_CORE_MODULE_TRAJECTORY_EVALUATOR_PROGRESS_EVALUATOR_H_
#define ACTIVE_3D_PLANNING_CORE_MODULE_TRAJECTORY_EVALUATOR_PROGRESS_EVALUATOR_H_

#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

#include "active_3d_planning_core/module/trajectory_evaluator/frontier_evaluator.h"

namespace active_3d_planning {
namespace trajectory_evaluator {

// ProgressEvaluator intentionally scores translational progress instead of view
// quality. The goal is to keep the existing collision-free tree search while
// steering the robot toward new space and away from recently revisited regions.
class ProgressEvaluator : public FrontierEvaluator {
 public:
  explicit ProgressEvaluator(PlannerI& planner);  // NOLINT

  bool updateSegment(TrajectorySegment* segment) override;

  int selectNextBest(TrajectorySegment* traj_in) override;

  void postSelectNextBest(TrajectorySegment* traj_in,
                          int selected_index) override;

  void visualizeTrajectoryValue(VisualizationMarkers* markers,
                                const TrajectorySegment& trajectory) override;

  void setupFromParamMap(Module::ParamMap* param_map) override;

 protected:
  static ModuleFactoryRegistry::Registration<ProgressEvaluator> registration;

  bool storeTrajectoryInformation(
      TrajectorySegment* traj_in,
      const std::vector<Eigen::Vector3d>& new_voxels) override;

  bool computeGainFromVisibleVoxels(TrajectorySegment* traj_in) override;

  struct VoxelKey {
    int x = 0;
    int y = 0;
    int z = 0;

    bool operator==(const VoxelKey& other) const {
      return x == other.x && y == other.y && z == other.z;
    }
  };

  struct VoxelKeyHash {
    std::size_t operator()(const VoxelKey& key) const;
  };

  struct ObservationFrame {
    std::vector<VoxelKey> voxels;
  };

  struct CandidateDiagnostics {
    int index = -1;
    Eigen::Vector3d endpoint = Eigen::Vector3d::Zero();
    double selection_score = 0.0;
    double gain = 0.0;
    double cost = 0.0;
    double value = 0.0;
    double new_area_score = 0.0;
    double frontier_bonus_score = 0.0;
    double revisit_overlap_score = 0.0;
    double revisit_overlap_ratio = 0.0;
    double recent_position_penalty = 0.0;
    bool stuck_boost_active = false;
    bool recomputed_this_selection = false;
    bool recomputed_using_cached_visible_set = false;
    bool reject_recent_position = false;
    bool reject_recent_overlap = false;
    bool reject_min_progress = false;
    bool selectable = true;
    std::string last_recompute_reason;
  };

  // Parameters controlling the progress gain:
  // gain = w_new_area * new_area
  //      - w_revisit * revisit_overlap
  //      - w_proximity * recent_position_penalty
  double p_unknown_voxel_gain_;
  double p_frontier_voxel_gain_;
  double p_weight_new_area_;
  double p_weight_revisit_;
  double p_weight_proximity_;
  int p_recent_observation_frames_;
  int p_recent_position_count_;
  double p_proximity_penalty_distance_;
  double p_selection_epsilon_;
  bool p_log_selected_progress_;
  bool p_debug_force_recompute_all_gains_;
  bool p_debug_log_top_candidates_;
  int p_debug_top_candidate_count_;
  bool p_debug_enable_recent_region_reject_;
  double p_debug_recent_position_reject_radius_;
  double p_debug_recent_overlap_reject_threshold_;
  bool p_debug_enable_min_progress_gate_;
  double p_debug_min_new_area_threshold_;
  double p_debug_min_frontier_bonus_threshold_;
  bool p_debug_stuck_force_global_sampling_;
  int p_debug_stuck_forced_global_expansions_;
  std::string p_debug_stuck_force_sampling_mode_;

  // Stuck handling. If several executed segments reveal almost no new area, the
  // evaluator temporarily increases exploration pressure.
  int p_stuck_window_size_;
  double p_stuck_min_average_new_area_;
  int p_stuck_boost_duration_;
  double p_stuck_new_area_multiplier_;
  double p_stuck_revisit_multiplier_;
  double p_stuck_proximity_multiplier_;

  // Cached recent history used for revisit and proximity penalties.
  std::deque<ObservationFrame> recent_observation_frames_;
  std::unordered_map<VoxelKey, int, VoxelKeyHash> recent_voxel_counts_;
  std::deque<Eigen::Vector3d> recent_positions_;
  std::deque<double> recent_new_area_scores_;
  int stuck_boost_remaining_;
  double c_voxel_size_;
  std::size_t current_selection_cycle_id_;

  struct ProgressInfo;

  const ProgressInfo* getProgressInfo(const TrajectorySegment& segment) const;

  ProgressInfo* getProgressInfo(TrajectorySegment* segment) const;

  VoxelKey voxelToKey(const Eigen::Vector3d& voxel) const;

  bool trajectoryMatchesStoredInfo(const TrajectorySegment& segment,
                                   const ProgressInfo& info) const;

  double computeRecentPositionPenalty(const Eigen::Vector3d& endpoint) const;

  void appendRecentPosition(const Eigen::Vector3d& position);

  void appendRecentObservation(const ProgressInfo& info);

  void appendRecentNewArea(double score);

  void updateStuckState();

  void requestStuckModeSamplingOverride() const;

  bool isStuckBoostActive() const;

  double getNewAreaWeight() const;

  double getRevisitWeight() const;

  double getProximityWeight() const;

  double computeSelectionScore(const TrajectorySegment& segment) const;

  bool isRecentlyRejectedPosition(const Eigen::Vector3d& endpoint) const;

  bool isOverlapRejected(const ProgressInfo& info) const;

  bool isMinProgressRejected(const ProgressInfo& info) const;

  bool refreshSegmentGainAndCost(TrajectorySegment* segment,
                                 const std::string& reason,
                                 bool prefer_cached_visible_set);

  void refreshTreeGainsAndCosts(TrajectorySegment* root,
                                const std::string& reason,
                                bool prefer_cached_visible_set);

  void refreshTreeValues(TrajectorySegment* root);

  CandidateDiagnostics buildCandidateDiagnostics(
      const TrajectorySegment& segment, int index) const;

  int chooseBestCandidateIndex(
      const std::vector<CandidateDiagnostics>& candidates,
      bool only_selectable) const;

  void logTopCandidates(
      const std::vector<CandidateDiagnostics>& candidates) const;

  void logSelection(const TrajectorySegment& segment,
                    const ProgressInfo& info) const;
};

struct ProgressEvaluator::ProgressInfo : public SimulatedSensorInfo {
  double new_area_score = 0.0;
  double frontier_bonus_score = 0.0;
  double revisit_overlap_score = 0.0;
  double revisit_overlap_ratio = 0.0;
  double recent_position_penalty = 0.0;
  double progress_gain = 0.0;
  bool stuck_boost_active = false;
  bool debug_recomputed_using_cached_visible_set = false;
  std::size_t debug_last_recomputed_selection_cycle = 0u;
  std::string debug_last_recompute_reason = "created";
  int debug_unique_visible_voxel_count = 0;
  Eigen::Vector3d cached_start_position = Eigen::Vector3d::Zero();
  Eigen::Vector3d cached_end_position = Eigen::Vector3d::Zero();
  double cached_end_yaw = 0.0;
  std::size_t cached_trajectory_size = 0u;
  std::vector<Eigen::Vector3d> new_area_voxels;
  std::vector<Eigen::Vector3d> frontier_voxels;
  std::vector<Eigen::Vector3d> revisit_voxels;
};

}  // namespace trajectory_evaluator
}  // namespace active_3d_planning

#endif  // ACTIVE_3D_PLANNING_CORE_MODULE_TRAJECTORY_EVALUATOR_PROGRESS_EVALUATOR_H_
