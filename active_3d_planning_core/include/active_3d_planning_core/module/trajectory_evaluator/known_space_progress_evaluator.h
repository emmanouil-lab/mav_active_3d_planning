#ifndef ACTIVE_3D_PLANNING_CORE_MODULE_TRAJECTORY_EVALUATOR_KNOWN_SPACE_PROGRESS_EVALUATOR_H_
#define ACTIVE_3D_PLANNING_CORE_MODULE_TRAJECTORY_EVALUATOR_KNOWN_SPACE_PROGRESS_EVALUATOR_H_

#include <deque>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "active_3d_planning_core/module/trajectory_evaluator.h"

namespace active_3d_planning {
namespace map {
class OccupancyMap;
}  // namespace map

namespace trajectory_evaluator {

// KnownSpaceProgressEvaluator intentionally scores translational progress
// through already-known free space. It does not optimize view quality and it
// does not reward frontier/unknown discovery as the primary objective.
class KnownSpaceProgressEvaluator : public TrajectoryEvaluator {
 public:
  explicit KnownSpaceProgressEvaluator(PlannerI& planner);  // NOLINT

  bool computeGain(TrajectorySegment* traj_in) override;

  bool updateSegment(TrajectorySegment* segment) override;

  int selectNextBest(TrajectorySegment* traj_in) override;

  void postSelectNextBest(TrajectorySegment* traj_in,
                          int selected_index) override;

  void visualizeTrajectoryValue(VisualizationMarkers* markers,
                                const TrajectorySegment& trajectory) override;

  void setupFromParamMap(Module::ParamMap* param_map) override;

 protected:
  static ModuleFactoryRegistry::Registration<KnownSpaceProgressEvaluator>
      registration;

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

  struct TraversalFrame {
    std::vector<VoxelKey> voxels;
    std::vector<Eigen::Vector3d> centers;
    double inserted_at_sec = 0.0;
  };

  struct CandidateDiagnostics {
    int index = -1;
    Eigen::Vector3d endpoint = Eigen::Vector3d::Zero();
    double selection_score = 0.0;
    double gain = 0.0;
    double cost = 0.0;
    double value = 0.0;
    double known_space_progress = 0.0;
    double recent_region_revisit_penalty = 0.0;
    double branch_self_overlap_penalty = 0.0;
    double recent_endpoint_proximity_penalty = 0.0;
    double recent_region_overlap_ratio = 0.0;
    int max_subtree_depth = 0;
    bool recomputed_this_selection = false;
    bool reject_recent_endpoint = false;
    bool reject_recent_overlap = false;
    bool selectable = true;
    std::string last_recompute_reason;
  };

  struct KnownSpaceProgressInfo : public TrajectoryInfo {
    std::vector<VoxelKey> path_voxel_keys;
    std::vector<Eigen::Vector3d> path_voxel_centers;
    std::vector<Eigen::Vector3d> progress_voxels;
    std::vector<Eigen::Vector3d> recent_overlap_voxels;
    std::vector<Eigen::Vector3d> branch_overlap_voxels;
    double known_space_progress = 0.0;
    double recent_region_revisit_penalty = 0.0;
    double branch_self_overlap_penalty = 0.0;
    double recent_endpoint_proximity_penalty = 0.0;
    double recent_region_overlap_ratio = 0.0;
    double known_space_gain = 0.0;
    int free_path_voxel_count = 0;
    int unique_progress_voxel_count = 0;
    int recent_region_overlap_count = 0;
    int branch_self_overlap_count = 0;
    std::size_t debug_last_recomputed_selection_cycle = 0u;
    std::string debug_last_recompute_reason = "created";
  };

  map::OccupancyMap* map_;

  // Gain parameters:
  // gain = w_progress * known_space_progress
  //      - w_revisit * recent_region_revisit_penalty
  //      - w_loop * branch_self_overlap_penalty
  //      - w_proximity * recent_endpoint_proximity_penalty
  double p_weight_progress_;
  double p_weight_recent_region_revisit_;
  double p_weight_branch_self_overlap_;
  double p_weight_recent_endpoint_proximity_;
  int p_recent_path_segment_count_;
  int p_recent_position_count_;
  double p_recent_endpoint_penalty_distance_;
  double p_recent_region_revisit_radius_;
  double p_recent_region_revisit_time_window_sec_;
  double p_selection_epsilon_;
  bool p_force_recompute_before_selection_;
  bool p_log_selected_branch_;
  bool p_log_top_candidates_;
  int p_top_candidate_count_;

  // Optional hard rejections for debugging / stricter anti-stagnation.
  bool p_enable_recent_endpoint_reject_;
  double p_recent_endpoint_reject_radius_;
  bool p_enable_recent_region_overlap_reject_;
  double p_recent_region_overlap_reject_threshold_;

  std::deque<TraversalFrame> recent_traversal_frames_;
  std::unordered_map<VoxelKey, int, VoxelKeyHash> recent_region_counts_;
  std::deque<Eigen::Vector3d> recent_positions_;
  double c_voxel_size_;
  std::size_t current_selection_cycle_id_;

  KnownSpaceProgressInfo* getInfo(TrajectorySegment* segment) const;

  const KnownSpaceProgressInfo* getInfo(
      const TrajectorySegment& segment) const;

  VoxelKey voxelToKey(const Eigen::Vector3d& point) const;

  void rebuildPathCache(TrajectorySegment* segment) const;

  void buildAncestorPathSet(
      TrajectorySegment* parent,
      std::unordered_set<VoxelKey, VoxelKeyHash>* ancestor_keys) const;

  double computeRecentEndpointProximityPenalty(
      const Eigen::Vector3d& endpoint) const;

  void appendRecentPosition(const Eigen::Vector3d& position);

  void appendRecentTraversal(const KnownSpaceProgressInfo& info);

  void pruneRecentTraversalFrames(double now_sec);

  bool useSpatialTemporalRecentRegionPenalty() const;

  bool isInsideRecentVisitedRegion(const Eigen::Vector3d& point) const;

  double computeSelectionScore(const TrajectorySegment& segment) const;

  int computeMaxSubtreeDepth(const TrajectorySegment& segment) const;

  bool isRecentEndpointRejected(const Eigen::Vector3d& endpoint) const;

  bool isRecentRegionOverlapRejected(
      const KnownSpaceProgressInfo& info) const;

  void refreshSegmentGainAndCost(TrajectorySegment* segment,
                                 const std::string& reason);

  void refreshTreeGainsAndCosts(TrajectorySegment* root,
                                const std::string& reason);

  void refreshTreeValues(TrajectorySegment* root);

  CandidateDiagnostics buildCandidateDiagnostics(
      const TrajectorySegment& segment, int index) const;

  int chooseBestCandidateIndex(
      const std::vector<CandidateDiagnostics>& candidates,
      bool only_selectable) const;

  void logTopCandidates(
      const std::vector<CandidateDiagnostics>& candidates) const;

  void logSelection(const TrajectorySegment& segment,
                    const KnownSpaceProgressInfo& info) const;
};

}  // namespace trajectory_evaluator
}  // namespace active_3d_planning

#endif  // ACTIVE_3D_PLANNING_CORE_MODULE_TRAJECTORY_EVALUATOR_KNOWN_SPACE_PROGRESS_EVALUATOR_H_
