#include "active_3d_planning_core/module/trajectory_evaluator/progress_evaluator.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <unordered_set>

#include "active_3d_planning_core/module/trajectory_evaluator/yaw_planning_evaluator.h"
#include "active_3d_planning_core/module/trajectory_generator/rrt.h"
#include "active_3d_planning_core/tools/defaults.h"

namespace active_3d_planning {
namespace trajectory_evaluator {

namespace {

constexpr double kTrajectoryMatchTolerance = 1e-3;

}  // namespace

ModuleFactoryRegistry::Registration<ProgressEvaluator>
    ProgressEvaluator::registration("ProgressEvaluator");

ProgressEvaluator::ProgressEvaluator(PlannerI& planner)
    : FrontierEvaluator(planner),
      stuck_boost_remaining_(0),
      current_selection_cycle_id_(0u) {}

std::size_t ProgressEvaluator::VoxelKeyHash::operator()(
    const VoxelKey& key) const {
  std::size_t seed = 0u;
  seed ^= std::hash<int>()(key.x) + 0x9e3779b9 + (seed << 6u) + (seed >> 2u);
  seed ^= std::hash<int>()(key.y) + 0x9e3779b9 + (seed << 6u) + (seed >> 2u);
  seed ^= std::hash<int>()(key.z) + 0x9e3779b9 + (seed << 6u) + (seed >> 2u);
  return seed;
}

void ProgressEvaluator::setupFromParamMap(Module::ParamMap* param_map) {
  FrontierEvaluator::setupFromParamMap(param_map);

  setParam<double>(param_map, "unknown_voxel_gain", &p_unknown_voxel_gain_,
                   1.0);
  setParam<double>(param_map, "frontier_voxel_gain", &p_frontier_voxel_gain_,
                   2.0);
  setParam<double>(param_map, "weight_new_area", &p_weight_new_area_, 1.0);
  setParam<double>(param_map, "weight_revisit", &p_weight_revisit_, 0.25);
  setParam<double>(param_map, "weight_proximity", &p_weight_proximity_, 8.0);
  setParam<int>(param_map, "recent_observation_frames",
                &p_recent_observation_frames_, 6);
  setParam<int>(param_map, "recent_position_count", &p_recent_position_count_,
                8);
  setParam<double>(param_map, "proximity_penalty_distance",
                   &p_proximity_penalty_distance_, 1.5);
  setParam<double>(param_map, "selection_epsilon", &p_selection_epsilon_,
                   0.05);
  setParam<bool>(param_map, "log_selected_progress",
                 &p_log_selected_progress_, true);

  // Temporary experiment toggles used to debug history-dependent selection.
  setParam<bool>(param_map, "progress_debug_force_recompute_all_gains",
                 &p_debug_force_recompute_all_gains_, false);
  setParam<bool>(param_map, "progress_debug_log_top_candidates",
                 &p_debug_log_top_candidates_, false);
  setParam<int>(param_map, "progress_debug_top_candidate_count",
                &p_debug_top_candidate_count_, 5);
  setParam<bool>(param_map, "progress_debug_enable_recent_region_reject",
                 &p_debug_enable_recent_region_reject_, false);
  setParam<double>(param_map, "progress_debug_recent_position_reject_radius",
                   &p_debug_recent_position_reject_radius_, 0.0);
  setParam<double>(param_map, "progress_debug_recent_overlap_reject_threshold",
                   &p_debug_recent_overlap_reject_threshold_, -1.0);
  setParam<bool>(param_map, "progress_debug_enable_min_progress_gate",
                 &p_debug_enable_min_progress_gate_, false);
  setParam<double>(param_map, "progress_debug_min_new_area_threshold",
                   &p_debug_min_new_area_threshold_, 0.0);
  setParam<double>(param_map, "progress_debug_min_frontier_bonus_threshold",
                   &p_debug_min_frontier_bonus_threshold_, 0.0);
  setParam<bool>(param_map, "progress_debug_stuck_force_global_sampling",
                 &p_debug_stuck_force_global_sampling_, false);
  setParam<int>(param_map, "progress_debug_stuck_forced_global_expansions",
                &p_debug_stuck_forced_global_expansions_, 0);
  setParam<std::string>(param_map,
                        "progress_debug_stuck_force_sampling_mode",
                        &p_debug_stuck_force_sampling_mode_,
                        std::string("spheric"));

  setParam<int>(param_map, "stuck_window_size", &p_stuck_window_size_, 3);
  setParam<double>(param_map, "stuck_min_average_new_area",
                   &p_stuck_min_average_new_area_, 5.0);
  setParam<int>(param_map, "stuck_boost_duration", &p_stuck_boost_duration_,
                3);
  setParam<double>(param_map, "stuck_new_area_multiplier",
                   &p_stuck_new_area_multiplier_, 1.75);
  setParam<double>(param_map, "stuck_revisit_multiplier",
                   &p_stuck_revisit_multiplier_, 1.5);
  setParam<double>(param_map, "stuck_proximity_multiplier",
                   &p_stuck_proximity_multiplier_, 1.0);

  c_voxel_size_ = map_->getVoxelSize();
}

bool ProgressEvaluator::storeTrajectoryInformation(
    TrajectorySegment* traj_in,
    const std::vector<Eigen::Vector3d>& new_voxels) {
  ProgressInfo* info = new ProgressInfo();
  info->visible_voxels.assign(new_voxels.begin(), new_voxels.end());
  if (!traj_in->trajectory.empty()) {
    info->cached_start_position = traj_in->trajectory.front().position_W;
    info->cached_end_position = traj_in->trajectory.back().position_W;
    info->cached_end_yaw = traj_in->trajectory.back().getYaw();
    info->cached_trajectory_size = traj_in->trajectory.size();
  }
  traj_in->info.reset(info);
  return true;
}

bool ProgressEvaluator::computeGainFromVisibleVoxels(TrajectorySegment* traj_in) {
  traj_in->gain = 0.0;
  ProgressInfo* info = dynamic_cast<ProgressInfo*>(traj_in->info.get());
  if (!info || traj_in->trajectory.empty()) {
    return false;
  }

  info->new_area_score = 0.0;
  info->frontier_bonus_score = 0.0;
  info->revisit_overlap_score = 0.0;
  info->revisit_overlap_ratio = 0.0;
  info->recent_position_penalty = 0.0;
  info->progress_gain = 0.0;
  info->stuck_boost_active = isStuckBoostActive();
  info->debug_unique_visible_voxel_count = 0;
  info->new_area_voxels.clear();
  info->frontier_voxels.clear();
  info->revisit_voxels.clear();
  info->cached_start_position = traj_in->trajectory.front().position_W;
  info->cached_end_position = traj_in->trajectory.back().position_W;
  info->cached_end_yaw = traj_in->trajectory.back().getYaw();
  info->cached_trajectory_size = traj_in->trajectory.size();

  std::unordered_set<VoxelKey, VoxelKeyHash> counted_voxels;
  for (const Eigen::Vector3d& voxel : info->visible_voxels) {
    const VoxelKey key = voxelToKey(voxel);
    if (!counted_voxels.insert(key).second) {
      continue;
    }

    if (recent_voxel_counts_.find(key) != recent_voxel_counts_.end()) {
      info->revisit_overlap_score += 1.0;
      info->revisit_voxels.push_back(voxel);
    }

    if (map_->getVoxelState(voxel) != map::OccupancyMap::UNKNOWN) {
      continue;
    }

    info->new_area_score += p_unknown_voxel_gain_;
    info->new_area_voxels.push_back(voxel);

    if (p_frontier_voxel_gain_ > 0.0 && isFrontierVoxel(voxel)) {
      info->frontier_bonus_score += p_frontier_voxel_gain_;
      info->frontier_voxels.push_back(voxel);
    }
  }

  info->debug_unique_visible_voxel_count =
      static_cast<int>(counted_voxels.size());
  if (info->debug_unique_visible_voxel_count > 0) {
    info->revisit_overlap_ratio =
        info->revisit_overlap_score /
        static_cast<double>(info->debug_unique_visible_voxel_count);
  }

  info->recent_position_penalty =
      computeRecentPositionPenalty(traj_in->trajectory.back().position_W);
  const double total_new_area_score =
      info->new_area_score + info->frontier_bonus_score;
  info->progress_gain =
      getNewAreaWeight() * total_new_area_score -
      getRevisitWeight() * info->revisit_overlap_score -
      getProximityWeight() * info->recent_position_penalty;
  traj_in->gain = info->progress_gain;
  return true;
}

bool ProgressEvaluator::updateSegment(TrajectorySegment* segment) {
  // Baseline updater path: keep the repository's existing recursive update
  // order. This is intentionally left as-is so the force-recompute experiment
  // can isolate whether a full two-pass refresh fixes stale progress values.
  refreshSegmentGainAndCost(segment, "tree_update", true);
  TrajectoryEvaluator::computeValue(segment);
  return TrajectoryEvaluator::updateSegment(segment);
}

int ProgressEvaluator::selectNextBest(TrajectorySegment* traj_in) {
  ++current_selection_cycle_id_;

  if (p_debug_force_recompute_all_gains_) {
    // Two-pass refresh: gains/costs first, then values. This avoids parent
    // values being recomputed from stale child gains during the normal
    // pre-order tree update.
    for (const auto& child : traj_in->children) {
      refreshTreeGainsAndCosts(child.get(), "force_recompute_all", true);
    }
    for (const auto& child : traj_in->children) {
      refreshTreeValues(child.get());
    }
  }

  std::vector<CandidateDiagnostics> candidates;
  candidates.reserve(traj_in->children.size());
  for (int i = 0; i < traj_in->children.size(); ++i) {
    candidates.push_back(buildCandidateDiagnostics(*traj_in->children[i], i));
  }

  if (p_debug_log_top_candidates_) {
    logTopCandidates(candidates);
  }

  const bool gating_enabled = p_debug_enable_recent_region_reject_ ||
                              p_debug_enable_min_progress_gate_;
  if (!gating_enabled) {
    return TrajectoryEvaluator::selectNextBest(traj_in);
  }

  const int valid_choice = chooseBestCandidateIndex(candidates, true);
  if (valid_choice >= 0) {
    return valid_choice;
  }

  planner_.printWarning(
      "ProgressEvaluator: all immediate children failed the temporary debug "
      "gates, falling back to the baseline selector.");
  return TrajectoryEvaluator::selectNextBest(traj_in);
}

void ProgressEvaluator::postSelectNextBest(TrajectorySegment* traj_in,
                                           int selected_index) {
  if (!traj_in || selected_index < 0 ||
      selected_index >= static_cast<int>(traj_in->children.size())) {
    return;
  }

  if (stuck_boost_remaining_ > 0) {
    --stuck_boost_remaining_;
  }

  const TrajectorySegment& selected_segment = *traj_in->children[selected_index];
  appendRecentPosition(planner_.getCurrentPosition());
  appendRecentPosition(selected_segment.trajectory.back().position_W);

  const ProgressInfo* info = getProgressInfo(selected_segment);
  if (info) {
    appendRecentObservation(*info);
    appendRecentNewArea(info->new_area_score + info->frontier_bonus_score);
    if (p_log_selected_progress_) {
      logSelection(selected_segment, *info);
    }
  } else {
    appendRecentNewArea(0.0);
  }
  updateStuckState();
}

void ProgressEvaluator::visualizeTrajectoryValue(
    VisualizationMarkers* markers, const TrajectorySegment& trajectory) {
  const ProgressInfo* info = getProgressInfo(trajectory);
  if (!info) {
    return;
  }

  VisualizationMarker marker;
  marker.type = VisualizationMarker::CUBE_LIST;
  marker.scale.x() = c_voxel_size_;
  marker.scale.y() = c_voxel_size_;
  marker.scale.z() = c_voxel_size_;

  for (const Eigen::Vector3d& voxel : info->new_area_voxels) {
    marker.points.push_back(voxel);
    Color color;
    color.r = 0.0;
    color.g = 0.75;
    color.b = 1.0;
    color.a = 0.12;
    marker.colors.push_back(color);
  }
  markers->addMarker(marker);

  marker = VisualizationMarker();
  marker.type = VisualizationMarker::CUBE_LIST;
  marker.scale.x() = c_voxel_size_;
  marker.scale.y() = c_voxel_size_;
  marker.scale.z() = c_voxel_size_;
  for (const Eigen::Vector3d& voxel : info->frontier_voxels) {
    marker.points.push_back(voxel);
    Color color;
    color.r = 1.0;
    color.g = 0.75;
    color.b = 0.0;
    color.a = 0.6;
    marker.colors.push_back(color);
  }
  markers->addMarker(marker);

  marker = VisualizationMarker();
  marker.type = VisualizationMarker::CUBE_LIST;
  marker.scale.x() = c_voxel_size_;
  marker.scale.y() = c_voxel_size_;
  marker.scale.z() = c_voxel_size_;
  for (const Eigen::Vector3d& voxel : info->revisit_voxels) {
    marker.points.push_back(voxel);
    Color color;
    color.r = 1.0;
    color.g = 0.15;
    color.b = 0.15;
    color.a = 0.35;
    marker.colors.push_back(color);
  }
  markers->addMarker(marker);

  if (!recent_positions_.empty()) {
    marker = VisualizationMarker();
    marker.type = VisualizationMarker::SPHERE_LIST;
    marker.scale.x() = 0.18;
    marker.scale.y() = 0.18;
    marker.scale.z() = 0.18;
    marker.color.r = 0.35;
    marker.color.g = 0.35;
    marker.color.b = 0.35;
    marker.color.a = 0.8;
    for (const Eigen::Vector3d& position : recent_positions_) {
      marker.points.push_back(position);
    }
    markers->addMarker(marker);

    if (p_debug_enable_recent_region_reject_ &&
        p_debug_recent_position_reject_radius_ > 0.0) {
      marker = VisualizationMarker();
      marker.type = VisualizationMarker::SPHERE_LIST;
      marker.scale.x() = 2.0 * p_debug_recent_position_reject_radius_;
      marker.scale.y() = 2.0 * p_debug_recent_position_reject_radius_;
      marker.scale.z() = 2.0 * p_debug_recent_position_reject_radius_;
      marker.color.r = 0.8;
      marker.color.g = 0.2;
      marker.color.b = 0.2;
      marker.color.a = 0.08;
      for (const Eigen::Vector3d& position : recent_positions_) {
        marker.points.push_back(position);
      }
      markers->addMarker(marker);
    }
  }

  marker = VisualizationMarker();
  marker.type = VisualizationMarker::SPHERE;
  marker.scale.x() = 0.24;
  marker.scale.y() = 0.24;
  marker.scale.z() = 0.24;
  marker.position = trajectory.trajectory.back().position_W;
  marker.color.r = 0.0;
  marker.color.g = 0.9;
  marker.color.b = 0.0;
  marker.color.a = 0.9;
  markers->addMarker(marker);

  VisualizationMarker text_marker;
  text_marker.type = VisualizationMarker::TEXT_VIEW_FACING;
  text_marker.scale.z() = 0.25;
  text_marker.color.r = 0.0;
  text_marker.color.g = 0.0;
  text_marker.color.b = 0.0;
  text_marker.color.a = 1.0;
  text_marker.position = trajectory.trajectory.back().position_W;
  text_marker.position.z() += 0.35;
  std::ostringstream stream;
  stream << std::fixed << std::setprecision(1) << "new " << info->new_area_score
         << " front " << info->frontier_bonus_score << " revisit "
         << info->revisit_overlap_score << " prox "
         << info->recent_position_penalty << " gain " << info->progress_gain;
  if (info->stuck_boost_active) {
    stream << " boost";
  }
  text_marker.text = stream.str();
  markers->addMarker(text_marker);

  if (p_visualize_sensor_view_) {
    sensor_model_->visualizeSensorView(markers, trajectory);
  }
}

const ProgressEvaluator::ProgressInfo* ProgressEvaluator::getProgressInfo(
    const TrajectorySegment& segment) const {
  if (!segment.info) {
    return nullptr;
  }

  const ProgressInfo* info =
      dynamic_cast<const ProgressInfo*>(segment.info.get());
  if (info) {
    return info;
  }

  const YawPlanningInfo* yaw_info =
      dynamic_cast<const YawPlanningInfo*>(segment.info.get());
  if (!yaw_info) {
    return nullptr;
  }
  if (yaw_info->active_orientation < 0 ||
      yaw_info->active_orientation >=
          static_cast<int>(yaw_info->orientations.size())) {
    return nullptr;
  }
  return dynamic_cast<const ProgressInfo*>(
      yaw_info->orientations[yaw_info->active_orientation].info.get());
}

ProgressEvaluator::ProgressInfo* ProgressEvaluator::getProgressInfo(
    TrajectorySegment* segment) const {
  if (!segment || !segment->info) {
    return nullptr;
  }
  return dynamic_cast<ProgressInfo*>(segment->info.get());
}

ProgressEvaluator::VoxelKey ProgressEvaluator::voxelToKey(
    const Eigen::Vector3d& voxel) const {
  VoxelKey key;
  key.x = static_cast<int>(std::llround(voxel.x() / c_voxel_size_));
  key.y = static_cast<int>(std::llround(voxel.y() / c_voxel_size_));
  key.z = static_cast<int>(std::llround(voxel.z() / c_voxel_size_));
  return key;
}

bool ProgressEvaluator::trajectoryMatchesStoredInfo(
    const TrajectorySegment& segment, const ProgressInfo& info) const {
  if (segment.trajectory.empty()) {
    return false;
  }

  const bool same_size =
      segment.trajectory.size() == info.cached_trajectory_size;
  const bool same_start =
      (segment.trajectory.front().position_W - info.cached_start_position)
          .norm() <= kTrajectoryMatchTolerance;
  const bool same_end =
      (segment.trajectory.back().position_W - info.cached_end_position).norm() <=
      kTrajectoryMatchTolerance;
  const bool same_yaw =
      std::abs(defaults::angleDifference(segment.trajectory.back().getYaw(),
                                         info.cached_end_yaw)) <=
      kTrajectoryMatchTolerance;
  return same_size && same_start && same_end && same_yaw;
}

double ProgressEvaluator::computeRecentPositionPenalty(
    const Eigen::Vector3d& endpoint) const {
  if (recent_positions_.empty() || p_proximity_penalty_distance_ <= 0.0) {
    return 0.0;
  }

  const double sigma_sq =
      p_proximity_penalty_distance_ * p_proximity_penalty_distance_;
  double penalty = 0.0;
  for (const Eigen::Vector3d& position : recent_positions_) {
    const double dist_sq = (endpoint - position).squaredNorm();
    penalty += std::exp(-0.5 * dist_sq / sigma_sq);
  }
  return penalty;
}

void ProgressEvaluator::appendRecentPosition(const Eigen::Vector3d& position) {
  if (!recent_positions_.empty()) {
    if ((recent_positions_.back() - position).norm() <= p_selection_epsilon_) {
      return;
    }
  }
  recent_positions_.push_back(position);
  while (static_cast<int>(recent_positions_.size()) > p_recent_position_count_) {
    recent_positions_.pop_front();
  }
}

void ProgressEvaluator::appendRecentObservation(const ProgressInfo& info) {
  if (p_recent_observation_frames_ <= 0) {
    return;
  }

  ObservationFrame frame;
  frame.voxels.reserve(info.visible_voxels.size());
  std::unordered_set<VoxelKey, VoxelKeyHash> counted_voxels;
  for (const Eigen::Vector3d& voxel : info.visible_voxels) {
    const VoxelKey key = voxelToKey(voxel);
    if (!counted_voxels.insert(key).second) {
      continue;
    }
    frame.voxels.push_back(key);
    ++recent_voxel_counts_[key];
  }
  recent_observation_frames_.push_back(frame);

  while (static_cast<int>(recent_observation_frames_.size()) >
         p_recent_observation_frames_) {
    for (const VoxelKey& key : recent_observation_frames_.front().voxels) {
      auto it = recent_voxel_counts_.find(key);
      if (it == recent_voxel_counts_.end()) {
        continue;
      }
      --(it->second);
      if (it->second <= 0) {
        recent_voxel_counts_.erase(it);
      }
    }
    recent_observation_frames_.pop_front();
  }
}

void ProgressEvaluator::appendRecentNewArea(double score) {
  if (p_stuck_window_size_ <= 0) {
    return;
  }

  recent_new_area_scores_.push_back(score);
  while (static_cast<int>(recent_new_area_scores_.size()) >
         p_stuck_window_size_) {
    recent_new_area_scores_.pop_front();
  }
}

void ProgressEvaluator::updateStuckState() {
  if (p_stuck_window_size_ <= 0 || p_stuck_boost_duration_ <= 0 ||
      static_cast<int>(recent_new_area_scores_.size()) < p_stuck_window_size_) {
    return;
  }

  double average_new_area = 0.0;
  for (double score : recent_new_area_scores_) {
    average_new_area += score;
  }
  average_new_area /= static_cast<double>(recent_new_area_scores_.size());

  if (average_new_area <= p_stuck_min_average_new_area_) {
    stuck_boost_remaining_ = p_stuck_boost_duration_;
    requestStuckModeSamplingOverride();
    if (p_log_selected_progress_) {
      std::ostringstream stream;
      stream << "ProgressEvaluator detected low progress (avg new area "
             << std::fixed << std::setprecision(2) << average_new_area
             << "), temporarily boosting exploration pressure.";
      planner_.printInfo(stream.str());
    }
  }
}

void ProgressEvaluator::requestStuckModeSamplingOverride() const {
  if (!p_debug_stuck_force_global_sampling_ ||
      p_debug_stuck_forced_global_expansions_ <= 0) {
    return;
  }
  planner_.printWarning(
      "ProgressEvaluator stuck-mode sampling override is disabled in the "
      "current baseline planner.");
}

bool ProgressEvaluator::isStuckBoostActive() const {
  return stuck_boost_remaining_ > 0;
}

double ProgressEvaluator::getNewAreaWeight() const {
  if (!isStuckBoostActive()) {
    return p_weight_new_area_;
  }
  return p_weight_new_area_ * p_stuck_new_area_multiplier_;
}

double ProgressEvaluator::getRevisitWeight() const {
  if (!isStuckBoostActive()) {
    return p_weight_revisit_;
  }
  return p_weight_revisit_ * p_stuck_revisit_multiplier_;
}

double ProgressEvaluator::getProximityWeight() const {
  if (!isStuckBoostActive()) {
    return p_weight_proximity_;
  }
  return p_weight_proximity_ * p_stuck_proximity_multiplier_;
}

double ProgressEvaluator::computeSelectionScore(
    const TrajectorySegment& segment) const {
  double score = segment.value;
  for (const auto& child : segment.children) {
    score = std::max(score, computeSelectionScore(*child));
  }
  return score;
}

bool ProgressEvaluator::isRecentlyRejectedPosition(
    const Eigen::Vector3d& endpoint) const {
  if (!p_debug_enable_recent_region_reject_ ||
      p_debug_recent_position_reject_radius_ <= 0.0) {
    return false;
  }

  for (const Eigen::Vector3d& position : recent_positions_) {
    if ((endpoint - position).norm() <= p_debug_recent_position_reject_radius_) {
      return true;
    }
  }
  return false;
}

bool ProgressEvaluator::isOverlapRejected(const ProgressInfo& info) const {
  if (!p_debug_enable_recent_region_reject_ ||
      p_debug_recent_overlap_reject_threshold_ < 0.0) {
    return false;
  }

  if (p_debug_recent_overlap_reject_threshold_ <= 1.0) {
    return info.revisit_overlap_ratio >
           p_debug_recent_overlap_reject_threshold_;
  }
  return info.revisit_overlap_score >
         p_debug_recent_overlap_reject_threshold_;
}

bool ProgressEvaluator::isMinProgressRejected(const ProgressInfo& info) const {
  if (!p_debug_enable_min_progress_gate_) {
    return false;
  }

  return info.new_area_score < p_debug_min_new_area_threshold_ &&
         info.frontier_bonus_score < p_debug_min_frontier_bonus_threshold_;
}

bool ProgressEvaluator::refreshSegmentGainAndCost(
    TrajectorySegment* segment, const std::string& reason,
    bool prefer_cached_visible_set) {
  bool used_cached_visible_set = false;
  ProgressInfo* info = getProgressInfo(segment);
  if (prefer_cached_visible_set && info &&
      trajectoryMatchesStoredInfo(*segment, *info)) {
    computeGainFromVisibleVoxels(segment);
    used_cached_visible_set = true;
  } else {
    computeGain(segment);
  }

  TrajectoryEvaluator::computeCost(segment);

  info = getProgressInfo(segment);
  if (info) {
    info->debug_recomputed_using_cached_visible_set = used_cached_visible_set;
    info->debug_last_recomputed_selection_cycle = current_selection_cycle_id_;
    info->debug_last_recompute_reason = reason;
  }
  return used_cached_visible_set;
}

void ProgressEvaluator::refreshTreeGainsAndCosts(
    TrajectorySegment* root, const std::string& reason,
    bool prefer_cached_visible_set) {
  if (!root) {
    return;
  }

  refreshSegmentGainAndCost(root, reason, prefer_cached_visible_set);
  for (auto& child : root->children) {
    refreshTreeGainsAndCosts(child.get(), reason, prefer_cached_visible_set);
  }
}

void ProgressEvaluator::refreshTreeValues(TrajectorySegment* root) {
  if (!root) {
    return;
  }

  TrajectoryEvaluator::computeValue(root);
  for (auto& child : root->children) {
    refreshTreeValues(child.get());
  }
}

ProgressEvaluator::CandidateDiagnostics
ProgressEvaluator::buildCandidateDiagnostics(const TrajectorySegment& segment,
                                             int index) const {
  CandidateDiagnostics diagnostics;
  diagnostics.index = index;
  diagnostics.endpoint = segment.trajectory.back().position_W;
  diagnostics.selection_score = computeSelectionScore(segment);
  diagnostics.gain = segment.gain;
  diagnostics.cost = segment.cost;
  diagnostics.value = segment.value;

  const ProgressInfo* info = getProgressInfo(segment);
  if (!info) {
    return diagnostics;
  }

  diagnostics.new_area_score = info->new_area_score;
  diagnostics.frontier_bonus_score = info->frontier_bonus_score;
  diagnostics.revisit_overlap_score = info->revisit_overlap_score;
  diagnostics.revisit_overlap_ratio = info->revisit_overlap_ratio;
  diagnostics.recent_position_penalty = info->recent_position_penalty;
  diagnostics.stuck_boost_active = info->stuck_boost_active;
  diagnostics.recomputed_this_selection =
      info->debug_last_recomputed_selection_cycle == current_selection_cycle_id_;
  diagnostics.recomputed_using_cached_visible_set =
      info->debug_recomputed_using_cached_visible_set;
  diagnostics.last_recompute_reason = info->debug_last_recompute_reason;
  diagnostics.reject_recent_position =
      isRecentlyRejectedPosition(diagnostics.endpoint);
  diagnostics.reject_recent_overlap = isOverlapRejected(*info);
  diagnostics.reject_min_progress = isMinProgressRejected(*info);
  diagnostics.selectable = !(diagnostics.reject_recent_position ||
                             diagnostics.reject_recent_overlap ||
                             diagnostics.reject_min_progress);
  return diagnostics;
}

int ProgressEvaluator::chooseBestCandidateIndex(
    const std::vector<CandidateDiagnostics>& candidates,
    bool only_selectable) const {
  std::vector<int> maxima;
  double best_score = std::numeric_limits<double>::lowest();
  for (const CandidateDiagnostics& candidate : candidates) {
    if (only_selectable && !candidate.selectable) {
      continue;
    }
    if (candidate.selection_score > best_score) {
      best_score = candidate.selection_score;
      maxima.clear();
      maxima.push_back(candidate.index);
    } else if (candidate.selection_score == best_score) {
      maxima.push_back(candidate.index);
    }
  }

  if (maxima.empty()) {
    return -1;
  }
  std::random_shuffle(maxima.begin(), maxima.end());
  return maxima.front();
}

void ProgressEvaluator::logTopCandidates(
    const std::vector<CandidateDiagnostics>& candidates) const {
  if (p_debug_top_candidate_count_ <= 0 || candidates.empty()) {
    return;
  }

  std::vector<CandidateDiagnostics> sorted_candidates = candidates;
  std::sort(sorted_candidates.begin(), sorted_candidates.end(),
            [](const CandidateDiagnostics& a, const CandidateDiagnostics& b) {
              return a.selection_score > b.selection_score;
            });

  std::ostringstream stream;
  stream << "ProgressEvaluator top candidates:";
  const int count = std::min(
      static_cast<int>(sorted_candidates.size()), p_debug_top_candidate_count_);
  for (int i = 0; i < count; ++i) {
    const CandidateDiagnostics& candidate = sorted_candidates[i];
    stream << "\n  [" << candidate.index << "] pos=(" << std::fixed
           << std::setprecision(2) << candidate.endpoint.x() << ", "
           << candidate.endpoint.y() << ", " << candidate.endpoint.z() << ")"
           << " new=" << std::setprecision(1) << candidate.new_area_score
           << " front=" << candidate.frontier_bonus_score
           << " revisit=" << candidate.revisit_overlap_score
           << " overlap_ratio=" << std::setprecision(2)
           << candidate.revisit_overlap_ratio
           << " prox=" << std::setprecision(1)
           << candidate.recent_position_penalty
           << " gain=" << candidate.gain
           << " cost=" << candidate.cost
           << " value=" << candidate.value
           << " score=" << candidate.selection_score
           << " stuck=" << (candidate.stuck_boost_active ? "yes" : "no")
           << " recomputed="
           << (candidate.recomputed_this_selection ? "yes" : "no")
           << " cache_hit="
           << (candidate.recomputed_using_cached_visible_set ? "yes" : "no")
           << " reason=" << candidate.last_recompute_reason
           << " selectable=" << (candidate.selectable ? "yes" : "no");
    if (!candidate.selectable) {
      stream << " reject=";
      bool wrote_reason = false;
      if (candidate.reject_recent_position) {
        stream << "recent_position";
        wrote_reason = true;
      }
      if (candidate.reject_recent_overlap) {
        stream << (wrote_reason ? "+" : "") << "recent_overlap";
        wrote_reason = true;
      }
      if (candidate.reject_min_progress) {
        stream << (wrote_reason ? "+" : "") << "min_progress";
      }
    }
  }
  planner_.printInfo(stream.str());
}

void ProgressEvaluator::logSelection(const TrajectorySegment& segment,
                                     const ProgressInfo& info) const {
  const bool recomputed_this_selection =
      info.debug_last_recomputed_selection_cycle == current_selection_cycle_id_;
  std::ostringstream stream;
  stream << "ProgressEvaluator selected endpoint ["
         << std::fixed << std::setprecision(2)
         << segment.trajectory.back().position_W.x() << ", "
         << segment.trajectory.back().position_W.y() << ", "
         << segment.trajectory.back().position_W.z() << "]"
         << " new=" << std::setprecision(1) << info.new_area_score
         << " frontier=" << info.frontier_bonus_score
         << " revisit=" << info.revisit_overlap_score
         << " overlap_ratio=" << std::setprecision(2)
         << info.revisit_overlap_ratio
         << " proximity=" << std::setprecision(1)
         << info.recent_position_penalty
         << " gain=" << info.progress_gain
         << " cost=" << segment.cost
         << " value=" << segment.value
         << " stuck=" << (info.stuck_boost_active ? "yes" : "no")
         << " recomputed=" << (recomputed_this_selection ? "yes" : "no")
         << " cache_hit="
         << (info.debug_recomputed_using_cached_visible_set ? "yes" : "no")
         << " reason=" << info.debug_last_recompute_reason;
  planner_.printInfo(stream.str());
}

}  // namespace trajectory_evaluator
}  // namespace active_3d_planning
