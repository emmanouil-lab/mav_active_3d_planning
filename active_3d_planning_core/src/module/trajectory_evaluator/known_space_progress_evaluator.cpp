#include "active_3d_planning_core/module/trajectory_evaluator/known_space_progress_evaluator.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <unordered_set>

#include "active_3d_planning_core/map/occupancy_map.h"

namespace active_3d_planning {
namespace trajectory_evaluator {

namespace {

double currentSteadyTimeSec() {
  const auto now = std::chrono::steady_clock::now().time_since_epoch();
  return std::chrono::duration_cast<std::chrono::duration<double>>(now).count();
}

}  // namespace

ModuleFactoryRegistry::Registration<KnownSpaceProgressEvaluator>
    KnownSpaceProgressEvaluator::registration("KnownSpaceProgressEvaluator");

KnownSpaceProgressEvaluator::KnownSpaceProgressEvaluator(PlannerI& planner)
    : TrajectoryEvaluator(planner),
      map_(nullptr),
      c_voxel_size_(0.0),
      current_selection_cycle_id_(0u) {}

std::size_t KnownSpaceProgressEvaluator::VoxelKeyHash::operator()(
    const VoxelKey& key) const {
  std::size_t seed = 0u;
  seed ^= std::hash<int>()(key.x) + 0x9e3779b9 + (seed << 6u) + (seed >> 2u);
  seed ^= std::hash<int>()(key.y) + 0x9e3779b9 + (seed << 6u) + (seed >> 2u);
  seed ^= std::hash<int>()(key.z) + 0x9e3779b9 + (seed << 6u) + (seed >> 2u);
  return seed;
}

void KnownSpaceProgressEvaluator::setupFromParamMap(Module::ParamMap* param_map) {
  setParam<double>(param_map, "weight_progress", &p_weight_progress_, 1.0);
  setParam<double>(param_map, "weight_recent_region_revisit",
                   &p_weight_recent_region_revisit_, 1.4);
  setParam<double>(param_map, "weight_branch_self_overlap",
                   &p_weight_branch_self_overlap_, 2.0);
  setParam<double>(param_map, "weight_recent_endpoint_proximity",
                   &p_weight_recent_endpoint_proximity_, 4.0);
  setParam<int>(param_map, "recent_path_segment_count",
                &p_recent_path_segment_count_, 6);
  setParam<int>(param_map, "recent_position_count", &p_recent_position_count_,
                8);
  setParam<double>(param_map, "recent_endpoint_penalty_distance",
                   &p_recent_endpoint_penalty_distance_, 1.5);
  setParam<double>(param_map, "recent_region_revisit_radius",
                   &p_recent_region_revisit_radius_, 0.0);
  setParam<double>(param_map, "recent_region_revisit_time_window_sec",
                   &p_recent_region_revisit_time_window_sec_, 0.0);
  setParam<double>(param_map, "selection_epsilon", &p_selection_epsilon_, 0.05);
  setParam<bool>(param_map, "force_recompute_before_selection",
                 &p_force_recompute_before_selection_, true);
  setParam<bool>(param_map, "log_selected_branch", &p_log_selected_branch_,
                 true);
  setParam<bool>(param_map, "log_top_candidates", &p_log_top_candidates_,
                 true);
  setParam<int>(param_map, "top_candidate_count", &p_top_candidate_count_, 5);

  setParam<bool>(param_map, "enable_recent_endpoint_reject",
                 &p_enable_recent_endpoint_reject_, false);
  setParam<double>(param_map, "recent_endpoint_reject_radius",
                   &p_recent_endpoint_reject_radius_, 0.8);
  setParam<bool>(param_map, "enable_recent_region_overlap_reject",
                 &p_enable_recent_region_overlap_reject_, false);
  setParam<double>(param_map, "recent_region_overlap_reject_threshold",
                   &p_recent_region_overlap_reject_threshold_, 0.7);

  map_ = dynamic_cast<map::OccupancyMap*>(&(planner_.getMap()));
  if (!map_) {
    planner_.printError(
        "'KnownSpaceProgressEvaluator' requires a map of type "
        "'OccupancyMap'!");
  } else {
    c_voxel_size_ = map_->getVoxelSize();
  }

  TrajectoryEvaluator::setupFromParamMap(param_map);
}

KnownSpaceProgressEvaluator::KnownSpaceProgressInfo*
KnownSpaceProgressEvaluator::getInfo(TrajectorySegment* segment) const {
  if (!segment) {
    return nullptr;
  }
  KnownSpaceProgressInfo* info = nullptr;
  if (segment->info) {
    info = dynamic_cast<KnownSpaceProgressInfo*>(segment->info.get());
  }
  if (!info) {
    segment->info.reset(new KnownSpaceProgressInfo());
    info = dynamic_cast<KnownSpaceProgressInfo*>(segment->info.get());
  }
  return info;
}

const KnownSpaceProgressEvaluator::KnownSpaceProgressInfo*
KnownSpaceProgressEvaluator::getInfo(const TrajectorySegment& segment) const {
  if (!segment.info) {
    return nullptr;
  }
  return dynamic_cast<const KnownSpaceProgressInfo*>(segment.info.get());
}

KnownSpaceProgressEvaluator::VoxelKey KnownSpaceProgressEvaluator::voxelToKey(
    const Eigen::Vector3d& point) const {
  VoxelKey key;
  const double voxel_size = c_voxel_size_ > 0.0 ? c_voxel_size_ : 1.0;
  key.x = static_cast<int>(std::llround(point.x() / voxel_size));
  key.y = static_cast<int>(std::llround(point.y() / voxel_size));
  key.z = static_cast<int>(std::llround(point.z() / voxel_size));
  return key;
}

void KnownSpaceProgressEvaluator::rebuildPathCache(TrajectorySegment* segment) const {
  KnownSpaceProgressInfo* info = getInfo(segment);
  if (!info) {
    return;
  }

  info->path_voxel_keys.clear();
  info->path_voxel_centers.clear();
  info->progress_voxels.clear();
  info->recent_overlap_voxels.clear();
  info->branch_overlap_voxels.clear();
  info->known_space_progress = 0.0;
  info->recent_region_revisit_penalty = 0.0;
  info->branch_self_overlap_penalty = 0.0;
  info->recent_endpoint_proximity_penalty = 0.0;
  info->recent_region_overlap_ratio = 0.0;
  info->known_space_gain = 0.0;
  info->free_path_voxel_count = 0;
  info->unique_progress_voxel_count = 0;
  info->recent_region_overlap_count = 0;
  info->branch_self_overlap_count = 0;

  if (!segment || !map_ || segment->trajectory.empty()) {
    return;
  }

  std::unordered_set<VoxelKey, VoxelKeyHash> unique_voxels;
  for (const EigenTrajectoryPoint& point : segment->trajectory) {
    Eigen::Vector3d center = point.position_W;
    map_->getVoxelCenter(&center, point.position_W);
    if (bounding_volume_ && !bounding_volume_->contains(center)) {
      continue;
    }
    if (map_->getVoxelState(center) != map::OccupancyMap::FREE) {
      continue;
    }
    const VoxelKey key = voxelToKey(center);
    if (!unique_voxels.insert(key).second) {
      continue;
    }
    info->path_voxel_keys.push_back(key);
    info->path_voxel_centers.push_back(center);
  }
}

void KnownSpaceProgressEvaluator::buildAncestorPathSet(
    TrajectorySegment* parent,
    std::unordered_set<VoxelKey, VoxelKeyHash>* ancestor_keys) const {
  if (!ancestor_keys) {
    return;
  }

  while (parent) {
    rebuildPathCache(parent);
    const KnownSpaceProgressInfo* info = getInfo(*parent);
    if (info) {
      ancestor_keys->insert(info->path_voxel_keys.begin(),
                            info->path_voxel_keys.end());
    }
    parent = parent->parent;
  }
}

double KnownSpaceProgressEvaluator::computeRecentEndpointProximityPenalty(
    const Eigen::Vector3d& endpoint) const {
  if (recent_positions_.empty() || p_recent_endpoint_penalty_distance_ <= 0.0) {
    return 0.0;
  }

  const double sigma_sq = p_recent_endpoint_penalty_distance_ *
                          p_recent_endpoint_penalty_distance_;
  double penalty = 0.0;
  for (const Eigen::Vector3d& position : recent_positions_) {
    const double dist_sq = (endpoint - position).squaredNorm();
    penalty += std::exp(-0.5 * dist_sq / sigma_sq);
  }
  return penalty;
}

void KnownSpaceProgressEvaluator::pruneRecentTraversalFrames(double now_sec) {
  const bool use_time_window = useSpatialTemporalRecentRegionPenalty();
  while (!recent_traversal_frames_.empty()) {
    const TraversalFrame& oldest = recent_traversal_frames_.front();
    const bool expired_by_time =
        use_time_window &&
        (now_sec - oldest.inserted_at_sec >
         p_recent_region_revisit_time_window_sec_);
    const bool expired_by_count =
        !use_time_window && p_recent_path_segment_count_ > 0 &&
        static_cast<int>(recent_traversal_frames_.size()) >
            p_recent_path_segment_count_;
    if (!expired_by_time && !expired_by_count) {
      break;
    }

    for (const VoxelKey& key : oldest.voxels) {
      auto it = recent_region_counts_.find(key);
      if (it == recent_region_counts_.end()) {
        continue;
      }
      --(it->second);
      if (it->second <= 0) {
        recent_region_counts_.erase(it);
      }
    }
    recent_traversal_frames_.pop_front();
  }
}

bool KnownSpaceProgressEvaluator::useSpatialTemporalRecentRegionPenalty() const {
  return p_recent_region_revisit_radius_ > 0.0 &&
         p_recent_region_revisit_time_window_sec_ > 0.0;
}

bool KnownSpaceProgressEvaluator::isInsideRecentVisitedRegion(
    const Eigen::Vector3d& point) const {
  if (!useSpatialTemporalRecentRegionPenalty() ||
      recent_traversal_frames_.empty()) {
    return false;
  }

  const double radius_sq =
      p_recent_region_revisit_radius_ * p_recent_region_revisit_radius_;
  for (const TraversalFrame& frame : recent_traversal_frames_) {
    for (const Eigen::Vector3d& center : frame.centers) {
      if ((point - center).squaredNorm() <= radius_sq) {
        return true;
      }
    }
  }
  return false;
}

bool KnownSpaceProgressEvaluator::computeGain(TrajectorySegment* traj_in) {
  if (!traj_in) {
    return false;
  }

  traj_in->gain = 0.0;
  pruneRecentTraversalFrames(currentSteadyTimeSec());
  rebuildPathCache(traj_in);
  KnownSpaceProgressInfo* info = getInfo(traj_in);
  if (!info || traj_in->trajectory.empty()) {
    return false;
  }

  std::unordered_set<VoxelKey, VoxelKeyHash> ancestor_keys;
  buildAncestorPathSet(traj_in->parent, &ancestor_keys);

  for (std::size_t i = 0; i < info->path_voxel_keys.size(); ++i) {
    const VoxelKey& key = info->path_voxel_keys[i];
    const Eigen::Vector3d& center = info->path_voxel_centers[i];
    const bool overlaps_branch = ancestor_keys.find(key) != ancestor_keys.end();
    const bool overlaps_recent =
        useSpatialTemporalRecentRegionPenalty()
            ? isInsideRecentVisitedRegion(center)
            : (recent_region_counts_.find(key) != recent_region_counts_.end());

    if (overlaps_branch) {
      ++info->branch_self_overlap_count;
      info->branch_overlap_voxels.push_back(center);
    } else {
      ++info->unique_progress_voxel_count;
      info->progress_voxels.push_back(center);
    }

    if (overlaps_recent) {
      ++info->recent_region_overlap_count;
      info->recent_overlap_voxels.push_back(center);
    }
  }

  info->free_path_voxel_count = static_cast<int>(info->path_voxel_keys.size());
  info->known_space_progress =
      static_cast<double>(info->unique_progress_voxel_count) * c_voxel_size_;
  info->recent_region_revisit_penalty =
      static_cast<double>(info->recent_region_overlap_count) * c_voxel_size_;
  info->branch_self_overlap_penalty =
      static_cast<double>(info->branch_self_overlap_count) * c_voxel_size_;
  if (info->free_path_voxel_count > 0) {
    info->recent_region_overlap_ratio =
        static_cast<double>(info->recent_region_overlap_count) /
        static_cast<double>(info->free_path_voxel_count);
  }
  info->recent_endpoint_proximity_penalty =
      computeRecentEndpointProximityPenalty(
          traj_in->trajectory.back().position_W);

  info->known_space_gain =
      p_weight_progress_ * info->known_space_progress -
      p_weight_recent_region_revisit_ * info->recent_region_revisit_penalty -
      p_weight_branch_self_overlap_ * info->branch_self_overlap_penalty -
      p_weight_recent_endpoint_proximity_ *
          info->recent_endpoint_proximity_penalty;
  traj_in->gain = info->known_space_gain;
  return true;
}

void KnownSpaceProgressEvaluator::appendRecentPosition(
    const Eigen::Vector3d& position) {
  if (!recent_positions_.empty() &&
      (recent_positions_.back() - position).norm() <= p_selection_epsilon_) {
    return;
  }
  recent_positions_.push_back(position);
  while (static_cast<int>(recent_positions_.size()) > p_recent_position_count_) {
    recent_positions_.pop_front();
  }
}

void KnownSpaceProgressEvaluator::appendRecentTraversal(
    const KnownSpaceProgressInfo& info) {
  if (info.path_voxel_keys.empty()) {
    return;
  }
  if (!useSpatialTemporalRecentRegionPenalty() &&
      p_recent_path_segment_count_ <= 0) {
    return;
  }

  TraversalFrame frame;
  frame.voxels = info.path_voxel_keys;
  frame.centers = info.path_voxel_centers;
  frame.inserted_at_sec = currentSteadyTimeSec();
  for (const VoxelKey& key : frame.voxels) {
    ++recent_region_counts_[key];
  }
  recent_traversal_frames_.push_back(frame);
  pruneRecentTraversalFrames(frame.inserted_at_sec);
}

double KnownSpaceProgressEvaluator::computeSelectionScore(
    const TrajectorySegment& segment) const {
  double score = segment.value;
  for (const auto& child : segment.children) {
    score = std::max(score, computeSelectionScore(*child));
  }
  return score;
}

int KnownSpaceProgressEvaluator::computeMaxSubtreeDepth(
    const TrajectorySegment& segment) const {
  int max_depth = 0;
  for (const auto& child : segment.children) {
    max_depth = std::max(max_depth, 1 + computeMaxSubtreeDepth(*child));
  }
  return max_depth;
}

bool KnownSpaceProgressEvaluator::isRecentEndpointRejected(
    const Eigen::Vector3d& endpoint) const {
  if (!p_enable_recent_endpoint_reject_ ||
      p_recent_endpoint_reject_radius_ <= 0.0) {
    return false;
  }

  for (const Eigen::Vector3d& position : recent_positions_) {
    if ((endpoint - position).norm() <= p_recent_endpoint_reject_radius_) {
      return true;
    }
  }
  return false;
}

bool KnownSpaceProgressEvaluator::isRecentRegionOverlapRejected(
    const KnownSpaceProgressInfo& info) const {
  if (!p_enable_recent_region_overlap_reject_ ||
      p_recent_region_overlap_reject_threshold_ < 0.0) {
    return false;
  }
  if (p_recent_region_overlap_reject_threshold_ <= 1.0) {
    return info.recent_region_overlap_ratio >
           p_recent_region_overlap_reject_threshold_;
  }
  return info.recent_region_revisit_penalty >
         p_recent_region_overlap_reject_threshold_;
}

void KnownSpaceProgressEvaluator::refreshSegmentGainAndCost(
    TrajectorySegment* segment, const std::string& reason) {
  computeGain(segment);
  TrajectoryEvaluator::computeCost(segment);
  KnownSpaceProgressInfo* info = getInfo(segment);
  if (info) {
    info->debug_last_recomputed_selection_cycle = current_selection_cycle_id_;
    info->debug_last_recompute_reason = reason;
  }
}

void KnownSpaceProgressEvaluator::refreshTreeGainsAndCosts(
    TrajectorySegment* root, const std::string& reason) {
  if (!root) {
    return;
  }
  refreshSegmentGainAndCost(root, reason);
  for (auto& child : root->children) {
    refreshTreeGainsAndCosts(child.get(), reason);
  }
}

void KnownSpaceProgressEvaluator::refreshTreeValues(TrajectorySegment* root) {
  if (!root) {
    return;
  }
  TrajectoryEvaluator::computeValue(root);
  for (auto& child : root->children) {
    refreshTreeValues(child.get());
  }
}

bool KnownSpaceProgressEvaluator::updateSegment(TrajectorySegment* segment) {
  refreshSegmentGainAndCost(segment, "tree_update");
  TrajectoryEvaluator::computeValue(segment);
  return TrajectoryEvaluator::updateSegment(segment);
}

KnownSpaceProgressEvaluator::CandidateDiagnostics
KnownSpaceProgressEvaluator::buildCandidateDiagnostics(
    const TrajectorySegment& segment, int index) const {
  CandidateDiagnostics diagnostics;
  diagnostics.index = index;
  diagnostics.endpoint = segment.trajectory.empty()
                             ? Eigen::Vector3d::Zero()
                             : segment.trajectory.back().position_W;
  diagnostics.selection_score = computeSelectionScore(segment);
  diagnostics.gain = segment.gain;
  diagnostics.cost = segment.cost;
  diagnostics.value = segment.value;
  diagnostics.max_subtree_depth = computeMaxSubtreeDepth(segment);

  const KnownSpaceProgressInfo* info = getInfo(segment);
  if (!info) {
    return diagnostics;
  }

  diagnostics.known_space_progress = info->known_space_progress;
  diagnostics.recent_region_revisit_penalty =
      info->recent_region_revisit_penalty;
  diagnostics.branch_self_overlap_penalty =
      info->branch_self_overlap_penalty;
  diagnostics.recent_endpoint_proximity_penalty =
      info->recent_endpoint_proximity_penalty;
  diagnostics.recent_region_overlap_ratio = info->recent_region_overlap_ratio;
  diagnostics.recomputed_this_selection =
      info->debug_last_recomputed_selection_cycle == current_selection_cycle_id_;
  diagnostics.last_recompute_reason = info->debug_last_recompute_reason;
  diagnostics.reject_recent_endpoint =
      isRecentEndpointRejected(diagnostics.endpoint);
  diagnostics.reject_recent_overlap = isRecentRegionOverlapRejected(*info);
  diagnostics.selectable = !(diagnostics.reject_recent_endpoint ||
                             diagnostics.reject_recent_overlap);
  return diagnostics;
}

int KnownSpaceProgressEvaluator::chooseBestCandidateIndex(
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

void KnownSpaceProgressEvaluator::logTopCandidates(
    const std::vector<CandidateDiagnostics>& candidates) const {
  if (p_top_candidate_count_ <= 0 || candidates.empty()) {
    return;
  }

  std::vector<CandidateDiagnostics> sorted_candidates = candidates;
  std::sort(sorted_candidates.begin(), sorted_candidates.end(),
            [](const CandidateDiagnostics& a, const CandidateDiagnostics& b) {
              return a.selection_score > b.selection_score;
            });

  const int count =
      std::min(static_cast<int>(sorted_candidates.size()),
               p_top_candidate_count_);
  std::ostringstream stream;
  stream << "KnownSpaceProgressEvaluator top candidates:";
  for (int i = 0; i < count; ++i) {
    const CandidateDiagnostics& candidate = sorted_candidates[i];
    stream << "\n  [" << candidate.index << "] pos=(" << std::fixed
           << std::setprecision(2) << candidate.endpoint.x() << ", "
           << candidate.endpoint.y() << ", " << candidate.endpoint.z() << ")"
           << " progress=" << std::setprecision(2)
           << candidate.known_space_progress
           << " revisit=" << candidate.recent_region_revisit_penalty
           << " loop=" << candidate.branch_self_overlap_penalty
           << " prox=" << candidate.recent_endpoint_proximity_penalty
           << " gain=" << candidate.gain
           << " cost=" << candidate.cost
           << " value=" << candidate.value
           << " score=" << candidate.selection_score
           << " depth=" << candidate.max_subtree_depth
           << " recomputed="
           << (candidate.recomputed_this_selection ? "yes" : "no")
           << " reason=" << candidate.last_recompute_reason
           << " selectable=" << (candidate.selectable ? "yes" : "no");
    if (!candidate.selectable) {
      stream << " reject=";
      bool wrote_reason = false;
      if (candidate.reject_recent_endpoint) {
        stream << "recent_endpoint";
        wrote_reason = true;
      }
      if (candidate.reject_recent_overlap) {
        stream << (wrote_reason ? "+" : "") << "recent_overlap";
      }
    }
  }
  planner_.printInfo(stream.str());
}

int KnownSpaceProgressEvaluator::selectNextBest(TrajectorySegment* traj_in) {
  ++current_selection_cycle_id_;
  pruneRecentTraversalFrames(currentSteadyTimeSec());

  if (p_force_recompute_before_selection_) {
    // This evaluator is history-dependent. Recomputing all gains and then all
    // values ensures root-shift continuity and lets long-horizon branches keep
    // pulling the receding-horizon execution forward.
    for (const auto& child : traj_in->children) {
      refreshTreeGainsAndCosts(child.get(), "select_refresh");
    }
    for (const auto& child : traj_in->children) {
      refreshTreeValues(child.get());
    }
  }

  std::vector<CandidateDiagnostics> candidates;
  candidates.reserve(traj_in->children.size());
  for (int i = 0; i < static_cast<int>(traj_in->children.size()); ++i) {
    candidates.push_back(buildCandidateDiagnostics(*traj_in->children[i], i));
  }

  if (p_log_top_candidates_) {
    logTopCandidates(candidates);
  }

  const bool gating_enabled = p_enable_recent_endpoint_reject_ ||
                              p_enable_recent_region_overlap_reject_;
  if (!gating_enabled) {
    return TrajectoryEvaluator::selectNextBest(traj_in);
  }

  const int valid_choice = chooseBestCandidateIndex(candidates, true);
  if (valid_choice >= 0) {
    return valid_choice;
  }

  planner_.printWarning(
      "KnownSpaceProgressEvaluator: all immediate children failed the recent "
      "region rejection gates, falling back to the baseline selector.");
  return TrajectoryEvaluator::selectNextBest(traj_in);
}

void KnownSpaceProgressEvaluator::postSelectNextBest(TrajectorySegment* traj_in,
                                                     int selected_index) {
  if (!traj_in || selected_index < 0 ||
      selected_index >= static_cast<int>(traj_in->children.size())) {
    return;
  }

  const TrajectorySegment& selected_segment = *traj_in->children[selected_index];
  appendRecentPosition(planner_.getCurrentPosition());
  appendRecentPosition(selected_segment.trajectory.back().position_W);

  const KnownSpaceProgressInfo* info = getInfo(selected_segment);
  if (info) {
    appendRecentTraversal(*info);
    if (p_log_selected_branch_) {
      logSelection(selected_segment, *info);
    }
  }
}

void KnownSpaceProgressEvaluator::visualizeTrajectoryValue(
    VisualizationMarkers* markers, const TrajectorySegment& trajectory) {
  const KnownSpaceProgressInfo* info = getInfo(trajectory);
  if (!markers || !info) {
    return;
  }

  if (!recent_traversal_frames_.empty()) {
    VisualizationMarker marker;
    marker.type = VisualizationMarker::CUBE_LIST;
    marker.scale.x() = c_voxel_size_;
    marker.scale.y() = c_voxel_size_;
    marker.scale.z() = c_voxel_size_;
    for (const TraversalFrame& frame : recent_traversal_frames_) {
      for (const Eigen::Vector3d& center : frame.centers) {
        marker.points.push_back(center);
        Color color;
        color.r = 1.0;
        color.g = 0.55;
        color.b = 0.0;
        color.a = 0.08;
        marker.colors.push_back(color);
      }
    }
    markers->addMarker(marker);
  }

  VisualizationMarker marker;
  marker.type = VisualizationMarker::CUBE_LIST;
  marker.scale.x() = c_voxel_size_;
  marker.scale.y() = c_voxel_size_;
  marker.scale.z() = c_voxel_size_;
  for (const Eigen::Vector3d& voxel : info->progress_voxels) {
    marker.points.push_back(voxel);
    Color color;
    color.r = 0.0;
    color.g = 0.75;
    color.b = 1.0;
    color.a = 0.25;
    marker.colors.push_back(color);
  }
  markers->addMarker(marker);

  marker = VisualizationMarker();
  marker.type = VisualizationMarker::CUBE_LIST;
  marker.scale.x() = c_voxel_size_;
  marker.scale.y() = c_voxel_size_;
  marker.scale.z() = c_voxel_size_;
  for (const Eigen::Vector3d& voxel : info->recent_overlap_voxels) {
    marker.points.push_back(voxel);
    Color color;
    color.r = 1.0;
    color.g = 0.15;
    color.b = 0.15;
    color.a = 0.4;
    marker.colors.push_back(color);
  }
  markers->addMarker(marker);

  marker = VisualizationMarker();
  marker.type = VisualizationMarker::CUBE_LIST;
  marker.scale.x() = c_voxel_size_;
  marker.scale.y() = c_voxel_size_;
  marker.scale.z() = c_voxel_size_;
  for (const Eigen::Vector3d& voxel : info->branch_overlap_voxels) {
    marker.points.push_back(voxel);
    Color color;
    color.r = 0.65;
    color.g = 0.0;
    color.b = 1.0;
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

    if (p_enable_recent_endpoint_reject_ &&
        p_recent_endpoint_reject_radius_ > 0.0) {
      marker = VisualizationMarker();
      marker.type = VisualizationMarker::SPHERE_LIST;
      marker.scale.x() = 2.0 * p_recent_endpoint_reject_radius_;
      marker.scale.y() = 2.0 * p_recent_endpoint_reject_radius_;
      marker.scale.z() = 2.0 * p_recent_endpoint_reject_radius_;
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
  marker.type = VisualizationMarker::LINE_STRIP;
  marker.scale.x() = 0.06;
  marker.color.r = 0.0;
  marker.color.g = 0.85;
  marker.color.b = 0.0;
  marker.color.a = 0.9;
  for (const EigenTrajectoryPoint& point : trajectory.trajectory) {
    marker.points.push_back(point.position_W);
  }
  markers->addMarker(marker);

  marker = VisualizationMarker();
  marker.type = VisualizationMarker::SPHERE;
  marker.scale.x() = 0.24;
  marker.scale.y() = 0.24;
  marker.scale.z() = 0.24;
  marker.position = trajectory.trajectory.back().position_W;
  marker.color.r = 0.0;
  marker.color.g = 0.9;
  marker.color.b = 0.0;
  marker.color.a = 0.95;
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
  stream << std::fixed << std::setprecision(2) << "prog "
         << info->known_space_progress << " rev "
         << info->recent_region_revisit_penalty << " loop "
         << info->branch_self_overlap_penalty << " prox "
         << info->recent_endpoint_proximity_penalty << " gain "
         << info->known_space_gain << " value " << trajectory.value;
  text_marker.text = stream.str();
  markers->addMarker(text_marker);
}

void KnownSpaceProgressEvaluator::logSelection(
    const TrajectorySegment& segment,
    const KnownSpaceProgressInfo& info) const {
  const bool recomputed_this_selection =
      info.debug_last_recomputed_selection_cycle == current_selection_cycle_id_;
  const int depth = computeMaxSubtreeDepth(segment);
  const bool near_recent_motion =
      isRecentEndpointRejected(segment.trajectory.back().position_W);
  std::ostringstream stream;
  stream << "KnownSpaceProgressEvaluator selected endpoint ["
         << std::fixed << std::setprecision(2)
         << segment.trajectory.back().position_W.x() << ", "
         << segment.trajectory.back().position_W.y() << ", "
         << segment.trajectory.back().position_W.z() << "]"
         << " progress=" << std::setprecision(2) << info.known_space_progress
         << " revisit=" << info.recent_region_revisit_penalty
         << " loop=" << info.branch_self_overlap_penalty
         << " proximity=" << info.recent_endpoint_proximity_penalty
         << " gain=" << info.known_space_gain
         << " cost=" << segment.cost
         << " value=" << segment.value
         << " depth=" << depth
         << " deep_continuation=" << (depth > 0 ? "yes" : "no")
         << " near_recent_motion=" << (near_recent_motion ? "yes" : "no")
         << " recomputed=" << (recomputed_this_selection ? "yes" : "no")
         << " reason=" << info.debug_last_recompute_reason;
  planner_.printInfo(stream.str());
}

}  // namespace trajectory_evaluator
}  // namespace active_3d_planning
