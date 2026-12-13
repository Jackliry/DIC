#include "hybrid_sequence_propagation.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace seqdic
{
namespace
{
struct ReliableSeed
{
    cv::Point2d position{0.0, 0.0}; // 种子在首帧中的固定坐标，用于条带内的邻近查找。
    cv::Point2d total_displacement{0.0, 0.0}; // 首帧到当前帧的累计位移，用作下一点的初值。
};

// 只有成功、位移和 ZNCC 均有限且达到序列阈值的匹配，才能更新传播状态或成为邻居种子。
bool accepts(const SequenceConfig& config, const MatchResult& result)
{
    return result.success
        && std::isfinite(result.displacement.x)
        && std::isfinite(result.displacement.y)
        && std::isfinite(result.zncc)
        && result.zncc >= config.zncc_threshold;
}

// Same 10 px neighborhood and insertion-order tie break as the linear scan.
class ReliableSeeds
{
public:
    explicit ReliableSeeds(std::size_t capacity)
    {
        m_seeds.reserve(capacity);
    }

    void append(cv::Point2d position, cv::Point2d displacement)
    {
        if (const auto cell = cellFor(position))
            m_cells[cellKey(cell->x, cell->y)].push_back(m_seeds.size());
        m_seeds.push_back({position, displacement});
    }

    cv::Point2d nearest(cv::Point2d position, cv::Point2d fallback) const
    {
        double bestDistance = kRadius * kRadius;
        std::size_t best = m_seeds.size();
        const auto consider = [&](std::size_t index) {
            const cv::Point2d delta = position - m_seeds[index].position;
            const double distance = delta.dot(delta);
            if (distance < bestDistance || (distance == bestDistance && index < best)) {
                best = index;
                bestDistance = distance;
            }
        };
        if (const auto cell = cellFor(position)) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const auto nearby = m_cells.find(cellKey(cell->x + dx, cell->y + dy));
                    if (nearby != m_cells.end()) {
                        for (std::size_t index : nearby->second)
                            consider(index);
                    }
                }
            }
        } else {
            for (std::size_t index = 0; index < m_seeds.size(); ++index)
                consider(index);
        }
        return best == m_seeds.size() ? fallback : m_seeds[best].total_displacement;
    }

private:
    static constexpr double kRadius = 10.0;

    static std::optional<cv::Point> cellFor(cv::Point2d position)
    {
        const double x = std::floor(position.x / kRadius);
        const double y = std::floor(position.y / kRadius);
        constexpr double limit = std::numeric_limits<int>::max() / 2.0;
        if (!(std::abs(x) <= limit && std::abs(y) <= limit))
            return std::nullopt;
        return cv::Point(static_cast<int>(x), static_cast<int>(y));
    }

    static std::uint64_t cellKey(int x, int y)
    {
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(y)) << 32)
             | static_cast<std::uint32_t>(x);
    }

    std::vector<ReliableSeed> m_seeds;
    std::unordered_map<std::uint64_t, std::vector<std::size_t>> m_cells;
};

// 失败点保留上一次已知的总位移和位置；结果标记为 Failed，且不会进入可靠种子列表。
HybridFramePointMatch failedMatch(
    std::size_t point_index,
    const PointState& state,
    const MatchResult& match)
{
    HybridFramePointMatch out;
    out.point_index = point_index;
    out.mode = MatchMode::Failed;
    out.match = match.success ? MatchResult::failure(match.zncc) : match;
    out.total_displacement = state.total_displacement;
    out.current_position = state.current_position;
    out.success = false;
    return out;
}
} // namespace

std::vector<HybridFramePointMatch> runHybridPropagationStrip(
    const SequenceConfig& config,
    const std::vector<PointState>& states,
    const std::vector<std::size_t>& point_indices,
    const HybridPropagationCallbacks& callbacks)
{
    // 两个回调分别对应首帧绝对匹配和上一帧增量补救，缺一不可。
    if (!callbacks.match_first || !callbacks.rescue_previous)
    {
        throw std::invalid_argument("hybrid propagation callbacks must be set");
    }

    std::vector<HybridFramePointMatch> results;
    results.reserve(point_indices.size());
    // 种子只在当前条带内维护；条带之间不共享可变状态，因此可安全并行。
    ReliableSeeds reliableSeeds(point_indices.size());
    // 成功和失败都写入一个结果并触发回调；取消发生在点之间时，剩余点没有结果。
    auto recordResult =
        [&](HybridFramePointMatch result)
    {
        results.push_back(std::move(result));
        if (callbacks.point_completed)
        {
            callbacks.point_completed();
        }
    };

    // 保持传入索引顺序，使上层构造的空间条带局部性直接决定种子传播顺序。
    for (const std::size_t point_index : point_indices)
    {
        if (dic::common::isCancellationRequested(callbacks.cancellation))
        {
            break;
        }

        if (point_index >= states.size())
        {
            throw std::out_of_range("hybrid propagation point index is out of range");
        }

        const PointState& state = states[point_index];
        // 优先使用条带内邻近可靠点；没有邻居时回退到该点上次成功的绝对位移。
        const cv::Point2d seed_total = reliableSeeds.nearest(
            state.initial_position, state.previous_absolute_displacement);

        // 首帧路径直接产生首帧到当前帧的绝对位移；通过阈值后立即成为后续点的种子。
        const MatchResult first_match =
            callbacks.match_first(point_index, state, seed_total);
        if (accepts(config, first_match))
        {
            HybridFramePointMatch out;
            out.point_index = point_index;
            out.mode = MatchMode::FirstFrame;
            out.match = first_match;
            out.total_displacement = first_match.displacement;
            out.current_position = state.initial_position + out.total_displacement;
            out.success = true;
            reliableSeeds.append(state.initial_position, out.total_displacement);
            recordResult(std::move(out));
            continue;
        }

        // 仅在绝对匹配失败且上一帧可信时执行增量补救，以保持时间连续性。
        if (state.has_successful_previous)
        {
            const MatchResult rescue_match =
                callbacks.rescue_previous(point_index, state);
            if (accepts(config, rescue_match))
            {
                HybridFramePointMatch out;
                out.point_index = point_index;
                out.mode = MatchMode::PreviousFrameRescue;
                out.match = rescue_match;
                out.total_displacement =
                    state.total_displacement + rescue_match.displacement;
                out.current_position =
                    state.current_position + rescue_match.displacement;
                out.success = true;
                reliableSeeds.append(state.initial_position, out.total_displacement);
                recordResult(std::move(out));
                continue;
            }

            recordResult(failedMatch(point_index, state, rescue_match));
            continue;
        }

        recordResult(failedMatch(
            point_index,
            state,
            MatchResult::failure(first_match.zncc)));
    }

    return results;
}

} // namespace seqdic
