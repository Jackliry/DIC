#pragma once

#include "algorithm/dic3d/sequence3d_types.h"

#include <algorithm>
#include <cstdint>

namespace dic::sequence3d {

// 三次二维匹配的计划总量。参考是 N 个点对一帧，左右跟踪各是 N 个点乘 F 帧。
// 只发布 total。completed 和 state 仍由各阶段自己的开工和按点累加维护。
inline void publishMatchWorkTotals(Sequence3DProgress* progress,
                                    std::uint64_t pointCount,
                                    std::uint64_t frameCount)
{
    if (!progress)
        return;
    const std::uint64_t temporal = pointCount * frameCount;
    progress->referenceStereo.total.store(pointCount, std::memory_order_relaxed);
    progress->leftTracking.total.store(temporal, std::memory_order_relaxed);
    progress->rightTracking.total.store(temporal, std::memory_order_relaxed);
}

// 全场进度条的唯一换算。阶段来回切换不参与计算，所以右跟踪期间的重建阶段不会把条甩到末尾。
inline int sequenceMatchWorkPercent(const Sequence3DProgress& progress)
{
    const auto phase = static_cast<Sequence3DPhase>(
        progress.phase.load(std::memory_order_acquire));
    if (phase == Sequence3DPhase::Finished)
        return 100;

    const auto clampedCompleted = [](const dic::common::DicProgress& counter) {
        const std::uint64_t total = counter.total.load(std::memory_order_relaxed);
        std::uint64_t completed = counter.completed.load(std::memory_order_relaxed);
        if (completed > total)
            completed = total;
        return std::pair<std::uint64_t, std::uint64_t>{completed, total};
    };

    const auto reference = clampedCompleted(progress.referenceStereo);
    const auto left = clampedCompleted(progress.leftTracking);
    const auto right = clampedCompleted(progress.rightTracking);
    const std::uint64_t done = reference.first + left.first + right.first;
    const std::uint64_t total = reference.second + left.second + right.second;
    if (total == 0 || done == 0)
        return 0;

    const std::uint64_t percent = done * 100 / total;
    if (percent >= 100)
        return 99;
    return static_cast<int>(percent);
}

} // namespace dic::sequence3d
