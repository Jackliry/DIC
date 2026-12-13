#pragma once

#include "sequence_dic_analyzer.h"

#include <functional>
#include <vector>

namespace seqdic
{

// 条带级传播器的依赖注入接口。调用方提供首帧绝对匹配、上一帧增量补救、
// 点完成回调以及可选的协作式取消令牌；传播器本身不拥有这些对象。
struct HybridPropagationCallbacks
{
    std::function<MatchResult(
        std::size_t point_index,
        const PointState& state,
        cv::Point2d seed_total_displacement)> match_first; // 相对首帧匹配；输入是邻近可靠点预测的总位移。

    std::function<MatchResult(
        std::size_t point_index,
        const PointState& state)> rescue_previous; // 绝对匹配失败且有历史状态时执行相对前帧的增量补救。

    PointCompletionCallback point_completed; // 每个点写入结果后调用一次；取消导致未处理的点不会回调。
    dic::common::DicCancellationToken* cancellation = nullptr; // 非空时在点之间检查协作式停止信号。
};

// 在一个空间条带内按 point_indices 的顺序传播可靠种子。
// 每个已接受的匹配才会成为后续点的种子；取消时返回已处理前缀，
// 因而调用方若要求整帧一致性，应把取消视为整帧失败而不是部分成功。
std::vector<HybridFramePointMatch> runHybridPropagationStrip(
    const SequenceConfig& config,
    const std::vector<PointState>& states,
    const std::vector<std::size_t>& point_indices,
    const HybridPropagationCallbacks& callbacks);

} // namespace seqdic
