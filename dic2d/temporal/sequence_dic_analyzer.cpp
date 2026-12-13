#include "sequence_dic_analyzer.h"

#include <stdexcept>
#include <utility>

namespace seqdic
{

// 构造相对于首帧的成功匹配；位移随后直接写入点的总位移状态。
MatchResult MatchResult::absolute(cv::Point2d displacement, double zncc)
{
    MatchResult result;
    result.displacement = displacement;
    result.zncc = zncc;
    result.success = true;
    return result;
}

// 构造相对于前一帧的成功匹配；分析器会将其形函数和位移与历史状态复合。
MatchResult MatchResult::incremental(cv::Point2d displacement, double zncc)
{
    MatchResult result;
    result.displacement = displacement;
    result.zncc = zncc;
    result.success = true;
    return result;
}

// 失败结果保留已计算的相关系数，方便调用方区分低质量匹配和未执行匹配。
MatchResult MatchResult::failure(double zncc)
{
    MatchResult result;
    result.zncc = zncc;
    result.success = false;
    return result;
}

// 基类默认不需要首帧预处理，具体匹配器可缓存子区、插值器或图像金字塔。
void ISequenceMatcher::prepareFirstFrame(
    const cv::Mat&,
    const std::vector<PointState>&)
{
}

// 默认批处理实现逐点委派单点补救；高性能实现可覆盖该函数并在内部并行。
std::vector<MatchResult> ISequenceMatcher::rescueWithPreviousFrameBatch(
    const cv::Mat& previous_frame,
    const cv::Mat& current_frame,
    const std::vector<PointState>& states)
{
    std::vector<MatchResult> results;
    results.reserve(states.size());
    for (const PointState& state : states)
    {
        results.push_back(
            rescueWithPreviousFrame(previous_frame, current_frame, state));
    }
    return results;
}

// 基类不假定匹配器具备混合策略，避免旧实现被误用于需要状态传播的序列分析。
bool ISequenceMatcher::supportsHybridFrameMatching() const
{
    return false;
}

// 未实现混合匹配的匹配器必须显式失败，不能静默返回与点数不一致的空结果。
std::vector<HybridFramePointMatch> ISequenceMatcher::matchFrameHybrid(
    const cv::Mat& first_frame,
    const cv::Mat& previous_frame,
    const cv::Mat& current_frame,
    const std::vector<PointState>& states)
{
    (void)first_frame;
    (void)previous_frame;
    (void)current_frame;
    (void)states;
    throw std::logic_error("hybrid frame matching is not supported by this matcher");
}

// 兼容旧接口：忽略进度回调，统一转发到不带回调的混合匹配实现。
std::vector<HybridFramePointMatch> ISequenceMatcher::matchFrameHybrid(
    const cv::Mat& first_frame,
    const cv::Mat& previous_frame,
    const cv::Mat& current_frame,
    const std::vector<PointState>& states,
    PointCompletionCallback on_point_completed)
{
    (void)on_point_completed;
    return matchFrameHybrid(first_frame,
                            previous_frame,
                            current_frame,
                            states);
}

// 带取消令牌的兼容入口在真正匹配前先检查一次，避免已取消请求启动昂贵的图像处理。
// 具体实现仍应在条带或点之间继续检查令牌，并在取消时抛出 DicCanceledException。
std::vector<HybridFramePointMatch> ISequenceMatcher::matchFrameHybrid(
    const cv::Mat& first_frame,
    const cv::Mat& previous_frame,
    const cv::Mat& current_frame,
    const std::vector<PointState>& states,
    PointCompletionCallback on_point_completed,
    dic::common::DicCancellationToken* cancellation)
{
    if (dic::common::isCancellationRequested(cancellation)) {
        throw dic::common::DicCanceledException();
    }
    return matchFrameHybrid(first_frame,
                            previous_frame,
                            current_frame,
                            states,
                            std::move(on_point_completed));
}

// 分析器只保存匹配器引用，不接管其所有权；调用者必须保证 matcher 在整个分析期间有效。
SequenceDicAnalyzer::SequenceDicAnalyzer(SequenceConfig config, ISequenceMatcher& matcher)
    : config_(config), matcher_(matcher)
{
}

// 固化首帧和初始 POI 状态；首帧始终不变，previous_frame_ 会随处理进度向前滑动。
void SequenceDicAnalyzer::initialize(
    const cv::Mat& first_frame,
    const std::vector<cv::Point2d>& points,
    const std::vector<cv::Point2d>& initialDisplacements)
{
    if (first_frame.empty())
    {
        throw std::invalid_argument("first_frame must not be empty");
    }

    first_frame_ = first_frame.clone();
    previous_frame_ = first_frame.clone();

    if (!initialDisplacements.empty() && initialDisplacements.size() != points.size())
        throw std::invalid_argument("initial displacement count does not match the point count");

    states_.clear();
    states_.reserve(points.size());
    for (std::size_t index = 0; index < points.size(); ++index)
    {
        const auto& point = points[index];
        PointState state;
        state.initial_position = point;
        state.current_position = point;
        state.total_displacement = {0.0, 0.0};
        if (!initialDisplacements.empty()) {
            const auto seed = initialDisplacements[index];
            if (std::isfinite(seed.x) && std::isfinite(seed.y))
                state.previous_absolute_displacement = seed;
        }
        state.total_deformation_gradient =
            dic::common::DeformationGradient2D::identity();
        state.previous_zncc = 1.0;
        state.has_successful_previous = false;
        states_.push_back(state);
    }

    matcher_.prepareFirstFrame(first_frame_, states_);
}

// 处理一个时间帧并以匹配结果为唯一依据更新点状态，返回值按点索引排序以稳定外部消费顺序。
std::vector<FramePointResult> SequenceDicAnalyzer::processFrame(
    const cv::Mat& current_frame,
    int frame_index,
    PointCompletionCallback on_point_completed,
    dic::common::DicCancellationToken* cancellation)
{
    if (first_frame_.empty())
    {
        throw std::logic_error("initialize must be called before processFrame");
    }
    if (current_frame.empty())
    {
        throw std::invalid_argument("current_frame must not be empty");
    }

    if (!matcher_.supportsHybridFrameMatching())
    {
        throw std::logic_error(
            "SequenceDicAnalyzer requires hybrid frame matching support");
    }

    // 混合匹配器一次拿到首帧、前帧和当前帧，以决定绝对匹配还是增量补救。
    std::vector<HybridFramePointMatch> hybrid_matches =
        matcher_.matchFrameHybrid(
            first_frame_,
            previous_frame_,
            current_frame,
            states_,
            std::move(on_point_completed),
            cancellation);
    if (hybrid_matches.size() != states_.size())
    {
        throw std::runtime_error(
            "matchFrameHybrid returned a result count different from point count");
    }

    // 匹配结果带有原始点号，可直接写入目标位置；避免 2D/3D 每帧重复排序。
    std::vector<FramePointResult> hybrid_results(states_.size());

    for (const HybridFramePointMatch& hybrid : hybrid_matches)
    {
        if (hybrid.point_index >= states_.size())
        {
            throw std::runtime_error(
                "matchFrameHybrid returned an invalid point index");
        }

        PointState& state = states_[hybrid.point_index];
        if (hybrid.success)
        {
            // 首帧命中替换累计形函数；前帧补救则按时间顺序左乘增量形函数。
            state.total_displacement = hybrid.total_displacement;
            if (hybrid.mode == MatchMode::FirstFrame) {
                state.total_deformation_gradient =
                    hybrid.match.deformationGradient;
            } else if (hybrid.mode == MatchMode::PreviousFrameRescue) {
                state.total_deformation_gradient = dic::common::compose(
                    hybrid.match.deformationGradient,
                    state.total_deformation_gradient);
            }
            state.previous_absolute_displacement = hybrid.total_displacement;
            state.current_position = hybrid.current_position;
            state.previous_zncc = hybrid.match.zncc;
            state.has_successful_previous = true;
        }
        else
        {
            // 失败保留最后可信的空间状态，但禁止下一帧继续走前帧补救路径。
            state.previous_zncc = hybrid.match.zncc;
            state.has_successful_previous = false;
        }

        hybrid_results[hybrid.point_index] = makeResult(
            frame_index,
            hybrid.point_index,
            hybrid.mode,
            hybrid.match,
            hybrid.success);
    }

    // 只有整帧结果校验和状态更新完成后才推进前帧，避免半帧失败造成时间基准错位。
    previous_frame_ = current_frame;
    return hybrid_results;
}

const std::vector<PointState>& SequenceDicAnalyzer::states() const
{
    return states_;
}

// 从当前内部状态生成不可变快照；失败点仍会返回最后可信位置及本次相关系数。
FramePointResult SequenceDicAnalyzer::makeResult(
    int frame_index,
    std::size_t point_index,
    MatchMode mode,
    const MatchResult& match,
    bool success) const
{
    const PointState& state = states_[point_index];
    FramePointResult result;
    result.frame_index = frame_index;
    result.point_index = point_index;
    result.initial_position = state.initial_position;
    result.current_position = state.current_position;
    result.total_displacement = state.total_displacement;
    result.zncc = match.zncc;
    result.mode = mode;
    result.success = success;
    return result;
}

} // namespace seqdic
