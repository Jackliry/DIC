#include "tracking2d_algorithm.h"

#include "algorithm/dic2d/temporal/opencorr_frame_matcher.h"
#include "algorithm/dic2d/temporal/sequence_dic_analyzer.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <utility>

#include <opencv2/imgproc.hpp>

namespace {

// 将输入统一为单通道 8 位灰度图，保证后续 DIC 求解器的像素格式和尺寸检查有确定含义。
cv::Mat normalizedGray(const cv::Mat& image)
{
    if (image.empty()) {
        return {};
    }

    cv::Mat gray;
    if (image.channels() == 1) {
        gray = image.clone();
    } else if (image.channels() == 4) {
        cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
    } else {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    }

    if (gray.type() != CV_8UC1) {
        gray.convertTo(gray, CV_8UC1);
    }
    return gray;
}

// 将内部匹配模式转换为稳定的公开枚举；未知值按 Failed 处理，避免向调用方泄漏实现细节。
dic::tracking2d::MatchMode mapMode(seqdic::MatchMode mode)
{
    switch (mode) {
    case seqdic::MatchMode::FirstFrame:
        return dic::tracking2d::MatchMode::FirstFrame;
    case seqdic::MatchMode::PreviousFrameRescue:
        return dic::tracking2d::MatchMode::PreviousFrameRescue;
    case seqdic::MatchMode::Failed:
    default:
        return dic::tracking2d::MatchMode::Failed;
    }
}

// 将序列求解器的内部结果投影为对外 API 使用的坐标、位移和匹配模式。
dic::tracking2d::Tracking2DPointResult mapPoint(
    const seqdic::FramePointResult& point)
{
    dic::tracking2d::Tracking2DPointResult output;
    output.frameIndex = point.frame_index;
    output.pointIndex = point.point_index;
    output.x = point.initial_position.x;
    output.y = point.initial_position.y;
    output.currentX = point.current_position.x;
    output.currentY = point.current_position.y;
    output.u = point.total_displacement.x;
    output.v = point.total_displacement.y;
    output.correlation = point.zncc;
    output.mode = mapMode(point.mode);
    output.valid = point.success;
    return output;
}

// 进度对象可能由 UI 线程读取，因此完整写入总量、完成量和状态而不是只更新一个字段。
void setProgress(dic::common::DicProgress* progress,
                 std::uint64_t total,
                 std::uint64_t completed,
                 int state)
{
    if (!progress) {
        return;
    }
    progress->total.store(total);
    progress->completed.store(completed);
    progress->state.store(state);
}

// 取消被观察到后先发布取消状态，再以专用异常中断深层的帧和点循环。
void throwIfCanceled(dic::common::DicCancellationToken* cancellation,
                     dic::common::DicProgress* progress,
                     std::uint64_t total,
                     std::uint64_t completed)
{
    if (!dic::common::isCancellationRequested(cancellation)) {
        return;
    }

    setProgress(progress,
                total,
                completed,
                dic::common::DicProgress::Canceled);
    throw dic::common::DicCanceledException();
}

} // namespace

namespace dic::tracking2d {

// 将用户输入限制在求解器稳定且有意义的范围，避免无效参数在并行匹配阶段扩大为大量失败点。
Tracking2DParameters normalizeTracking2DParameters(
    const Tracking2DParameters& parameters)
{
    Tracking2DParameters normalized = parameters;
    normalized.subsetRadius = std::max(1, normalized.subsetRadius);
    normalized.poiSpacing = std::max(1, normalized.poiSpacing);
    normalized.convergenceCriterion =
        std::clamp(normalized.convergenceCriterion, 0.0f, 0.01f);
    normalized.maxIterations = std::clamp(normalized.maxIterations, 10, 40);
    normalized.integerSearchStopZncc =
        std::clamp(normalized.integerSearchStopZncc, 0.7f, 0.99f);
    normalized.znccThreshold = std::clamp(normalized.znccThreshold, 0.0, 1.0);
    return normalized;
}

namespace {

seqdic::SequenceConfig sessionConfig(const Tracking2DRequest& request,
                                    const Tracking2DParameters& parameters)
{
    seqdic::SequenceConfig config;
    config.subset_radius = parameters.subsetRadius;
    config.zncc_threshold = parameters.znccThreshold;
    config.estimate_frame_translation = request.estimateFrameTranslation;
    config.use_local_displacement_tracking = request.useLocalDisplacementTracking;
    config.refine_local_displacement_tracking = request.refineLocalDisplacementTracking;
    config.initial_search_radius = request.initialSearchRadius;
    return config;
}

} // namespace

struct Tracking2DSession::State
{
    explicit State(const Tracking2DRequest& input)
        : request(input)
        , reference(normalizedGray(input.referenceImage))
        , count(input.frameLoader ? input.frameCount : input.frames.size())
        , total(static_cast<std::uint64_t>(input.points.size()) * count)
        , parameters(normalizeTracking2DParameters(input.parameters))
        , config(sessionConfig(input, parameters))
        , matcher(config, parameters.convergenceCriterion, parameters.maxIterations,
                  parameters.integerSearchStopZncc, input.cancellationToken.get())
        , analyzer(config, matcher)
    {
        if (reference.empty())
            throw std::runtime_error("reference image is empty");
        if (request.points.empty())
            throw std::runtime_error("tracking point list is empty");
        if (count == 0)
            throw std::runtime_error("deformed image list is empty");

        progress(dic::common::DicProgress::Running);
        try {
            checkCancellation();
            analyzer.initialize(reference, request.points, request.initialDisplacements);
        } catch (const dic::common::DicCanceledException&) {
            progress(dic::common::DicProgress::Canceled);
            throw;
        } catch (...) {
            progress(dic::common::DicProgress::Failed);
            throw;
        }
    }

    void progress(int state) const
    {
        setProgress(request.progress, total, completed.load(std::memory_order_relaxed), state);
    }

    void checkCancellation() const
    {
        throwIfCanceled(request.cancellationToken.get(), request.progress, total,
                        completed.load(std::memory_order_relaxed));
    }

    const Tracking2DRequest& request;
    const cv::Mat reference;
    const std::size_t count;
    const std::uint64_t total;
    const Tracking2DParameters parameters;
    const seqdic::SequenceConfig config;
    seqdic::OpenCorrFrameMatcher matcher;
    seqdic::SequenceDicAnalyzer analyzer;
    std::atomic<std::uint64_t> completed{0};
    std::size_t next = 0;
};

Tracking2DSession::Tracking2DSession(const Tracking2DRequest& request)
    : m_state(std::make_unique<State>(request))
{
}

Tracking2DSession::~Tracking2DSession() = default;

cv::Size Tracking2DSession::referenceSize() const
{
    return m_state->reference.size();
}

std::size_t Tracking2DSession::frameCount() const
{
    return m_state->count;
}

Tracking2DFrameResult Tracking2DSession::nextFrame()
{
    auto& state = *m_state;
    if (state.next >= state.count)
        throw std::out_of_range("tracking sequence has no remaining frames");
    try {
        state.checkCancellation();
        const auto& request = state.request;
        const auto current = normalizedGray(
            request.frameLoader ? request.frameLoader(state.next) : request.frames[state.next]);
        if (current.empty())
            throw std::runtime_error("deformed image is empty");
        if (current.size() != state.reference.size())
            throw std::runtime_error("reference and deformed image sizes do not match");

        Tracking2DFrameResult frame;
        frame.frameIndex = static_cast<int>(state.next) + 2;
        if (state.next < request.framePaths.size())
            frame.imagePath = request.framePaths[state.next];

        const auto points = state.analyzer.processFrame(
            current, frame.frameIndex, [&state] {
                state.completed.fetch_add(1, std::memory_order_relaxed);
                if (state.request.progress)
                    state.request.progress->completed.fetch_add(1, std::memory_order_relaxed);
            }, request.cancellationToken.get());
        frame.points.reserve(points.size());
        for (const auto& point : points) {
            auto mapped = mapPoint(point);
            switch (mapped.mode) {
            case MatchMode::FirstFrame: ++frame.firstFrameMatches; break;
            case MatchMode::PreviousFrameRescue: ++frame.previousFrameRescues; break;
            case MatchMode::Failed: ++frame.failedMatches; break;
            }
            frame.points.push_back(std::move(mapped));
        }

        state.checkCancellation();
        if (++state.next == state.count)
            state.progress(dic::common::DicProgress::Finished);
        return frame;
    } catch (const dic::common::DicCanceledException&) {
        state.progress(dic::common::DicProgress::Canceled);
        throw;
    } catch (...) {
        state.progress(dic::common::DicProgress::Failed);
        throw;
    }
}

Tracking2DResult runTracking2D(const Tracking2DRequest& request)
{
    Tracking2DSession session(request);
    Tracking2DResult result;
    result.width = session.referenceSize().width;
    result.height = session.referenceSize().height;
    if (request.storeFramesInMemory)
        result.frames.reserve(session.frameCount());
    try {
        for (std::size_t index = 0; index < session.frameCount(); ++index) {
            auto frame = session.nextFrame();
            if (request.frameFinished)
                request.frameFinished(frame);
            if (request.storeFramesInMemory)
                result.frames.push_back(std::move(frame));
            if (dic::common::isCancellationRequested(request.cancellationToken.get()))
                throw dic::common::DicCanceledException();
        }
        return result;
    } catch (const dic::common::DicCanceledException&) {
        if (request.progress)
            request.progress->state.store(dic::common::DicProgress::Canceled);
        throw;
    } catch (...) {
        if (request.progress)
            request.progress->state.store(dic::common::DicProgress::Failed);
        throw;
    }
}

} // namespace dic::tracking2d
