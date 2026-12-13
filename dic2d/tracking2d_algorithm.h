#pragma once

#include "algorithm/common/dic_cancellation.h"
#include "algorithm/common/dic_progress.h"

#include <opencv2/core.hpp>

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace dic::tracking2d {

// 单点在每个时间帧中最终采用的匹配路径。
enum class MatchMode
{
    // 直接以参考图像为模板，在当前帧中完成绝对位置匹配。
    FirstFrame = 0,
    // 首帧匹配失败后，使用前一帧位置作为增量跟踪起点并成功补救。
    PreviousFrameRescue = 1,
    // 首帧匹配和前帧补救都未达到求解器的有效条件。
    Failed = 2,
};

// 二维 DIC 求解器的子区、迭代和相关性阈值参数。
struct Tracking2DParameters
{
    int subsetRadius = 12; // 方形 DIC 子区半径（像素），实际边长为 2 * radius + 1，点周围必须留出该边界。
    int poiSpacing = 2; // 相邻 POI 的推荐初始间距（像素），仅供调用方生成点集时参考。
    float convergenceCriterion = 0.001f; // ICGN 参数增量范数的收敛阈值（无量纲），小于该值时视为收敛。
    int maxIterations = 10; // 单点子像素迭代的最大次数，超过后仍未收敛的点可判为失败。
    float integerSearchStopZncc = 0.8f; // 整像素搜索达到该 ZNCC（0 到 1）时提前接受候选。
    double znccThreshold = 0.8; // 将最终匹配标记为 valid 所需的最低 ZNCC，取值会被限制在 0 到 1。
};

// 单个参考 POI 在一个变形帧中的对外结果；位移始终相对参考图像坐标。
struct Tracking2DPointResult
{
    int frameIndex = 0; // Tracking2D 从 2 开始编号的当前帧标识。
    std::size_t pointIndex = 0; // 贯穿整条序列的参考 POI 稳定索引。
    double x = 0.0; // 参考图中的亚像素 x 坐标，单位为像素。
    double y = 0.0; // 参考图中的亚像素 y 坐标，单位为像素。
    double currentX = 0.0; // 当前帧中的亚像素 x 坐标，单位为像素。
    double currentY = 0.0; // 当前帧中的亚像素 y 坐标，单位为像素。
    double u = 0.0; // 从参考图到当前帧的累计水平位移，单位为像素。
    double v = 0.0; // 从参考图到当前帧的累计垂直位移，单位为像素。
    double correlation = -1.0; // 最终 ZNCC 质量值，失败时仍可能保留诊断值。
    MatchMode mode = MatchMode::Failed; // 首帧绝对匹配、前帧补救或失败。
    bool valid = false; // 是否同时满足求解成功和 znccThreshold。
};

// 一个变形帧的完整点集及按匹配路径汇总的质量计数。
struct Tracking2DFrameResult
{
    int frameIndex = 0; // 与每个点结果一致的当前帧编号。
    std::string imagePath; // 可选输入元数据，内存帧模式下可以为空。
    std::vector<Tracking2DPointResult> points; // 按参考 POI 原始顺序保留的结果。
    std::size_t firstFrameMatches = 0; // 直接相对首帧匹配成功的点数。
    std::size_t previousFrameRescues = 0; // 以前一帧增量补救成功的点数。
    std::size_t failedMatches = 0; // 两种路径都失败的点数。
};

// 每完成一帧同步调用一次；回调参数只在调用期间借用，调用方需要自行复制数据。
// 回调抛出的异常会终止本次跟踪并由 runTracking2D 原样传播，空回调表示不需要流式通知。
using Tracking2DFrameFinishedCallback =
    std::function<void(const Tracking2DFrameResult&)>;

// 一次二维序列跟踪的返回值；frames 是否填充由请求的缓存策略决定。
struct Tracking2DResult
{
    int width = 0; // 参考图像宽度，用于解释所有结果坐标。
    int height = 0; // 参考图像高度，用于解释所有结果坐标。
    std::vector<Tracking2DFrameResult> frames; // 可选的内存帧结果缓存。
};

// 二维跟踪的输入契约，支持内存帧或按索引惰性加载两种互斥模式。
struct Tracking2DRequest
{
    cv::Mat referenceImage; // 不变的参考图像，定义 POI 和累计位移坐标系，坐标单位为像素。
    std::vector<cv::Mat> frames; // 内存模式下按时间顺序提供的变形帧；使用 loader 时必须为空。
    std::vector<std::string> framePaths; // 可选帧路径元数据，与 frames 或 loader 索引对应。
    std::size_t frameCount = 0; // loader 模式下必须为正，并定义 frameLoader 可接受的索引范围。
    std::function<cv::Mat(std::size_t)> frameLoader; // 按零基索引惰性读取变形帧；返回空图像会使跟踪失败。
    std::vector<cv::Point2d> points; // 参考点；结果顺序与此数组一致。
    Tracking2DParameters parameters; // 用户输入参数；runTracking2D 会复制并裁剪到求解器支持范围后使用。
    dic::common::DicProgress* progress = nullptr; // 可选跨线程进度发布对象；必须在同步调用期间保持有效。
    std::shared_ptr<dic::common::DicCancellationToken> cancellationToken; // 可选协作式取消令牌，可在其他线程请求取消。
    Tracking2DFrameFinishedCallback frameFinished; // 每帧完成后立即通知流式调用方的回调。
    bool storeFramesInMemory = true; // 为 false 时仅调用回调，不在返回值中积累帧结果。
    std::vector<cv::Point2d> initialDisplacements; // 可选的绝对搜索初值，按参考点索引排列。
    int initialSearchRadius = 0; // 可选搜索上限，围绕已提供的绝对位移初值。
    bool estimateFrameTranslation = false;
    bool useLocalDisplacementTracking = false; // 使用经过相关和往返检查的局部位移。
    bool refineLocalDisplacementTracking = false; // 用局部位移作为 ICGN 初值求解。
};

inline void configureFullFieldTemporalTracking(Tracking2DRequest& request, bool computeStrain)
{
    request.estimateFrameTranslation = true;
    request.useLocalDisplacementTracking = true;
    request.refineLocalDisplacementTracking = computeStrain;
}

// 复制并裁剪用户参数到求解器支持的稳定区间。
Tracking2DParameters normalizeTracking2DParameters(
    const Tracking2DParameters& parameters);

// Keeps the reference template and previous-frame state while callers advance
// one frame at a time. The request must outlive the session.
class Tracking2DSession
{
public:
    explicit Tracking2DSession(const Tracking2DRequest& request);
    ~Tracking2DSession();

    cv::Size referenceSize() const;
    std::size_t frameCount() const;
    Tracking2DFrameResult nextFrame();

private:
    struct State;
    std::unique_ptr<State> m_state;
};

// Executes the complete sequence and delivers the request callback after each frame.
Tracking2DResult runTracking2D(const Tracking2DRequest& request);

} // namespace dic::tracking2d
