 // @file opencorr_frame_matcher.h
 // @brief OpenCorr 帧匹配器，将混合 DIC 算法适配到序列分析器接口。
 //
 // Case A 使用固定首帧参考进行整像素搜索和 IC-GN 亚像素优化；Case B 在首帧路径
 // 失败且存在可信上一帧时，使用上一帧执行单点增量匹配。首帧预处理会缓存零均值
 // 参考子区、Hessian 逆矩阵和陡降图，后续帧只替换目标图像并复用这些只读缓存。

#pragma once

#include "sequence_dic_analyzer.h"
#include "algorithm/dic2d/engine/hybrid_dic_2d_strip_parallel.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace seqdic
{

// @brief 基于 OpenCorr 的帧间匹配器实现。
// Case A 批量执行首帧绝对匹配；Case B 在需要时执行上一帧增量补救，均支持并行条带。
// prepareFirstFrame() 会缓存首帧参考子区、Hessian 逆和陡降图，后续帧复用这些只读缓存。
// 使用时先构造对象，再由 SequenceDicAnalyzer::initialize() 触发首帧准备，
// 最后由 processFrame() 自动调用混合匹配入口。
class OpenCorrFrameMatcher final : public ISequenceMatcher
{
public:
    // @brief 构造匹配器并保存算法参数。
    // HybridDic2DStripParallel 在 prepareFirstFrame() 中延迟创建；max_iterations 至少为 1。
    // cancellation 可选，非空时用于首帧准备和混合匹配中的协作式取消。
    OpenCorrFrameMatcher(SequenceConfig config,
                         float convergence_criterion,
                         int max_iterations,
                         float integer_search_stop_zncc,
                         dic::common::DicCancellationToken* cancellation = nullptr);

    // @brief 默认析构；首帧图像、匹配器和缓存由 unique_ptr/vector 自动释放。
    ~OpenCorrFrameMatcher() override = default;

    // @brief 准备首帧参考缓存，通常由 SequenceDicAnalyzer::initialize() 调用一次。
    // 将输入转换为 OpenCorr Image2D，保存测点首帧坐标，创建匹配器并预计算参考侧缓存。
    // 取消检查发生在大对象创建前后；收到取消会抛出 DicCanceledException，调用方不应继续复用半初始化对象。
    // @param first_frame 固定参考图像，可为灰度、BGR 或 BGRA，内部统一为 8 位单通道。
    // @param states      初始化后的测点状态；只读取 initial_position，不修改状态。
    void prepareFirstFrame(
        const cv::Mat& first_frame,
        const std::vector<PointState>& states) override;

    // @brief 执行所有测点相对于首帧的绝对匹配。
    // 每个测点以 previous_absolute_displacement 作为搜索初值；实现可复用首帧参考缓存。
    // @param first_frame      首帧图像；缓存缺失或测点数变化时会触发重新准备。
    // @param current_frame    当前目标帧图像。
    // @param states           当前测点状态，只读取其首帧坐标和历史位移。
    // @return 与 states 等长且同序的结果，displacement 为首帧到当前帧的绝对位移。
    std::vector<MatchResult> matchToFirstFrame(
        const cv::Mat& first_frame,
        const cv::Mat& current_frame,
        const std::vector<PointState>& states) override;

    // @brief 表示该匹配器支持混合首帧匹配、上一帧补救和条带内种子传播。
    bool supportsHybridFrameMatching() const override;

    // @brief 并行处理一帧的混合匹配。
    // 结果按全局 point_index 写回，因此不依赖条带完成顺序；取消会使整帧抛出取消异常。
    std::vector<HybridFramePointMatch> matchFrameHybrid(
        const cv::Mat& first_frame,
        const cv::Mat& previous_frame,
        const cv::Mat& current_frame,
        const std::vector<PointState>& states,
        PointCompletionCallback on_point_completed = {},
        dic::common::DicCancellationToken* cancellation = nullptr) override;

    // @brief 使用上一帧对单个测点执行增量补救（Case B）。
    // 以 state.current_position 为中心创建临时 OpenCorr 匹配上下文，返回上一帧到当前帧的局部位移。
    // 该路径不能复用首帧缓存，因为参考图像每帧不同；通常只处理少量失败点。
    // @param previous_frame 上一帧参考图像。
    // @param current_frame  当前目标图像。
    // @param state          测点状态，current_position 用作子区中心。
    // @return 增量 MatchResult；失败时返回 success=false 和可用的诊断 ZNCC。
    MatchResult rescueWithPreviousFrame(
        const cv::Mat& previous_frame,
        const cv::Mat& current_frame,
        const PointState& state) override;

    // @brief 批量执行上一帧补救，兼容不使用混合传播入口的旧调用方。
    // 每个结果与 states 同序；该接口独立创建上一帧参考缓存，不共享混合入口的惰性上下文。
    std::vector<MatchResult> rescueWithPreviousFrameBatch(
        const cv::Mat& previous_frame,
        const cv::Mat& current_frame,
        const std::vector<PointState>& states) override;

private:
    struct LocalMatch
    {
        MatchResult match;
        bool requiresRefinement = true;
    };

    std::vector<HybridFramePointMatch> matchFrameOnce(
        const cv::Mat& firstFrame, const cv::Mat& previousFrame,
        const cv::Mat& currentFrame, const std::vector<PointState>& states,
        PointCompletionCallback onPointCompleted,
        dic::common::DicCancellationToken* cancellation, int threadCount, int searchRadius,
        const std::vector<LocalMatch>& localMatches);

    SequenceConfig config_; // 序列算法配置副本。
    const int worker_count_; // 统一算法线程数；条带并行使用此值。
    float convergence_criterion_ = 0.001f; // IC-GN 收敛判据。
    int max_iterations_ = 10; // IC-GN 最大迭代次数，构造时至少为 1。
    float integer_search_stop_zncc_ = 0.8f; // 整像素搜索提前停止的 ZNCC 阈值。
    dic::common::DicCancellationToken* cancellation_ = nullptr; // 当前调用使用的取消令牌。

    // 首帧 OpenCorr 内部图像及其参考侧数据；prepareFirstFrame() 创建，后续帧只读共享。
    std::unique_ptr<opencorr::Image2D> cached_first_frame_;

    // 持有首帧参考缓存的混合 DIC 实例；目标图像按帧替换。
    std::unique_ptr<opencorr::HybridDic2DStripParallel> first_frame_dic_;

    // 首帧测点坐标缓存；与 states 的顺序和数量保持一致，用于每帧重建 POI2D 队列。
    std::vector<cv::Point2f> cached_first_points_;
    std::vector<Matrix12f> referenceInverseHessians_;
    std::vector<std::uint8_t> referenceHessianReady_;
    // 仅引伸计缓存首帧各测点是否有相似重复纹理，用于扩大定位范围。
    std::vector<std::uint8_t> repeatedTextures_;
    std::vector<cv::Mat> localFlowReferencePyramid_;

};

} // namespace seqdic
