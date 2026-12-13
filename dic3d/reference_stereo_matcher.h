#pragma once

#include "algorithm/dic3d/sequence3d_types.h"

 // 参考双目匹配模块。
 // 该模块复用二维 DIC 跟踪器，把左参考图中的 POI 匹配到右参考图，
 // 为后续的双目三角化提供左右图像像素坐标和匹配质量。
namespace dic::sequence3d {

class StereoGeometry;

 // 一次参考双目匹配的整体结果。
 // points 的顺序与输入的 leftPoints 完全一致，便于后续按 pointIndex 对齐。
struct ReferenceStereoMatchResult
{
 // 每个点包含右图位置、二维位移、相关系数和 valid 标志。
 // 即使个别匹配失败，数组长度和元素位置仍与 leftPoints 严格对应。
    // 每个元素的 pointIndex 与输入 POI 索引一致；失败点仍保留槽位且 valid 为 false。
    std::vector<dic::tracking2d::Tracking2DPointResult> points;
};

 // 将左参考图中的点匹配到右参考图。
 // leftReference/rightReference 是同步采集的左右参考图像。
 // leftPoints 是左参考图中的 POI 坐标，parameters 控制二维子区和搜索过程。
 // progress 与 cancellationToken 用于向上层报告进度和响应取消请求。
 // 成功返回后 points 的 currentX/currentY 表示右参考图像素坐标而不是时间位移；
 // 输入图像或点集不满足二维跟踪契约时抛出 Sequence3DException，取消则透传取消异常。
ReferenceStereoMatchResult matchReferenceStereo(
    const cv::Mat& leftReference,
    const cv::Mat& rightReference,
    const std::vector<cv::Point2d>& leftPoints,
    const dic::tracking2d::Tracking2DParameters& parameters,
    dic::common::DicProgress* progress,
    const std::shared_ptr<dic::common::DicCancellationToken>& cancellationToken,
    const StereoGeometry* geometry = nullptr,
    bool rejectOnSparseStereoCheck = true);

} // namespace dic::sequence3d
