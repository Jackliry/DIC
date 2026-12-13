#pragma once

#include <opencv2/core.hpp>

#include <vector>

namespace dic::tracking2d {

// 按图像边距和步距生成参考点。只保留中心在 ROI 内、方窗完整落在图像内的位置。
// 方窗探出 ROI 时不做裁剪，调用方对每个点使用完整矩形子区。
std::vector<cv::Point2d> buildRoiReferencePoints(
    const cv::Mat& roiMask,
    int subsetRadius,
    int poiSpacing,
    int imageMargin);

} // namespace dic::tracking2d
