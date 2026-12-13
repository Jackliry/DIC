#pragma once

#include "algorithm/dic3d/sequence3d_types.h"

 // 从 OpenCV XML/YAML 标定文件读取双目内外参数。
 // 读取结果遵循项目的 K1/D1/K2/D2/R/T 键名约定，并供 StereoGeometry 直接使用。
namespace dic::sequence3d {

 // path 是标定文件路径；fallbackImageSize 仅在文件没有有效图像尺寸时使用，且必须为正尺寸。
 // 函数会将矩阵统一转换为 CV_64F，并把平移向量规范为 3x1；矩阵缺失或形状错误时抛出异常。
 // 读取失败会使用 Sequence3DErrorCode 区分路径、格式和标定结构问题，返回对象可独立于文件存活。
StereoCalibrationData loadStereoCalibrationFile(
    const std::string& path,
    const cv::Size& fallbackImageSize);

} // namespace dic::sequence3d
