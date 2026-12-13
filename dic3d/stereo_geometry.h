#pragma once

#include "algorithm/dic3d/sequence3d_types.h"

#include <cstddef>
#include <vector>

 // 双目几何输入点对。
 // left/right 使用原始相机图像坐标，pointIndex 用于将结果映射回原始 POI。
namespace dic::sequence3d {

struct RawStereoPointPair
{
 // 调用方保存的稳定 POI 编号，重建过程不会按过滤后的紧凑数组重编号。
    std::size_t pointIndex = 0;
 // 左相机原始畸变图像中的像素坐标；无效时为 NaN。
    cv::Point2d left = invalidPoint2d();
 // 右相机原始畸变图像中的对应像素坐标；无效时为 NaN。
    cv::Point2d right = invalidPoint2d();
};

 // 单个左右点对经校正与三角化后的结果。
 // 每个输入对都会产生一个结果槽位，因此失败点也能保留原始索引。
struct StereoGeometryPointResult
{
  // 输入点在原始 POI 集合中的稳定索引，用于把结果映射回调用方顺序。
    std::size_t pointIndex = 0;
    // 左右点经去畸变和极线校正后的像素坐标，仍以像素为单位；校正失败时为 NaN。
    cv::Point2d correctedLeft = invalidPoint2d();
    cv::Point2d correctedRight = invalidPoint2d();
 // 三角化得到的三维点，坐标系是校正后的左相机坐标系。
    cv::Point3d point = invalidPoint3d();
 // 去畸变和极线校正是否成功。
    bool correctionValid = false;
    double epipolarErrorPixels = 0.0;
 // 齐次坐标归一化后是否得到有效三维结果。
    bool threeDValid = false;
};

 // 双目几何处理器。
 // 构造时根据 K/D/R/T 计算一次 R1、R2、P1、P2，
 // 后续批量重建只需对输入点去畸变、校正并三角化。
class StereoGeometry
{
public:
 // calibration 必须包含两台相机的内参、畸变、相对旋转和平移以及图像尺寸。
    // calibration 不完整或矩阵形状不符合 OpenCV 要求时抛出 InvalidCalibration。
    explicit StereoGeometry(const StereoCalibrationData& calibration);

 // 对一批左右原始像素坐标执行校正和三角化。
  // 返回数组长度与 pairs 相同；不能参与重建的点保留为无效结果，且不改变输入点对。
    std::vector<StereoGeometryPointResult> reconstruct(
        const std::vector<RawStereoPointPair>& pairs) const;

    bool hasWideView() const noexcept { return wideView_; }
    std::vector<cv::Point2d> rectifiedLeftRays(const std::vector<cv::Point2d>& pixels) const;
    cv::Vec3d rectifiedRightCameraCenter() const;
    std::vector<cv::Point2d> projectRectifiedToRight(const std::vector<cv::Point3d>& points) const;

private:
    bool wideView_ = false;
 // 校正前使用的左相机内参与畸变参数副本。
    cv::Mat cameraMatrixLeft_;
    cv::Mat distortionLeft_;
 // 校正前使用的右相机内参与畸变参数副本。
    cv::Mat cameraMatrixRight_;
    cv::Mat distortionRight_;
 // stereoRectify 生成的左右校正旋转矩阵 R1/R2。
    cv::Mat rectificationLeft_;
    cv::Mat rectificationRight_;
 // 校正坐标系中供 triangulatePoints 使用的投影矩阵 P1/P2。
    cv::Mat projectionLeft_;
    cv::Mat projectionRight_;
};

} // namespace dic::sequence3d
