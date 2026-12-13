#include "stereo_geometry.h"

#include <opencv2/calib3d.hpp>

#include <cmath>
#include <vector>

namespace {

// Limit the mismatch perpendicular to the rectified epipolar line.
constexpr double kMaxEpipolarErrorPixels = 2.0;
constexpr double kMinHomogeneousWeight = 1e-12;

// OpenCV 几何函数不应接收 NaN 或无穷坐标；入口过滤可使单个坏点不影响整批重建。
bool isFinite(const cv::Point2d& point)
{

    return std::isfinite(point.x) && std::isfinite(point.y);
}

}

namespace dic::sequence3d {

// 基于标定构建左右去畸变/校正矩阵与投影矩阵；重建结果位于校正后的左相机坐标系。
StereoGeometry::StereoGeometry(const StereoCalibrationData& calibration)
{
    try {
        // 深拷贝隔离调用方后续修改；几何对象长期缓存这些矩阵供每一帧重建使用。
        cameraMatrixLeft_ = calibration.cameraMatrixLeft.clone();
        distortionLeft_ = calibration.distortionLeft.clone();
        cameraMatrixRight_ = calibration.cameraMatrixRight.clone();
        distortionRight_ = calibration.distortionRight.clone();

        cv::Mat relativeRotation;
        calibration.rotation.convertTo(relativeRotation, CV_64F);
        constexpr double cosThirtyDegrees = 0.8660254037844386;
        wideView_ = relativeRotation.at<double>(2, 2) < cosThirtyDegrees;

        // Q 虽由 stereoRectify 计算，但稀疏点路径用 P1/P2 三角化而不依赖它。
        cv::Mat q;
        cv::stereoRectify(cameraMatrixLeft_, distortionLeft_,
                          cameraMatrixRight_, distortionRight_,
                          calibration.imageSize,
                          calibration.rotation, calibration.translation,
                          rectificationLeft_, rectificationRight_,
                          projectionLeft_, projectionRight_, q,
                          cv::CALIB_ZERO_DISPARITY, -1.0,
                          calibration.imageSize);
    } catch (const cv::Exception& error) {
        // 将 OpenCV 的矩阵细节转换为调用方可处理的标定无效错误。
        throw Sequence3DException(Sequence3DErrorCode::InvalidCalibration,
                                  error.what());
    }
}

std::vector<cv::Point2d> StereoGeometry::rectifiedLeftRays(
    const std::vector<cv::Point2d>& pixels) const
{
    std::vector<cv::Point2d> rays;
    cv::undistortPoints(pixels, rays, cameraMatrixLeft_, distortionLeft_, rectificationLeft_);
    return rays;
}

cv::Vec3d StereoGeometry::rectifiedRightCameraCenter() const
{
    return {-projectionRight_.at<double>(0, 3) / projectionRight_.at<double>(0, 0),
            -projectionRight_.at<double>(1, 3) / projectionRight_.at<double>(1, 1),
            0.0};
}

std::vector<cv::Point2d> StereoGeometry::projectRectifiedToRight(
    const std::vector<cv::Point3d>& points) const
{
    const cv::Mat rotation = rectificationRight_.t();
    const cv::Mat translation = -rotation * cv::Mat(rectifiedRightCameraCenter());
    cv::Mat rotationVector;
    cv::Rodrigues(rotation, rotationVector);
    std::vector<cv::Point2d> projected;
    cv::projectPoints(points, rotationVector, translation, cameraMatrixRight_, distortionRight_,
                      projected);
    return projected;
}

// 对双目像素对执行有限性过滤、去畸变校正和齐次三角化；输出数组始终保持与输入相同的顺序和长度。
std::vector<StereoGeometryPointResult> StereoGeometry::reconstruct(
    const std::vector<RawStereoPointPair>& pairs) const
{
    // 默认结果为无效，只有通过每个阶段的点才填充对应的校正坐标和三维坐标。
    std::vector<StereoGeometryPointResult> results(pairs.size());
    const bool verticalStereo = std::abs(projectionRight_.at<double>(1, 3))
        > std::abs(projectionRight_.at<double>(0, 3));
    std::vector<cv::Point2d> rawLeft;
    std::vector<cv::Point2d> rawRight;
    std::vector<std::size_t> correctedResultIndices;
    rawLeft.reserve(pairs.size());
    rawRight.reserve(pairs.size());
    correctedResultIndices.reserve(pairs.size());

    // 保存结果槽位索引而不是外部 pointIndex，后者可不连续且不可用作 vector 下标。
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        results[i].pointIndex = pairs[i].pointIndex;
        if (isFinite(pairs[i].left) && isFinite(pairs[i].right)) {

            rawLeft.push_back(pairs[i].left);
            rawRight.push_back(pairs[i].right);
            correctedResultIndices.push_back(i);
        }
    }
    if (rawLeft.empty())
        return results;

    try {
        // 输入原始像素经各自相机的畸变模型和校正旋转投影到共同的极线坐标系。
        std::vector<cv::Point2d> correctedLeft;
        std::vector<cv::Point2d> correctedRight;
        cv::undistortPoints(rawLeft, correctedLeft,
                            cameraMatrixLeft_, distortionLeft_,
                            rectificationLeft_, projectionLeft_);
        cv::undistortPoints(rawRight, correctedRight,
                            cameraMatrixRight_, distortionRight_,
                            rectificationRight_, projectionRight_);

        std::vector<cv::Point2d> triangulationLeft;
        std::vector<cv::Point2d> triangulationRight;
        std::vector<std::size_t> triangulationResultIndices;
        triangulationLeft.reserve(correctedResultIndices.size());
        triangulationRight.reserve(correctedResultIndices.size());
        triangulationResultIndices.reserve(correctedResultIndices.size());

        // 再次过滤校正过程产生的非有限点，避免它们进入批量三角化而污染有效点。
        for (std::size_t i = 0; i < correctedResultIndices.size(); ++i) {
            StereoGeometryPointResult& result =
                results[correctedResultIndices[i]];
            result.correctedLeft = correctedLeft[i];
            result.correctedRight = correctedRight[i];
            result.correctionValid = isFinite(result.correctedLeft)
                && isFinite(result.correctedRight);
            if (!result.correctionValid)
                continue;

            const auto delta = result.correctedLeft - result.correctedRight;
            result.epipolarErrorPixels = std::abs(verticalStereo ? delta.x : delta.y);
            if (result.epipolarErrorPixels > kMaxEpipolarErrorPixels)
                continue;

            triangulationLeft.push_back(result.correctedLeft);
            triangulationRight.push_back(result.correctedRight);
            triangulationResultIndices.push_back(correctedResultIndices[i]);
        }
        if (triangulationLeft.empty())
            return results;

        // P1/P2 描述校正后的左右相机；OpenCV 返回每列一个齐次三维坐标 [X,Y,Z,W]。
        cv::Mat homogeneous;
        cv::triangulatePoints(projectionLeft_, projectionRight_,
                              triangulationLeft, triangulationRight,
                              homogeneous);
        homogeneous.convertTo(homogeneous, CV_64F);

        for (std::size_t column = 0;
             column < triangulationResultIndices.size(); ++column) {
            StereoGeometryPointResult& result =
                results[triangulationResultIndices[column]];
            // 通过 W 归一化得到左相机坐标系中的欧氏三维点。
            const int index = static_cast<int>(column);
            const double w = homogeneous.at<double>(3, index);
            if (!std::isfinite(w) || std::abs(w) < kMinHomogeneousWeight)
                continue;
            const auto point = cv::Point3d(homogeneous.at<double>(0, index) / w,
                                          homogeneous.at<double>(1, index) / w,
                                          homogeneous.at<double>(2, index) / w);
            // Rectification aligns both cameras' optical axes; a positive Z is in
            // front of both cameras for a horizontal or vertical rectified baseline.
            if (!std::isfinite(point.x) || !std::isfinite(point.y)
                || !std::isfinite(point.z) || point.z <= 0.0) {
                continue;
            }
            result.point = point;
            result.threeDValid = true;
        }
    } catch (const cv::Exception&) {
        // 几何批处理失败时保留已分配的无效槽位，使上层可逐点标记 CurrentGeometryInvalid。

        return results;
    }

    return results;
}

}
