#pragma once

#include <opencv2/core.hpp>

#include <vector>

namespace dic::metric2d {

std::vector<cv::Point2d> undistortPoints2d(
    const std::vector<cv::Point2d>& points,
    const cv::Mat& cameraMatrix,
    const cv::Mat& distortionCoefficients);

} // namespace dic::metric2d
