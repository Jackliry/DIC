#include "point_undistort_2d.h"

#include <opencv2/calib3d.hpp>

#include <stdexcept>

namespace dic::metric2d {

std::vector<cv::Point2d> undistortPoints2d(
    const std::vector<cv::Point2d>& points,
    const cv::Mat& cameraMatrix,
    const cv::Mat& distortionCoefficients)
{
    std::vector<cv::Point2d> output(points.size());
    if (points.empty())
        return output;

    if (cameraMatrix.rows != 3 || cameraMatrix.cols != 3
        || distortionCoefficients.total() != 5) {
        throw std::invalid_argument(
            "2D undistort requires a 3x3 camera matrix and 5 distortion coefficients");
    }

    cv::undistortPoints(points,
                        output,
                        cameraMatrix,
                        distortionCoefficients);
    return output;
}

} // namespace dic::metric2d
