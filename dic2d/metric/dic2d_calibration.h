#pragma once

#include <opencv2/core.hpp>

#include <stdexcept>
#include <string>

namespace dic::metric2d {

class Dic2dCalibrationError : public std::runtime_error
{
public:
    explicit Dic2dCalibrationError(const std::string& message)
        : std::runtime_error(message)
    {
    }
};

struct Dic2dCalibration
{
    bool active = false;
    std::string lengthUnit = "px";
    double mmPerPixel = 1.0;
    cv::Mat cameraMatrix;
    cv::Mat distortionCoefficients;
    cv::Size imageSize;
};

Dic2dCalibration loadDic2dCalibration(const std::string& path,
                                      const cv::Size& referenceImageSize);

} // namespace dic::metric2d
