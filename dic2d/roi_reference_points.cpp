#include "roi_reference_points.h"

namespace dic::tracking2d {

std::vector<cv::Point2d> buildRoiReferencePoints(
    const cv::Mat& roiMask,
    int subsetRadius,
    int poiSpacing,
    int imageMargin)
{
    if (roiMask.type() != CV_8UC1 || roiMask.empty()
        || subsetRadius < 1 || poiSpacing < 1 || imageMargin < 0) {
        return {};
    }

    const int width = roiMask.cols;
    const int height = roiMask.rows;
    const int lastX = width - imageMargin - 1;
    const int lastY = height - imageMargin - 1;

    std::vector<cv::Point2d> points;
    for (int y = imageMargin; y <= lastY; y += poiSpacing) {
        for (int x = imageMargin; x <= lastX; x += poiSpacing) {
            if (x - subsetRadius < 0 || y - subsetRadius < 0
                || x + subsetRadius >= width || y + subsetRadius >= height) {
                continue;
            }
            if (roiMask.ptr<unsigned char>(y)[x] == 0) {
                continue;
            }
            points.emplace_back(static_cast<double>(x), static_cast<double>(y));
        }
    }
    return points;
}

} // namespace dic::tracking2d
