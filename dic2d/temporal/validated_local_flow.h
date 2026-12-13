#pragma once

#include "algorithm/common/dic_cancellation.h"

#include <opencv2/core.hpp>
#include <opencv2/video/tracking.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace dic::tracking2d {

struct LocalFlowMatch
{
    cv::Point2f target;
    double correlation = -1.0;
    float roundTripErrorSquared = 0.0f;
};

inline bool supportsLocalFlowSubset(const cv::Mat& image, cv::Point2f point, int radius)
{
    return point.x >= radius && point.y >= radius
        && point.x < image.cols - radius - 1 && point.y < image.rows - radius - 1;
}

inline float localFlowIntensity(const cv::Mat& image, cv::Point2f p)
{
    const int x = static_cast<int>(p.x);
    const int y = static_cast<int>(p.y);
    const float fx = p.x - x;
    const float fy = p.y - y;
    const auto* first = image.ptr<uchar>(y);
    const auto* next = image.ptr<uchar>(y + 1);
    const float upper = first[x] + fx * (first[x + 1] - first[x]);
    const float lower = next[x] + fx * (next[x + 1] - next[x]);
    return upper + fy * (lower - upper);
}

inline double localFlowCorrelation(const cv::Mat& reference, const cv::Mat& target,
                                   cv::Point2f a, cv::Point2f b, int radius)
{
    const int step = std::max(1, (radius + 2) / 4);
    const int extent = radius - radius % step;
    double sumA = 0.0, sumB = 0.0, sumAB = 0.0;
    double sumAA = 0.0, sumBB = 0.0;
    int count = 0;
    for (int y = -extent; y <= extent; y += step) {
        for (int x = -extent; x <= extent; x += step) {
            const cv::Point2f offset(static_cast<float>(x), static_cast<float>(y));
            const double va = localFlowIntensity(reference, a + offset);
            const double vb = localFlowIntensity(target, b + offset);
            sumA += va;
            sumB += vb;
            sumAA += va * va;
            sumBB += vb * vb;
            sumAB += va * vb;
            ++count;
        }
    }
    const double varianceA = count * sumAA - sumA * sumA;
    const double varianceB = count * sumBB - sumB * sumB;
    const double minimumVariance = 4.0 * count * count;
    if (varianceA < minimumVariance || varianceB < minimumVariance)
        return -1.0;
    return (count * sumAB - sumA * sumB) / std::sqrt(varianceA * varianceB);
}

struct LocalFlowSettings
{
    int radius;
    float maximumCorrection;
    float roundTripTolerance;
    double minimumCorrelation;
    int workers;
};

inline std::vector<LocalFlowMatch> validatedLocalFlow(
    std::vector<cv::Mat>& referencePyramid,
    const cv::Mat& reference, const cv::Mat& target,
    const cv::Mat& referenceForTracking, const cv::Mat& targetForTracking,
    const std::vector<cv::Point2f>& anchors, std::vector<cv::Point2f> predicted,
    const LocalFlowSettings& settings,
    const dic::common::DicCancellationToken* cancellation)
{
    const auto checkCancellation = [cancellation] {
        if (dic::common::isCancellationRequested(cancellation))
            throw dic::common::DicCanceledException();
    };
    checkCancellation();
    std::vector<LocalFlowMatch> results(anchors.size());
    if (anchors.empty() || predicted.size() != anchors.size())
        return results;

    const int width = 2 * settings.radius + 1;
    const cv::Size window(width, width);
    if (referencePyramid.empty())
        cv::buildOpticalFlowPyramid(referenceForTracking, referencePyramid, window, 0);
    std::vector<cv::Mat> targetPyramid;
    cv::buildOpticalFlowPyramid(targetForTracking, targetPyramid, window, 0);

    const auto initial = predicted;
    const cv::TermCriteria iterations(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 15, 0.02);
    std::vector<uchar> forward, backward;
    cv::calcOpticalFlowPyrLK(referencePyramid, targetPyramid, anchors, predicted,
                             forward, cv::noArray(), window, 0, iterations,
                             cv::OPTFLOW_USE_INITIAL_FLOW);
    checkCancellation();
    auto returned = anchors;
    cv::calcOpticalFlowPyrLK(targetPyramid, referencePyramid, predicted, returned,
                             backward, cv::noArray(), window, 0, iterations,
                             cv::OPTFLOW_USE_INITIAL_FLOW);
    checkCancellation();

    const float maxStepSquared = settings.maximumCorrection * settings.maximumCorrection;
    const float roundTripSquared = settings.roundTripTolerance * settings.roundTripTolerance;
#pragma omp parallel for num_threads(settings.workers)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(anchors.size()); ++i) {
        const auto step = predicted[i] - initial[i];
        const auto roundTrip = returned[i] - anchors[i];
        const float roundTripErrorSquared = roundTrip.dot(roundTrip);
        if (dic::common::isCancellationRequested(cancellation)
            || !forward[i] || !backward[i]
            || !(step.dot(step) <= maxStepSquared && roundTripErrorSquared <= roundTripSquared)
            || !supportsLocalFlowSubset(reference, anchors[i], settings.radius)
            || !supportsLocalFlowSubset(target, predicted[i], settings.radius)) {
            continue;
        }
        const auto correlation = localFlowCorrelation(reference, target, anchors[i], predicted[i],
                                                      settings.radius);
        if (correlation >= settings.minimumCorrelation)
            results[i] = {predicted[i], correlation, roundTripErrorSquared};
    }
    checkCancellation();
    return results;
}

} // namespace dic::tracking2d
