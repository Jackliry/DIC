#include "reference_stereo_matcher.h"
#include "reference_cylinder_match.h"
#include "stereo_geometry.h"

#include <opencv2/features2d.hpp>
#include <opencv2/flann.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace {

using dic::sequence3d::RawStereoPointPair;
using dic::sequence3d::StereoGeometry;

struct StereoSearchHints
{
    std::vector<cv::Point2d> displacements;
    std::vector<cv::Point3d> referenceSeeds;
    int searchRadius = 0;
};

StereoSearchHints approximateDisparities(
    const cv::Mat& left, const cv::Mat& right, const std::vector<cv::Point2d>& points,
    const StereoGeometry& geometry,
    const std::shared_ptr<dic::common::DicCancellationToken>& cancellation,
    bool rejectOnSparseStereoCheck)
{
    constexpr int seedRadius = 48;
    constexpr float ratio = 0.78F;
    if (points.size() < 32 || left.type() != CV_8UC1 || right.type() != CV_8UC1)
        return {};

    std::vector<cv::Point2f> positions;
    positions.reserve(points.size());
    for (const auto& point : points)
        positions.emplace_back(static_cast<float>(point.x), static_cast<float>(point.y));
    const auto bounds = cv::boundingRect(positions);
    const auto roi = cv::Rect(bounds.x - seedRadius, bounds.y - seedRadius,
                              bounds.width + 2 * seedRadius, bounds.height + 2 * seedRadius)
        & cv::Rect(0, 0, left.cols, left.rows);
    if (roi.empty())
        return {};

    auto sift = cv::SIFT::create(5000, 3, 0.015);
    std::vector<cv::KeyPoint> leftFeatures;
    std::vector<cv::KeyPoint> rightFeatures;
    cv::Mat leftDescriptors, rightDescriptors;
    sift->detectAndCompute(left(roi), cv::noArray(), leftFeatures, leftDescriptors);
    if (dic::common::isCancellationRequested(cancellation.get()))
        throw dic::common::DicCanceledException();
    sift->setNFeatures(8000);
    sift->detectAndCompute(right, cv::noArray(), rightFeatures, rightDescriptors);
    if (dic::common::isCancellationRequested(cancellation.get()))
        throw dic::common::DicCanceledException();
    if (leftDescriptors.empty() || rightDescriptors.rows < 2)
        return {};

    cv::FlannBasedMatcher matcher;
    std::vector<std::vector<cv::DMatch>> candidates;
    matcher.knnMatch(leftDescriptors, rightDescriptors, candidates, 2);
    std::vector<std::vector<cv::DMatch>> reverse;
    if (leftDescriptors.rows >= 2)
        matcher.knnMatch(rightDescriptors, leftDescriptors, reverse, 2);
    std::vector<RawStereoPointPair> sparsePairs;
    for (const auto& neighbors : candidates) {
        if (neighbors.size() < 2 || neighbors[0].distance >= ratio * neighbors[1].distance)
            continue;
        const auto& candidate = neighbors[0];
        if (!reverse.empty()) {
            const auto& back = reverse[candidate.trainIdx];
            if (back.size() < 2 || back[0].trainIdx != candidate.queryIdx
                || back[0].distance >= ratio * back[1].distance)
                continue;
        }
        const cv::Point2d leftPoint = cv::Point2d(leftFeatures[candidate.queryIdx].pt)
            + cv::Point2d(roi.x, roi.y);
        const cv::Point2d rightPoint = rightFeatures[candidate.trainIdx].pt;
        sparsePairs.push_back({sparsePairs.size(), leftPoint, rightPoint});
    }

    std::vector<cv::Point2f> seedLocations;
    std::vector<cv::Point2d> seedDisplacements;
    std::vector<double> epipolarErrors;
    std::size_t offEpipolar = 0;
    StereoSearchHints hints;
    for (const auto& reconstructed : geometry.reconstruct(sparsePairs)) {
        if (rejectOnSparseStereoCheck && reconstructed.correctionValid) {
            epipolarErrors.push_back(reconstructed.epipolarErrorPixels);
            if (reconstructed.epipolarErrorPixels > 2.0)
                ++offEpipolar;
        }
        if (!reconstructed.threeDValid)
            continue;
        const auto& pair = sparsePairs[reconstructed.pointIndex];
        seedLocations.emplace_back(static_cast<float>(pair.left.x), static_cast<float>(pair.left.y));
        seedDisplacements.push_back(pair.right - pair.left);
        if (geometry.hasWideView())
            hints.referenceSeeds.push_back(reconstructed.point);
    }
    if (epipolarErrors.size() >= 32 && offEpipolar * 3 > epipolarErrors.size() * 2) {
        const auto median = epipolarErrors.begin() + epipolarErrors.size() / 2;
        std::nth_element(epipolarErrors.begin(), median, epipolarErrors.end());
        std::ostringstream diagnostic;
        diagnostic << u8"参考图与双目标定的极线几何不一致。"
                   << offEpipolar << "/" << epipolarErrors.size()
                   << u8" 个双向匹配超过 2 px，中位数 "
                   << std::fixed << std::setprecision(2) << *median
                   << u8" px。请核对标定文件、相机顺序及参考图同步。";
        throw dic::sequence3d::Sequence3DException(
            dic::sequence3d::Sequence3DErrorCode::InvalidCalibration, diagnostic.str());
    }
    if (seedLocations.size() < 6)
        return {};

    // Initialize the dense DIC searches from nearby calibrated sparse correspondences.
    // The existing subset solver still verifies and refines each image match.
    const cv::Mat data = cv::Mat(seedLocations).reshape(1);
    const cv::Mat queries = cv::Mat(positions).reshape(1);
    cv::Mat indices, squaredDistances;
    cv::flann::Index index(data, cv::flann::KDTreeIndexParams(1));
    index.knnSearch(queries, indices, squaredDistances, 1, cv::flann::SearchParams(32));
    std::size_t nearby = 0;
    for (int i = 0; i < queries.rows; ++i) {
        if (squaredDistances.at<float>(i) <= seedRadius * seedRadius)
            ++nearby;
    }

    // Use a local search when calibrated seeds cover most of the ROI. The
    // dense subset correlation and triangulation still validate each point.
    const bool wellSeeded = nearby * 3 >= points.size() * 2;
    const bool partlySeeded = seedLocations.size() >= 24 && nearby * 4 >= points.size();
    hints.searchRadius = wellSeeded ? 16 : partlySeeded ? 24 : 0;
    hints.displacements.resize(points.size());
    for (int i = 0; i < queries.rows; ++i) {
        if (hints.searchRadius > 0 || squaredDistances.at<float>(i) <= seedRadius * seedRadius)
            hints.displacements[i] = seedDisplacements[indices.at<int>(i)];
    }
    return hints;
}

} // namespace

// 参考双目匹配只计算左参考点在右参考图中的像素对应关系；标定校正与三角化由后续几何模块处理。
namespace dic::sequence3d {

// 将左右参考图包装为一次二维序列跟踪，左图定义参考坐标，右图是唯一目标帧。
ReferenceStereoMatchResult matchReferenceStereo(
    const cv::Mat& leftReference,
    const cv::Mat& rightReference,
    const std::vector<cv::Point2d>& leftPoints,
    const dic::tracking2d::Tracking2DParameters& parameters,
    dic::common::DicProgress* progress,
    const std::shared_ptr<dic::common::DicCancellationToken>& cancellationToken,
    const StereoGeometry* geometry,
    bool rejectOnSparseStereoCheck)
{
    // 复用统一的二维 DIC 管线，保证子区、收敛阈值和取消行为与时序位移计算一致。
    dic::tracking2d::Tracking2DRequest request;

    // 点索引不重排：返回的右图对应点必须与左参考三维点建立一一关系。
    request.referenceImage = leftReference;

    request.frames = {rightReference};

    request.points = leftPoints;

    request.parameters = parameters;
    request.progress = progress;
    request.cancellationToken = cancellationToken;

    // 只有一个目标帧，保存在内存中才能直接取得每个 POI 的匹配快照。
    request.storeFramesInMemory = true;

    try {
        if (geometry) {
            try {
                auto hints = approximateDisparities(
                    leftReference, rightReference, leftPoints, *geometry, cancellationToken,
                    rejectOnSparseStereoCheck);
                if (geometry->hasWideView()) {
                    auto verified = detail::matchCylindricalReference(
                        leftReference, rightReference, leftPoints, hints.referenceSeeds,
                        *geometry, parameters, cancellationToken.get());
                    if (verified) {
                        if (progress) {
                            progress->total.store(leftPoints.size());
                            progress->completed.store(leftPoints.size());
                            progress->state.store(dic::common::DicProgress::Finished);
                        }
                        return std::move(*verified);
                    }
                }
                request.initialDisplacements = std::move(hints.displacements);
                request.initialSearchRadius = hints.searchRadius;
            } catch (const cv::Exception&) {
                // A sparse initializer is optional. Retain the normal dense search fallback.
            }
        }
        // API 契约要求恰好一帧且点数完整；不完整结果会导致双目对的索引错位。

        const dic::tracking2d::Tracking2DResult tracking =
            dic::tracking2d::runTracking2D(request);

        if (tracking.frames.size() != 1 ||
            tracking.frames.front().points.size() != leftPoints.size()) {
            throw Sequence3DException(
                Sequence3DErrorCode::TrackingFailed,
                "reference stereo tracking returned an unexpected result shape");
        }

        return {tracking.frames.front().points};
    } catch (const dic::common::DicCanceledException&) {
        // 取消语义由序列 3D 编排器统一处理，不能转换为普通跟踪失败。

        throw;
    } catch (const Sequence3DException&) {
        // 已携带 3D 错误码的异常保持原样，避免覆盖上游的具体诊断。

        throw;
    } catch (const std::exception& error) {
        // 将二维实现细节映射到参考双目阶段可识别的领域错误码。

        throw Sequence3DException(
            Sequence3DErrorCode::TrackingFailed,
            std::string("reference stereo tracking failed: ") + error.what());
    }
}

}
