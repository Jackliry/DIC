#pragma once

#include "reference_stereo_matcher.h"
#include "stereo_geometry.h"
#include "algorithm/dic2d/engine/algorithm_parallelism.h"
#include "algorithm/dic2d/temporal/validated_local_flow.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace dic::sequence3d::detail {

inline void checkReferenceCancellation(const dic::common::DicCancellationToken* cancellation)
{
    if (dic::common::isCancellationRequested(cancellation))
        throw dic::common::DicCanceledException();
}

struct ReferenceCylinder
{
    cv::Vec3d axis;
    cv::Vec3d center;
    double radius;
};

inline double cylinderResidual(const cv::Vec3d& point, const ReferenceCylinder& cylinder)
{
    const cv::Vec3d offset = point - cylinder.center;
    return cv::norm(offset - cylinder.axis * offset.dot(cylinder.axis)) - cylinder.radius;
}

inline ReferenceCylinder cylinderFromParameters(const cv::Vec<double, 5>& p)
{
    cv::Vec3d axis(p[0], 1.0, p[1]);
    axis /= cv::norm(axis);
    return {axis, {p[2], 0.0, p[3]}, p[4]};
}

inline double cylinderFitCost(const std::vector<cv::Vec3d>& points,
                             const ReferenceCylinder& cylinder, double cutoff)
{
    double cost = 0.0;
    for (const auto& point : points) {
        const double residual = std::abs(cylinderResidual(point, cylinder));
        cost += residual <= cutoff ? residual * residual : cutoff * (2.0 * residual - cutoff);
    }
    return cost;
}

inline std::optional<ReferenceCylinder> fitReferenceCylinder(
    const std::vector<cv::Point3d>& points, const dic::common::DicCancellationToken* cancellation)
{
    if (points.size() < 80)
        return std::nullopt;

    const auto coordinateMedian = [&points](const auto coordinate) {
        std::vector<double> values;
        values.reserve(points.size());
        for (const auto& p : points)
            values.push_back(coordinate(p));
        const auto middle = values.begin() + values.size() / 2;
        std::nth_element(values.begin(), middle, values.end());
        return *middle;
    };
    const cv::Vec3d origin(coordinateMedian([](const auto& p) { return p.x; }),
                           coordinateMedian([](const auto& p) { return p.y; }),
                           coordinateMedian([](const auto& p) { return p.z; }));
    const double scale = coordinateMedian([&origin](const auto& p) {
        return cv::norm(cv::Vec3d(p.x, p.y, p.z) - origin);
    });
    if (!std::isfinite(scale) || scale <= 0.0)
        return std::nullopt;

    std::vector<cv::Vec3d> samples;
    std::vector<cv::Vec3d> check;
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto& p = points[i];
        const auto v = (cv::Vec3d(p.x, p.y, p.z) - origin) / scale;
        if (cv::norm(v) <= 4.0)
            (i % 5 == 0 ? check : samples).push_back(v);
    }
    if (samples.size() < points.size() / 2 || check.size() < 12)
        return std::nullopt;

    const cv::PCA pca(cv::Mat(samples).reshape(1), cv::noArray(), cv::PCA::DATA_AS_ROW);
    const auto& data = pca.eigenvectors;
    cv::Vec3d axis(data.at<double>(0, 0), data.at<double>(0, 1), data.at<double>(0, 2));
    if (std::abs(axis[1]) < 0.82)
        return std::nullopt;
    if (axis[1] < 0)
        axis = -axis;

    // A circle fit in the plane normal to the dominant axis initializes
    // the subsequent robust joint fit of the center, radius and tilt.
    cv::Vec3d u = cv::Vec3d(1, 0, 0) - axis * axis[0];
    u /= cv::norm(u);
    const auto v = u.cross(axis);
    cv::Mat1d circle(static_cast<int>(samples.size()), 3);
    cv::Mat1d squared(static_cast<int>(samples.size()), 1);
    for (int i = 0; i < circle.rows; ++i) {
        const double x = samples[i].dot(u);
        const double y = samples[i].dot(v);
        circle(i, 0) = 2.0 * x;
        circle(i, 1) = 2.0 * y;
        circle(i, 2) = 1.0;
        squared(i) = x * x + y * y;
    }
    cv::Mat1d circleFit;
    if (!cv::solve(circle, squared, circleFit, cv::DECOMP_SVD))
        return std::nullopt;
    const double radiusSquared = circleFit(2) + circleFit(0) * circleFit(0)
        + circleFit(1) * circleFit(1);
    if (radiusSquared < 0.04 || radiusSquared > 64.0)
        return std::nullopt;
    auto center = u * circleFit(0) + v * circleFit(1);
    center -= axis * (center[1] / axis[1]);
    cv::Vec<double, 5> params(axis[0] / axis[1], axis[2] / axis[1],
                              center[0], center[2], std::sqrt(radiusSquared));

    const double cutoff = 0.018 * params[4];
    cv::Mat1d jacobian(static_cast<int>(samples.size()), 5);
    cv::Mat1d residuals(static_cast<int>(samples.size()), 1);
    for (int iteration = 0; iteration < 18; ++iteration) {
        checkReferenceCancellation(cancellation);
        const auto cylinder = cylinderFromParameters(params);
        const double axisLength = cv::norm(cv::Vec3d(params[0], 1, params[1]));
        for (int i = 0; i < jacobian.rows; ++i) {
            const auto offset = samples[i] - cylinder.center;
            const double axial = offset.dot(cylinder.axis);
            const auto perpendicular = offset - cylinder.axis * axial;
            const double length = std::max(1e-8, cv::norm(perpendicular));
            const auto normal = perpendicular / length;
            const double residual = length - cylinder.radius;
            const double weight = std::sqrt(cutoff / std::max(cutoff, std::abs(residual)));
            jacobian(i, 0) = -weight * axial * normal[0] / axisLength;
            jacobian(i, 1) = -weight * axial * normal[2] / axisLength;
            jacobian(i, 2) = -weight * normal[0];
            jacobian(i, 3) = -weight * normal[2];
            jacobian(i, 4) = -weight;
            residuals(i) = -weight * residual;
        }
        cv::Mat1d delta;
        if (!cv::solve(jacobian, residuals, delta, cv::DECOMP_SVD) || !cv::checkRange(delta))
            return std::nullopt;
        const cv::Vec<double, 5> update(delta(0), delta(1), delta(2), delta(3), delta(4));
        if (cv::norm(update) < 1e-5)
            break;
        const double baseCost = cylinderFitCost(samples, cylinder, cutoff);
        bool accepted = false;
        for (double step = 1.0; step >= 0.125; step *= 0.5) {
            const auto trial = params + update * step;
            const auto test = cylinderFromParameters(trial);
            if (test.radius >= 0.20 && test.radius <= 8.0 && test.axis[1] >= 0.82
                && cylinderFitCost(samples, test, cutoff) < baseCost) {
                params = trial;
                accepted = true;
                break;
            }
        }
        if (!accepted)
            break;
    }

    auto cylinder = cylinderFromParameters(params);
    const auto closeToSurface = [&cylinder](const auto& sample) {
        return std::abs(cylinderResidual(sample, cylinder)) < 0.018 * cylinder.radius;
    };
    if (std::count_if(samples.begin(), samples.end(), closeToSurface) * 5
            < static_cast<std::ptrdiff_t>(samples.size() * 4)
        || std::count_if(check.begin(), check.end(), closeToSurface) * 5
            < static_cast<std::ptrdiff_t>(check.size() * 4)) {
        return std::nullopt;
    }

    double minAngle = std::numeric_limits<double>::infinity();
    double maxAngle = -minAngle;
    cv::Vec3d centralNormal = -cylinder.center;
    centralNormal -= cylinder.axis * centralNormal.dot(cylinder.axis);
    if (cv::norm(centralNormal) <= 0.0)
        return std::nullopt;
    centralNormal /= cv::norm(centralNormal);
    const auto tangent = cylinder.axis.cross(centralNormal);
    for (const auto& sample : check) {
        if (!closeToSurface(sample))
            continue;
        const auto offset = sample - cylinder.center;
        const double angle = std::atan2(offset.dot(tangent), offset.dot(centralNormal));
        minAngle = std::min(minAngle, angle);
        maxAngle = std::max(maxAngle, angle);
    }
    if (!(maxAngle - minAngle >= 0.28))
        return std::nullopt;

    cylinder.center = cylinder.center * scale + origin;
    cylinder.radius *= scale;
    return cylinder;
}

inline std::optional<ReferenceStereoMatchResult> matchCylindricalReference(
    const cv::Mat& left, const cv::Mat& right, const std::vector<cv::Point2d>& points,
    const std::vector<cv::Point3d>& seeds, const StereoGeometry& geometry,
    const dic::tracking2d::Tracking2DParameters& parameters,
    const dic::common::DicCancellationToken* cancellation)
{
    const auto cylinder = fitReferenceCylinder(seeds, cancellation);
    if (!cylinder)
        return std::nullopt;

    std::vector<cv::Point2f> positions;
    positions.reserve(points.size());
    for (const auto& point : points)
        positions.emplace_back(point);
    const auto bounds = cv::boundingRect(positions);
    const int radius = dic::tracking2d::normalizeTracking2DParameters(parameters).subsetRadius;
    const int border = radius + 5;
    const auto crop = cv::Rect(bounds.x - border, bounds.y - border,
                               bounds.width + 2 * border, bounds.height + 2 * border)
        & cv::Rect(0, 0, left.cols, left.rows);
    if (crop.empty() || crop.area() > 2000000)
        return std::nullopt;

    std::vector<cv::Point2d> pixels;
    pixels.reserve(crop.area());
    for (int y = crop.y; y < crop.y + crop.height; ++y) {
        checkReferenceCancellation(cancellation);
        for (int x = crop.x; x < crop.x + crop.width; ++x)
            pixels.emplace_back(x, y);
    }
    const auto rays = geometry.rectifiedLeftRays(pixels);
    const cv::Vec3d camera = geometry.rectifiedRightCameraCenter();
    const auto offset = cylinder->center - cylinder->axis * cylinder->center.dot(cylinder->axis);
    const double c = offset.dot(offset) - cylinder->radius * cylinder->radius;
    std::vector<cv::Point3d> surface;
    std::vector<std::size_t> pixelIndices;
    surface.reserve(pixels.size());
    pixelIndices.reserve(pixels.size());
    for (std::size_t i = 0; i < rays.size(); ++i) {
        if (i % 4096 == 0)
            checkReferenceCancellation(cancellation);
        const cv::Vec3d ray(rays[i].x, rays[i].y, 1.0);
        const auto d = ray - cylinder->axis * ray.dot(cylinder->axis);
        const double a = d.dot(d);
        const double b = d.dot(offset);
        const double discriminant = b * b - a * c;
        if (!(a > 0.0 && discriminant > 0.0))
            continue;
        const double depth = (b - std::sqrt(discriminant)) / a;
        if (!(depth > 0.0))
            continue;
        const auto point = ray * depth;
        const auto radial = point - cylinder->center;
        const auto normal = radial - cylinder->axis * radial.dot(cylinder->axis);
        const auto direction = camera - point;
        if (normal.dot(direction) <= 0.10 * cylinder->radius * cv::norm(direction))
            continue;
        surface.emplace_back(point);
        pixelIndices.push_back(i);
    }
    if (surface.empty())
        return std::nullopt;

    const auto projected = geometry.projectRectifiedToRight(surface);
    cv::Mat_<cv::Vec2f> map(crop.size(), cv::Vec2f(-1.0f, -1.0f));
    cv::Mat1b supported(crop.size(), uchar(0));
    for (std::size_t i = 0; i < projected.size(); ++i) {
        const auto& p = projected[i];
        if (!(p.x >= 0 && p.y >= 0 && p.x < right.cols - 1 && p.y < right.rows - 1))
            continue;
        const auto idx = pixelIndices[i];
        const int y = static_cast<int>(idx / crop.width);
        const int x = static_cast<int>(idx % crop.width);
        map(y, x) = cv::Vec2f(static_cast<float>(p.x), static_cast<float>(p.y));
        supported(y, x) = 255;
    }
    const int patchSupport = 2 * (radius + 2) + 1;
    cv::erode(supported, supported, cv::getStructuringElement(cv::MORPH_RECT,
              {patchSupport, patchSupport}), {-1, -1}, 1, cv::BORDER_CONSTANT, cv::Scalar(0));
    const cv::Point2f origin(crop.tl());
    std::vector<cv::Point2f> anchors;
    std::vector<std::size_t> indices;
    anchors.reserve(points.size());
    indices.reserve(points.size());
    for (std::size_t i = 0; i < positions.size(); ++i) {
        const auto position = positions[i] - origin;
        if (supported(cvRound(position.y), cvRound(position.x))) {
            anchors.push_back(position);
            indices.push_back(i);
        }
    }
    if (anchors.size() * 5 < points.size() * 3)
        return std::nullopt;

    cv::Mat warped;
    cv::remap(right, warped, map, cv::Mat(), cv::INTER_LINEAR);
    cv::Mat normalizedLeft, normalizedRight;
    const auto contrast = cv::createCLAHE(2.5, {12, 12});
    const auto leftPatch = left(crop);
    contrast->apply(leftPatch, normalizedLeft);
    contrast->apply(warped, normalizedRight);
    std::vector<cv::Mat> referencePyramid;
    const dic::tracking2d::LocalFlowSettings settings{
        radius, 4.5f, 0.45f, std::max(0.82, parameters.znccThreshold),
        opencorr::internal::algorithmWorkerCount()};
    const auto matches = dic::tracking2d::validatedLocalFlow(
        referencePyramid, leftPatch, warped, normalizedLeft, normalizedRight,
        anchors, anchors, settings, cancellation);

    std::vector<RawStereoPointPair> pairs;
    pairs.reserve(matches.size());
    for (std::size_t i = 0; i < matches.size(); ++i) {
        if (i % 4096 == 0)
            checkReferenceCancellation(cancellation);
        const auto& match = matches[i];
        if (match.correlation < settings.minimumCorrelation)
            continue;
        const int x = static_cast<int>(match.target.x);
        const int y = static_cast<int>(match.target.y);
        if (!supported(y, x))
            continue;
        const float fx = match.target.x - x;
        const float fy = match.target.y - y;
        const auto upper = map(y, x) * (1.0f - fx) + map(y, x + 1) * fx;
        const auto lower = map(y + 1, x) * (1.0f - fx) + map(y + 1, x + 1) * fx;
        const auto target = upper * (1.0f - fy) + lower * fy;
        pairs.push_back({i, points[indices[i]], {target[0], target[1]}});
    }

    ReferenceStereoMatchResult result;
    result.points.resize(points.size());
    for (std::size_t i = 0; i < points.size(); ++i) {
        auto& point = result.points[i];
        point.frameIndex = 2;
        point.pointIndex = i;
        point.currentX = point.x = points[i].x;
        point.currentY = point.y = points[i].y;
    }
    std::size_t accepted = 0;
    const auto checks = geometry.reconstruct(pairs);
    for (std::size_t i = 0; i < checks.size(); ++i) {
        if (!checks[i].threeDValid)
            continue;
        const auto& pair = pairs[i];
        const auto index = indices[pair.pointIndex];
        auto& point = result.points[index];
        point.frameIndex = 2;
        point.pointIndex = index;
        point.x = pair.left.x;
        point.y = pair.left.y;
        point.currentX = pair.right.x;
        point.currentY = pair.right.y;
        point.u = pair.right.x - pair.left.x;
        point.v = pair.right.y - pair.left.y;
        point.correlation = matches[pair.pointIndex].correlation;
        point.mode = dic::tracking2d::MatchMode::FirstFrame;
        point.valid = true;
        ++accepted;
    }
    if (accepted * 5 < points.size() * 3)
        return std::nullopt;
    checkReferenceCancellation(cancellation);
    return result;
}

} // namespace dic::sequence3d::detail
