#include "sequence3d_algorithm.h"
#include "algorithm/dic3d/sequence_match_work.h"

#include "reference_stereo_matcher.h"
#include "sequence3d_strain_calculator.h"
#include "stereo_calibration_loader.h"
#include "stereo_geometry.h"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// Limit only the calling task's OpenMP teams. Qt and other DIC jobs keep their own settings.
class SequenceThreadBudget
{
public:
    SequenceThreadBudget()
    {
#ifdef _OPENMP
        const int processors = omp_get_num_procs();
        const int budget = std::clamp(processors * 2 / 3, 1, 16);
        omp_set_num_threads(std::min(m_previous, budget));
#endif
    }

    ~SequenceThreadBudget()
    {
#ifdef _OPENMP
        omp_set_num_threads(m_previous);
#endif
    }

private:
#ifdef _OPENMP
    const int m_previous = omp_get_max_threads();
#endif
};


using dic::sequence3d::Sequence3DErrorCode;
using dic::sequence3d::Sequence3DException;
using dic::sequence3d::Sequence3DPhase;
using dic::sequence3d::Sequence3DProgress;
using dic::sequence3d::Sequence3DRequest;

// 仅在调用方提供进度对象时发布全局阶段，原子字段允许 UI 安全轮询。
void setPhase(Sequence3DProgress* progress, Sequence3DPhase phase)
{
    if (progress)
        progress->phase.store(static_cast<int>(phase));
}

// 所有长流程通过同一取消出口抛出专用异常，确保阶段转换和资源收尾语义一致。
void throwIfCanceled(const Sequence3DRequest& request)
{
    if (dic::common::isCancellationRequested(request.cancellationToken.get()))
        throw dic::common::DicCanceledException();
}

// 参考 POI 必须有限且远离边界，以同时容纳双侧二维 DIC 子区和插值支持域。
bool insideMargin(const cv::Point2d& point,
                  const cv::Size& size,
                  int margin)
{
    return std::isfinite(point.x) && std::isfinite(point.y)
        && point.x >= margin && point.y >= margin
        && point.x < size.width - margin
        && point.y < size.height - margin;
}

// 校验惰性加载帧是否非空且与相应参考相机尺寸一致，并在错误中记录相机侧和时间索引。
cv::Mat checkedFrame(const cv::Mat& frame,
                     const cv::Size& expected,
                     const char* side,
                     std::size_t index)
{
    if (frame.empty()) {
        std::ostringstream message;
        message << side << " frame " << index << " is empty";
        throw Sequence3DException(Sequence3DErrorCode::ImageLoadFailed,
                                  message.str());
    }
    if (frame.size() != expected) {
        std::ostringstream message;
        message << side << " frame " << index
                << " size does not match its reference";
        throw Sequence3DException(Sequence3DErrorCode::ImageSizeMismatch,
                                  message.str());
    }
    return frame;
}

// 确认内存模式或双侧同步加载器模式的帧数契约，左右图像绝不允许混用来源。
std::size_t validateAndGetFrameCount(const Sequence3DRequest& request)
{

    const bool hasLeftLoader = static_cast<bool>(request.leftFrameLoader);
    const bool hasRightLoader = static_cast<bool>(request.rightFrameLoader);
    if (hasLeftLoader != hasRightLoader) {
        throw Sequence3DException(
            Sequence3DErrorCode::InvalidRequest,
            "left and right loaders must be supplied together");
    }
    if (hasLeftLoader) {

        if (!request.leftFrames.empty() || !request.rightFrames.empty() ||
            request.frameCount == 0) {
            throw Sequence3DException(
                Sequence3DErrorCode::InvalidRequest,
                "loader mode requires a positive frame count and no frame vectors");
        }
        return request.frameCount;
    }

    if (request.leftFrames.empty() ||
        request.leftFrames.size() != request.rightFrames.size()) {
        throw Sequence3DException(
            Sequence3DErrorCode::FrameCountMismatch,
            "left and right frame counts must match and be nonzero");
    }
    return request.leftFrames.size();
}

// 以两条 DIC 配置中较大的子区半径校验所有左参考点，防止后续任一追踪阶段越界。
void validateReferencePoints(const Sequence3DRequest& request)
{
    if (request.leftReferencePoints.empty()) {
        throw Sequence3DException(Sequence3DErrorCode::InvalidRequest,
                                  "reference point list is empty");
    }

    const int margin = std::max(
        request.parameters.referenceStereo.subsetRadius,
        request.parameters.temporal.subsetRadius) + 2;
    for (const cv::Point2d& point : request.leftReferencePoints) {
        if (!insideMargin(point, request.leftReferenceImage.size(), margin)) {
            throw Sequence3DException(
                Sequence3DErrorCode::InvalidReferencePoint,
                "reference point is non-finite or outside the valid margin");
        }
    }
}

// 图像路径只是可选元数据；缺失时返回空字符串而不是阻断计算结果。
std::string pathAt(const std::vector<std::string>& paths, std::size_t index)
{
    return index < paths.size() ? paths[index] : std::string{};
}

// 预分配完整 POI 槽位并写入稳定编号，失败点也必须保留其原始索引。
void initializeFramePoints(
    std::vector<dic::sequence3d::Sequence3DPointResult>& points,
    int frameIndex)
{
    for (std::size_t i = 0; i < points.size(); ++i) {
        points[i].pointIndex = i;
        points[i].leftTracking.pointIndex = i;
        points[i].rightTracking.pointIndex = i;
        points[i].leftTracking.frameIndex = frameIndex;
        points[i].rightTracking.frameIndex = frameIndex;
    }
}

// 将同一时刻的左右二维跟踪结果装配为完整 3D 帧，并仅对双侧有效点进行几何重建。
dic::sequence3d::Sequence3DFrameResult assembleFrame(
    const dic::tracking2d::Tracking2DFrameResult& leftFrame,
    const dic::tracking2d::Tracking2DFrameResult& rightFrame,
    const std::vector<std::size_t>& trackedPointIndices,
    const dic::sequence3d::Sequence3DReferenceResult& reference,
    const dic::sequence3d::StereoGeometry& geometry,
    const Sequence3DRequest& request,
    Sequence3DProgress* progress)
{
    // Tracking2D 的帧号从 2 开始，而输入路径和帧向量从 0 开始，需显式换算。
    const std::size_t originalPointCount = reference.points.size();
    const int frameOffset = leftFrame.frameIndex - 2;
    dic::sequence3d::Sequence3DFrameResult frame;
    frame.frameIndex = leftFrame.frameIndex;
    if (frameOffset >= 0) {
        const std::size_t index = static_cast<std::size_t>(frameOffset);
        frame.leftImagePath = pathAt(request.leftFramePaths, index);
        frame.rightImagePath = pathAt(request.rightFramePaths, index);
    }
    frame.points.resize(originalPointCount);
    initializeFramePoints(frame.points, frame.frameIndex);

    // 几何输入与原始帧槽位分离保存；只有双侧跟踪成功的点才进入去畸变和三角化。
    std::vector<dic::sequence3d::RawStereoPointPair> rawPairs;
    std::vector<std::size_t> geometryOriginalIndices;
    rawPairs.reserve(originalPointCount);
    geometryOriginalIndices.reserve(originalPointCount);

    // Each compact temporal index maps to the same reference point on both cameras.
    for (std::size_t compactIndex = 0; compactIndex < trackedPointIndices.size(); ++compactIndex) {
        const auto index = trackedPointIndices[compactIndex];
        const auto& anchor = reference.points[index];
        auto& point = frame.points[index];
        point.leftTracking = leftFrame.points[compactIndex];
        point.leftTracking.pointIndex = index;
        point.leftTrackingValid = point.leftTracking.valid;
        auto measurement = rightFrame.points[compactIndex];
        measurement.pointIndex = index;
        // The same-camera tracker measures displacement at the nearest reference
        // pixel. Apply it to the stereo subpixel anchor before reconstruction.
        measurement.currentX = anchor.rightReferencePoint.x + measurement.u;
        measurement.currentY = anchor.rightReferencePoint.y + measurement.v;
        // Keep the public right tracking fields relative to the left reference.
        measurement.x = anchor.leftReferencePoint.x;
        measurement.y = anchor.leftReferencePoint.y;
        measurement.u = measurement.currentX - measurement.x;
        measurement.v = measurement.currentY - measurement.y;
        frame.points[index].rightTracking = measurement;
        frame.points[index].rightTrackingValid = measurement.valid;
    }

    // 无效二维坐标不允许进入 OpenCV 几何接口；每 64 点轮询一次取消以兼顾吞吐和响应性。
    for (std::size_t i = 0; i < originalPointCount; ++i) {

        if (i % 64 == 0)
            throwIfCanceled(request);
        dic::sequence3d::Sequence3DPointResult& point = frame.points[i];
        if (!reference.points[i].reference3DValid) {
            point.failureReason =
                dic::sequence3d::Sequence3DPointFailureReason::ReferenceGeometryUnavailable;
            if (progress)
                progress->reconstruction.completed.fetch_add(1);
            continue;
        }
        if (!point.leftTrackingValid) {
            point.failureReason =
                dic::sequence3d::Sequence3DPointFailureReason::LeftTrackingFailed;
            if (progress)
                progress->reconstruction.completed.fetch_add(1);
            continue;
        }
        if (!point.rightTrackingValid) {
            point.failureReason =
                dic::sequence3d::Sequence3DPointFailureReason::RightTrackingFailed;
            if (progress)
                progress->reconstruction.completed.fetch_add(1);
            continue;
        }
        rawPairs.push_back({i,
                            {point.leftTracking.currentX,
                             point.leftTracking.currentY},
                            {point.rightTracking.currentX,
                             point.rightTracking.currentY}});
        geometryOriginalIndices.push_back(i);
        if (progress)
            progress->reconstruction.completed.fetch_add(1);
    }

    throwIfCanceled(request);
    // reconstruct 的输出和 rawPairs 同序，再通过 geometryOriginalIndices 恢复到完整 POI 槽位。
    const auto geometryResults = geometry.reconstruct(rawPairs);
    for (std::size_t i = 0; i < geometryResults.size(); ++i) {
        const std::size_t originalIndex = geometryOriginalIndices[i];
        dic::sequence3d::Sequence3DPointResult& point =
            frame.points[originalIndex];
        const auto& geometryResult = geometryResults[i];
        if (!geometryResult.threeDValid) {
            point.failureReason =
                dic::sequence3d::Sequence3DPointFailureReason::CurrentGeometryInvalid;
            continue;
        }

        point.currentPoint = geometryResult.point;
        point.current3DValid = true;
        point.displacement = geometryResult.point
            - reference.points[originalIndex].referencePoint;
        point.displacementValid = true;
    }

    throwIfCanceled(request);
    // 有效点统计从最终标记派生，保证与每个点的失败原因判断完全一致。
    for (const auto& point : frame.points) {
        if (point.current3DValid)
            ++frame.current3DValidPoints;
        if (point.displacementValid) {
            ++frame.displacementValidPoints;
        }
    }
    throwIfCanceled(request);
    return frame;
}

}

namespace dic::sequence3d {

// 3D DIC 顶层编排：标定、参考立体匹配、双侧时间跟踪、逐帧重建/应变和结果发布。
Sequence3DResult runSequence3D(const Sequence3DRequest& request)
{
    const SequenceThreadBudget budget;
    // 所有异常分支共享该进度对象，以将完成、取消和失败状态准确反馈给调用方。
    Sequence3DProgress* progress = request.progress;
    try {

        throwIfCanceled(request);

        // 左右参考图必须同步且同尺寸，这是标定校正、参考立体匹配和后续 POI 坐标系的共同前提。
        if (request.leftReferenceImage.empty() ||
            request.rightReferenceImage.empty()) {
            throw Sequence3DException(Sequence3DErrorCode::InvalidRequest,
                                      "reference images must not be empty");
        }
        if (request.leftReferenceImage.size() !=
            request.rightReferenceImage.size()) {
            throw Sequence3DException(
                Sequence3DErrorCode::ImageSizeMismatch,
                "left and right reference image sizes must match");
        }

        // 在加载任何时间帧前完成帧数和参考 POI 校验，避免运行至中途才发现输入契约错误。
        const std::size_t frameCount = validateAndGetFrameCount(request);
        validateReferencePoints(request);
        if (!request.leftFrameLoader) {

            for (std::size_t i = 0; i < frameCount; ++i) {
                (void)checkedFrame(request.leftFrames[i],
                                   request.leftReferenceImage.size(),
                                   "left", i);
                (void)checkedFrame(request.rightFrames[i],
                                   request.rightReferenceImage.size(),
                                   "right", i);
            }
        }

        publishMatchWorkTotals(
            progress,
            static_cast<std::uint64_t>(request.leftReferencePoints.size()),
            static_cast<std::uint64_t>(frameCount));

        // 标定尺寸必须严格等于参考图尺寸，否则校正投影矩阵对应错误的像素坐标范围。
        setPhase(progress, Sequence3DPhase::LoadingCalibration);
        StereoCalibrationData calibration = loadStereoCalibrationFile(
            request.calibrationFilePath, request.leftReferenceImage.size());
        if (calibration.imageSize != request.leftReferenceImage.size()) {
            throw Sequence3DException(
                Sequence3DErrorCode::ImageSizeMismatch,
                "calibration image size does not match the reference images");
        }

        // 几何对象预计算校正和投影矩阵，之后每一帧复用同一标定坐标系。
        StereoGeometry geometry(calibration);

        setPhase(progress, Sequence3DPhase::MatchingReference);
        // 先建立每个左参考 POI 的右参考对应点，才能定义参考三维坐标与后续三维位移。
        ReferenceStereoMatchResult stereo = matchReferenceStereo(
            request.leftReferenceImage,
            request.rightReferenceImage,
            request.leftReferencePoints,
            request.parameters.referenceStereo,
            progress ? &progress->referenceStereo : nullptr,
            request.cancellationToken,
            &geometry,
            request.rejectOnSparseStereoCheck);

        // 输出元数据独立于帧缓存策略，便于流式消费者在不保留全部帧时仍解释单位和应变参数。
        Sequence3DResult result;
        result.leftReferenceSize = request.leftReferenceImage.size();
        result.rightReferenceSize = request.rightReferenceImage.size();
        result.calibrationUnit = calibration.unit;
        result.strainParameters = request.parameters.strain;

        const std::size_t originalPointCount =
            request.leftReferencePoints.size();
        result.reference.points.resize(originalPointCount);
        std::vector<RawStereoPointPair> referencePairs;
        referencePairs.reserve(originalPointCount);

        // 即使参考立体匹配失败也保留一个原始索引槽位，使用默认无效右点保持几何结果可对齐。
        for (std::size_t i = 0; i < originalPointCount; ++i) {
            Sequence3DReferencePointResult& point = result.reference.points[i];
            point.pointIndex = i;
            point.leftReferencePoint = request.leftReferencePoints[i];
            point.stereoMatch = stereo.points[i];
            point.stereoMatch.pointIndex = i;
            point.referenceStereoValid = point.stereoMatch.valid;

            if (point.referenceStereoValid) {
                point.rightReferencePoint = {
                    point.stereoMatch.currentX,
                    point.stereoMatch.currentY,
                };
            }
            referencePairs.push_back({i,
                point.leftReferencePoint, point.rightReferencePoint});
        }

        // 几何模块返回与 referencePairs 等长的结果，失败点仍可按原始索引写入精确失败原因。
        const auto referenceGeometry = geometry.reconstruct(referencePairs);

        for (std::size_t i = 0; i < originalPointCount; ++i) {
            Sequence3DReferencePointResult& point = result.reference.points[i];
            const StereoGeometryPointResult& geometryPoint = referenceGeometry[i];
            point.reference3DValid = point.referenceStereoValid
                && geometryPoint.threeDValid;
            if (point.reference3DValid) {
                point.referencePoint = geometryPoint.point;
                ++result.reference.reference3DValidPoints;
            }
            if (point.referenceStereoValid)
                ++result.reference.referenceStereoValidPoints;

            if (!point.referenceStereoValid) {
                point.failureReason =
                    Sequence3DPointFailureReason::ReferenceStereoMatchFailed;
            } else if (!geometryPoint.correctionValid ||
                       !geometryPoint.threeDValid) {
                point.failureReason =
                    Sequence3DPointFailureReason::ReferenceGeometryInvalid;
            }
        }

        if (result.reference.reference3DValidPoints == 0) {
            throw Sequence3DException(Sequence3DErrorCode::TrackingFailed,
                u8"参考图逐点匹配完成，但没有有效三维点。请核对标定、左右相机顺序和 ROI。");
        }

        if (progress) {
            // 重建进度包含一次参考筛选和每个时间帧的完整 POI 检查。

            progress->reconstruction.total.store(
                static_cast<std::uint64_t>(originalPointCount
                    + originalPointCount * frameCount));
            progress->reconstruction.completed.store(
                static_cast<std::uint64_t>(originalPointCount));
            progress->reconstruction.state.store(
                dic::common::DicProgress::Running);
        }

        // Points without a reference 3D position cannot contribute to any
        // displacement frame. Keep their public result slots, but skip tracking.
        std::vector<std::size_t> trackedPointIndices;
        trackedPointIndices.reserve(result.reference.reference3DValidPoints);
        dic::tracking2d::Tracking2DRequest leftRequest;
        leftRequest.referenceImage = request.leftReferenceImage;
        leftRequest.points.reserve(result.reference.reference3DValidPoints);
        for (const auto& point : result.reference.points) {
            if (point.reference3DValid) {
                trackedPointIndices.push_back(point.pointIndex);
                leftRequest.points.push_back(point.leftReferencePoint);
            }
        }
        leftRequest.parameters = request.parameters.temporal;
        const bool computeStrain =
            request.parameters.strain.type != Sequence3DStrainType::DisplacementOnly;
        dic::tracking2d::configureFullFieldTemporalTracking(leftRequest, computeStrain);
        leftRequest.framePaths = request.leftFramePaths;
        leftRequest.progress = progress ? &progress->leftTracking : nullptr;
        leftRequest.cancellationToken = request.cancellationToken;
        if (request.leftFrameLoader) {
            // 惰性加载的边界同时检查取消和图像尺寸，避免坏帧进入二维 DIC。

            leftRequest.frameCount = frameCount;
            leftRequest.frameLoader = [&request](std::size_t index) {
                throwIfCanceled(request);
                return checkedFrame(request.leftFrameLoader(index),
                                    request.leftReferenceImage.size(),
                                    "left", index);
            };
        } else {
            leftRequest.frames = request.leftFrames;
        }

        // 先持久化和回调，再按开关决定是否缓存，以支持低内存流式处理。
        const auto publishFrame = [&](Sequence3DFrameResult frame) {
            if (request.resultFrameStore) {
                if (frame.frameIndex < 2) {
                    throw Sequence3DException(
                        Sequence3DErrorCode::TrackingFailed,
                        "3D frame store received an invalid frame index");
                }
                std::string error;
                if (!request.resultFrameStore->append(
                        static_cast<std::size_t>(frame.frameIndex - 2),
                        frame,
                        &error)) {
                    throw Sequence3DException(
                        Sequence3DErrorCode::TrackingFailed,
                        "failed to persist 3D frame: " + error);
                }
            }
            if (request.frameFinished)
                request.frameFinished(result, frame);
            throwIfCanceled(request);
            if (request.storeFramesInMemory)
                result.frames.push_back(std::move(frame));
        };

        // Use the stereo reference match only to link the cameras. Each time
        // sequence tracks texture from its own camera's reference image.
        dic::tracking2d::Tracking2DRequest rightRequest;
        rightRequest.referenceImage = request.rightReferenceImage;
        rightRequest.points.reserve(trackedPointIndices.size());
        for (const auto pointIndex : trackedPointIndices) {
            const auto& point = result.reference.points[pointIndex].rightReferencePoint;
            rightRequest.points.emplace_back(std::round(point.x), std::round(point.y));
        }
        rightRequest.parameters = request.parameters.temporal;
        dic::tracking2d::configureFullFieldTemporalTracking(rightRequest, computeStrain);
        rightRequest.framePaths = request.rightFramePaths;
        rightRequest.progress = progress ? &progress->rightTracking : nullptr;
        rightRequest.cancellationToken = request.cancellationToken;
        if (request.rightFrameLoader) {

            rightRequest.frameCount = frameCount;
            rightRequest.frameLoader = [&request](std::size_t index) {
                throwIfCanceled(request);
                return checkedFrame(request.rightFrameLoader(index),
                                    request.rightReferenceImage.size(),
                                    "right", index);
            };
        } else {
            rightRequest.frames = request.rightFrames;
        }

        dic::tracking2d::Tracking2DSession leftTracking(leftRequest);
        dic::tracking2d::Tracking2DSession rightTracking(rightRequest);
        for (std::size_t index = 0; index < frameCount; ++index) {
            setPhase(progress, Sequence3DPhase::TrackingLeft);
            const auto leftFrame = leftTracking.nextFrame();
            setPhase(progress, Sequence3DPhase::TrackingRight);
            const auto rightFrame = rightTracking.nextFrame();
            if (leftFrame.frameIndex != rightFrame.frameIndex
                || leftFrame.points.size() != trackedPointIndices.size()
                || rightFrame.points.size() != trackedPointIndices.size()) {
                throw Sequence3DException(
                    Sequence3DErrorCode::TrackingFailed,
                    "temporal tracking returned incompatible stereo frames");
            }

            setPhase(progress, Sequence3DPhase::Reconstructing);
            auto frame = assembleFrame(leftFrame, rightFrame, trackedPointIndices,
                                       result.reference, geometry, request, progress);
            if (request.parameters.strain.type != Sequence3DStrainType::DisplacementOnly) {
                calculateSequence3DStrain(result.reference, frame, request.parameters.strain,
                                          request.cancellationToken.get());
            }
            publishFrame(std::move(frame));
        }

        setPhase(progress, Sequence3DPhase::Finished);
        if (progress) {
            progress->reconstruction.state.store(
                dic::common::DicProgress::Finished);
        }
        return result;
    } catch (const dic::common::DicCanceledException&) {
        // 取消不是算法错误，必须保留专用异常类型供 UI 或任务调度器区别处理。

        setPhase(progress, Sequence3DPhase::Canceled);
        throw;
    } catch (const Sequence3DException&) {
        // 已分类的领域异常直接透传，避免覆盖更精确的错误码。

        setPhase(progress, Sequence3DPhase::Failed);
        throw;
    } catch (const std::exception& error) {
        // 未知底层异常统一映射为跟踪阶段失败，同时保留原始诊断文本。

        setPhase(progress, Sequence3DPhase::Failed);
        throw Sequence3DException(Sequence3DErrorCode::TrackingFailed,
                                  error.what());
    }
}

}
