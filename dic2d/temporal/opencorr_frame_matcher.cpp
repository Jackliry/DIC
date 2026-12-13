#include "opencorr_frame_matcher.h"
#include "algorithm/dic2d/engine/algorithm_parallelism.h"
#include "hybrid_sequence_propagation.h"
#include "validated_local_flow.h"

#include <opencv2/imgproc.hpp>
#include <optional>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <mutex>
#include <stdexcept>

namespace seqdic
{
namespace
{

// 接受 OpenCV 常见的灰度、BGR 和 BGRA 输入，并在进入 OpenCorr 前统一为 8 位单通道图像。
cv::Mat ensureGray8(const cv::Mat& image)
{
    if (image.empty())
    {
        throw std::invalid_argument("image must not be empty");
    }
    if (image.type() == CV_8UC1)
    {
        return image;
    }
    if (image.channels() == 3)
    {
        cv::Mat gray;
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
        return gray;
    }
    if (image.channels() == 4)
    {
        cv::Mat gray;
        cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
        return gray;
    }
    throw std::invalid_argument("unsupported image type");
}

// 用 cv_mat 保存实际像素；仅在参考图需要时填充 Eigen 副本，目标图避免无用复制。
opencorr::Image2D makeImage2D(const cv::Mat& image,
                               bool populate_eigen_copy = true)
{
    cv::Mat gray = ensureGray8(image);
    opencorr::Image2D out(
        gray.cols, gray.rows, false, populate_eigen_copy);
    out.cv_mat = gray;
    if (populate_eigen_copy)
        cv::cv2eigen(out.cv_mat, out.eg_mat);
    out.width = out.cv_mat.cols;
    out.height = out.cv_mat.rows;
    out.size = static_cast<unsigned int>(out.width * out.height);
    return out;
}

// 初始化 POI 的子区半径和整数搜索初值；首帧路径传入绝对预测，补救路径从零增量开始。
void seedPoi(
    opencorr::POI2D& poi,
    int subset_radius,
    cv::Point2d initial_displacement)
{
    poi.subset_radius.x = static_cast<float>(subset_radius);
    poi.subset_radius.y = static_cast<float>(subset_radius);
    poi.deformation.u = static_cast<float>(initial_displacement.x);
    poi.deformation.v = static_cast<float>(initial_displacement.y);
    poi.result.zncc = 0.0f;
}

// OpenCorr 形函数存储的是相对恒等映射的梯度分量，因此对角线需要加一恢复 F 矩阵。
dic::common::DeformationGradient2D deformationGradientFromPoi(
    const opencorr::POI2D& poi)
{
    dic::common::DeformationGradient2D gradient;
    gradient.xx = 1.0 + static_cast<double>(poi.deformation.ux);
    gradient.xy = static_cast<double>(poi.deformation.uy);
    gradient.yx = static_cast<double>(poi.deformation.vx);
    gradient.yy = 1.0 + static_cast<double>(poi.deformation.vy);
    return gradient;
}

// 首帧匹配的平移直接解释为相对参考帧的总位移，并同时验证相关系数和形函数有限性。
MatchResult makeAbsoluteResult(const opencorr::POI2D& poi, double threshold)
{
    MatchResult result = MatchResult::absolute(
        {static_cast<double>(poi.deformation.u),
         static_cast<double>(poi.deformation.v)},
        static_cast<double>(poi.result.zncc));
    result.deformationGradient = deformationGradientFromPoi(poi);
    result.success = std::isfinite(result.zncc) && result.zncc >= threshold
        && result.deformationGradient.isFinite();
    return result;
}

// 前帧补救只产生本帧增量位移，调用方将其与历史总位移和历史形函数复合。
MatchResult makeIncrementalResult(const opencorr::POI2D& poi, double threshold)
{
    MatchResult result = MatchResult::incremental(
        {static_cast<double>(poi.deformation.u),
         static_cast<double>(poi.deformation.v)},
        static_cast<double>(poi.result.zncc));
    result.deformationGradient = deformationGradientFromPoi(poi);
    result.success = std::isfinite(result.zncc) && result.zncc >= threshold
        && result.deformationGradient.isFinite();
    return result;
}

std::optional<cv::Point2d> estimateFrameTranslation(
    const cv::Mat& reference, const cv::Mat& target,
    const std::vector<PointState>& states,
    const dic::common::DicCancellationToken* cancellation)
{
    constexpr int probes = 11;
    constexpr int patchRadius = 25;
    constexpr int searchRadius = 192;
    constexpr int patchSide = 2 * patchRadius + 1;
    if (states.size() < probes)
        return std::nullopt;

    const cv::Rect referenceBounds(0, 0, reference.cols, reference.rows);
    const cv::Rect targetBounds(0, 0, target.cols, target.rows);
    std::vector<cv::Point> displacements;
    for (int i = 0; i < probes; ++i) {
        if (dic::common::isCancellationRequested(cancellation))
            throw dic::common::DicCanceledException();
        const auto& state = states[(2 * i + 1) * states.size() / (2 * probes)];
        const auto origin = cv::Point(cvRound(state.initial_position.x),
                                      cvRound(state.initial_position.y));
        const auto position = state.initial_position + state.previous_absolute_displacement;
        const auto predicted = cv::Point(cvRound(position.x), cvRound(position.y));
        const cv::Rect pattern(origin.x - patchRadius, origin.y - patchRadius, patchSide, patchSide);
        const auto search = cv::Rect(predicted.x - patchRadius - searchRadius,
                                     predicted.y - patchRadius - searchRadius,
                                     patchSide + 2 * searchRadius, patchSide + 2 * searchRadius)
            & targetBounds;
        if ((referenceBounds & pattern) != pattern || search.width < patchSide
            || search.height < patchSide)
            continue;
        cv::Scalar brightness, contrast;
        cv::meanStdDev(reference(pattern), brightness, contrast);
        if (contrast[0] < 2.0)
            continue;
        cv::Mat correlation;
        cv::matchTemplate(target(search), reference(pattern), correlation, cv::TM_CCOEFF_NORMED);
        double score = 0.0;
        cv::Point best;
        cv::minMaxLoc(correlation, nullptr, &score, nullptr, &best);
        if (score >= 0.87)
            displacements.push_back(search.tl() + best - pattern.tl());
    }
    if (displacements.size() < 5)
        return std::nullopt;

    // Only seed a near-uniform shift. For nonuniform motion the normal per-point
    // prediction remains in use and the same solver still computes every result.
    for (const auto& center : displacements) {
        cv::Point2d sum;
        int votes = 0;
        for (const auto& candidate : displacements) {
            const auto offset = candidate - center;
            if (offset.dot(offset) <= 16) {
                sum += cv::Point2d(candidate);
                ++votes;
            }
        }
        if (votes >= 5 && votes * 2 > static_cast<int>(displacements.size()))
            return sum * (1.0 / votes);
    }
    return std::nullopt;
}

std::optional<cv::Point2d> findUniqueTemplateSeed(
    const cv::Mat& reference, const cv::Mat& target, const cv::Rect& pattern,
    int peakRadius, double threshold)
{
    if (pattern.empty() || (cv::Rect(0, 0, reference.cols, reference.rows) & pattern) != pattern
        || pattern.width > target.cols || pattern.height > target.rows)
        return std::nullopt;

    cv::Scalar mean, deviation;
    cv::meanStdDev(reference(pattern), mean, deviation);
    if (deviation[0] < 2.0)
        return std::nullopt;

    cv::Mat scores;
    cv::matchTemplate(target, reference(pattern), scores, cv::TM_CCOEFF_NORMED);
    cv::Point peak;
    double best = 0.0;
    cv::minMaxLoc(scores, nullptr, &best, nullptr, &peak);
    if (!std::isfinite(best) || best < threshold)
        return std::nullopt;

    // Ignore nearby samples of the same peak when checking for an ambiguous match.
    const cv::Rect peakArea(peak.x - peakRadius, peak.y - peakRadius,
                            2 * peakRadius + 1, 2 * peakRadius + 1);
    scores(peakArea & cv::Rect(0, 0, scores.cols, scores.rows)).setTo(-1.0f);
    double second = 0.0;
    cv::minMaxLoc(scores, nullptr, &second);
    constexpr double minimumPeakGap = 0.04;
    if (best - second < minimumPeakGap)
        return std::nullopt;

    return cv::Point2d(peak - pattern.tl());
}

// 在首帧内搜索测点周围的相似副峰，避免在快速运动后将同一周期内的高分当作正确位置。
bool hasRepeatedTexture(const cv::Mat& reference, cv::Point center, int radius)
{
    const auto bounds = cv::Rect(0, 0, reference.cols, reference.rows);
    const auto patch = cv::Rect(center.x - radius, center.y - radius, 2 * radius + 1, 2 * radius + 1);
    if ((patch & bounds) != patch)
        return false;
    const auto region = cv::Rect(center.x - 3 * radius, center.y - 3 * radius,
                                 6 * radius + 1, 6 * radius + 1) & bounds;
    cv::Mat scores;
    cv::matchTemplate(reference(region), reference(patch), scores, cv::TM_CCOEFF_NORMED);
    const auto peak = patch.tl() - region.tl();
    scores(cv::Rect(peak.x - 2, peak.y - 2, 5, 5) & cv::Rect(0, 0, scores.cols, scores.rows)).setTo(-1);
    double second = 0;
    cv::minMaxLoc(scores, nullptr, &second);
    return second >= 0.88;
}

// 仅供视频引伸计使用。所有测点共享当前帧的缩略图，正常跟踪不创建它。
struct RecoveryFrame {
    cv::Mat reduced;
    std::once_flag ready;

    const cv::Mat& quarter(const cv::Mat& image)
    {
        std::call_once(ready, [&] {
            cv::Mat half;
            cv::pyrDown(image, half);
            cv::pyrDown(half, reduced);
        });
        return reduced;
    }
};

// 缩略图只负责给出候选位置。回到原图在小范围内验证局部纹理，最终仍由
// 首帧 ICGN 求亚像素坐标，不能将粗搜索峰值直接当作应变测量结果。
std::optional<cv::Point2d> coarseRecoverySeed(
    const cv::Mat& reference, const cv::Mat& target, RecoveryFrame& frame,
    cv::Point center, int subsetRadius, int contextRadius)
{
    constexpr int scale = 4;
    const int radius = std::clamp(contextRadius, 32, 64);
    const int support = radius + radius / 3;
    const cv::Rect source(center.x - support, center.y - support, 2 * support + 1, 2 * support + 1);
    if ((source & cv::Rect(0, 0, reference.cols, reference.rows)) != source)
        return std::nullopt;

    const auto& small = frame.quarter(target);
    const int side = 2 * radius + 1;
    const int fineRadius = std::min(radius, std::max(14, subsetRadius));
    const int fineSide = 2 * fineRadius + 1;
    // 先尝试平移，再用正负转角补救。对相似峰不作强行选择。
    for (double angle : {0.0, 10.0, -10.0}) {
        auto rotation = cv::getRotationMatrix2D(cv::Point2f(support, support), angle, 1.0);
        rotation.at<double>(0, 2) += radius - support;
        rotation.at<double>(1, 2) += radius - support;
        cv::Mat patch, half, coarse;
        cv::warpAffine(reference(source), patch, rotation, {side, side});
        cv::pyrDown(patch, half);
        cv::pyrDown(half, coarse);
        const auto peak = findUniqueTemplateSeed(coarse, small,
            {0, 0, coarse.cols, coarse.rows}, 1, 0.52);
        if (!peak)
            continue;
        const cv::Point approximate(cvRound(peak->x * scale) + radius,
                                    cvRound(peak->y * scale) + radius);
        constexpr int margin = scale + 1;
        const auto window = cv::Rect(approximate.x - fineRadius - margin,
            approximate.y - fineRadius - margin, fineSide + 2 * margin, fineSide + 2 * margin)
            & cv::Rect(0, 0, target.cols, target.rows);
        if (window.width < fineSide || window.height < fineSide)
            continue;
        const cv::Rect pattern(radius - fineRadius, radius - fineRadius, fineSide, fineSide);
        const auto offset = findUniqueTemplateSeed(patch, target(window), pattern, 2, 0.65);
        if (offset)
            return *offset + cv::Point2d(window.tl() + cv::Point(radius, radius) - center);
    }
    return std::nullopt;
}

std::optional<cv::Point2d> findRecoverySeed(
    const cv::Mat& reference, const cv::Mat& target, RecoveryFrame& frame, const PointState& state,
    const MatchResult& result, int subsetRadius, double threshold, bool repeated)
{
    const cv::Point center(cvRound(state.initial_position.x), cvRound(state.initial_position.y));
    // 周期点阵需要更多外围信息区分同形散斑，普通纹理保持较小窗口以适应局部变形。
    const int contextRadius = (repeated ? 6 : 3) * subsetRadius;
    const cv::Rect referenceBounds(0, 0, reference.cols, reference.rows);
    const cv::Rect context = cv::Rect(center.x - contextRadius, center.y - contextRadius,
                                    2 * contextRadius + 1, 2 * contextRadius + 1) & referenceBounds;
    const cv::Rect subset(center.x - subsetRadius, center.y - subsetRadius,
                         2 * subsetRadius + 1, 2 * subsetRadius + 1);
    const int peakRadius = std::max(3, subsetRadius / 2);
    if (context.area() >= 4 * subset.area()) {
        if (result.success) {
            // 用拟合得到的仿射变换检查周围纹理，避免把正常的亚像素平移和转动
            // 误判为失配，也避免局部重复散斑只凭中心子区的高分通过。
            const auto& gradient = result.deformationGradient;
            const auto origin = cv::Point2d(context.tl()) - state.initial_position;
            const auto position = state.initial_position + result.displacement;
            cv::Matx23d transform(gradient.xx, gradient.xy,
                position.x + gradient.xx * origin.x + gradient.xy * origin.y,
                gradient.yx, gradient.yy,
                position.y + gradient.yx * origin.x + gradient.yy * origin.y);
            cv::Mat aligned, score;
            cv::warpAffine(target, aligned, transform, context.size(), cv::INTER_LINEAR | cv::WARP_INVERSE_MAP);
            cv::matchTemplate(aligned, reference(context), score, cv::TM_CCOEFF_NORMED);
            if (score.at<float>(0, 0) >= (repeated ? 0.99 : 0.95))
                return std::nullopt;
        }
        if (const auto seed = coarseRecoverySeed(reference, target, frame, center, subsetRadius, contextRadius))
            return seed;
        // 靠近边界或细密散斑降采样后无法区分时，保留原分辨率的唯一峰检查。
        if (const auto seed = findUniqueTemplateSeed(reference, target, context, peakRadius,
                                                    std::max(0.85, threshold)))
            return seed;
    }
    if (result.success)
        return std::nullopt;
    return findUniqueTemplateSeed(reference, target, subset, peakRadius, threshold);
}

bool needsLocalTranslation(const HybridFramePointMatch& match, cv::Point2d shift)
{
    const auto difference = match.total_displacement - shift;
    return !match.success || difference.dot(difference) > 64.0;
}

std::optional<cv::Point2d> agreedLocalTranslation(std::vector<cv::Point2d>& neighbors)
{
    if (neighbors.size() < 6)
        return std::nullopt;

    const auto middle = neighbors.begin() + neighbors.size() / 2;
    std::nth_element(neighbors.begin(), middle, neighbors.end(),
                     [](const auto& a, const auto& b) { return a.x < b.x; });
    const double x = middle->x;
    std::nth_element(neighbors.begin(), middle, neighbors.end(),
                     [](const auto& a, const auto& b) { return a.y < b.y; });
    const cv::Point2d median(x, middle->y);

    const auto votes = std::count_if(neighbors.begin(), neighbors.end(), [&](const auto& value) {
        const auto residual = value - median;
        return residual.dot(residual) <= 1.5 * 1.5;
    });
    return static_cast<std::size_t>(votes) * 4 >= neighbors.size() * 3
        ? std::optional<cv::Point2d>(median) : std::nullopt;
}

void useFirstFrameMatch(HybridFramePointMatch& result, const PointState& state,
                        const MatchResult& refined)
{
    result.match = refined;
    result.mode = MatchMode::FirstFrame;
    result.total_displacement = refined.displacement;
    result.current_position = state.initial_position + refined.displacement;
    result.success = true;
}

void recoverLocalTranslations(const cv::Mat& reference, const cv::Mat& target,
                              const std::vector<PointState>& states, cv::Point2d shift,
                              const SequenceConfig& config,
                              dic::common::DicCancellationToken* cancellation, int threadCount,
                              std::vector<HybridFramePointMatch>& matches)
{
    // The frame-wide estimate is only a search center. Each recovered subset
    // must independently meet the correlation requirement.
    constexpr int searchRadius = 3;
    const int radius = config.subset_radius;
    const int width = 2 * radius + 1;
    const cv::Rect referenceBounds(0, 0, reference.cols, reference.rows);
    const cv::Rect targetBounds(0, 0, target.cols, target.rows);
    const double cutoff = std::max(0.88, config.zncc_threshold);
    const auto peakOffset = [](double lower, double middle, double upper) {
        const double curvature = lower - 2.0 * middle + upper;
        return curvature < -1e-6 ? std::clamp(0.5 * (lower - upper) / curvature, -0.5, 0.5)
                                 : 0.0;
    };

#pragma omp parallel for num_threads(threadCount)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(matches.size()); ++i) {
        if (dic::common::isCancellationRequested(cancellation)
            || !needsLocalTranslation(matches[i], shift))
            continue;
        const auto& state = states[i];
        const auto anchor = state.initial_position;
        const cv::Point origin(cvRound(anchor.x), cvRound(anchor.y));
        const cv::Point predicted(cvRound(anchor.x + shift.x), cvRound(anchor.y + shift.y));
        const cv::Rect pattern(origin.x - radius, origin.y - radius, width, width);
        const cv::Rect search(predicted.x - radius - searchRadius,
                              predicted.y - radius - searchRadius,
                              width + 2 * searchRadius, width + 2 * searchRadius);
        if ((referenceBounds & pattern) != pattern || (targetBounds & search) != search)
            continue;

        cv::Scalar brightness, contrast;
        cv::meanStdDev(reference(pattern), brightness, contrast);
        if (contrast[0] < 2.0)
            continue;

        cv::Mat scores;
        cv::matchTemplate(target(search), reference(pattern), scores, cv::TM_CCOEFF_NORMED);
        double score = 0.0;
        cv::Point best;
        cv::minMaxLoc(scores, nullptr, &score, nullptr, &best);
        if (!std::isfinite(score) || score < cutoff || best.x <= 0 || best.x >= scores.cols - 1
            || best.y <= 0 || best.y >= scores.rows - 1) {
            continue;
        }
        const cv::Point2d subpixel(
            peakOffset(scores.at<float>(best.y, best.x - 1), score, scores.at<float>(best.y, best.x + 1)),
            peakOffset(scores.at<float>(best.y - 1, best.x), score, scores.at<float>(best.y + 1, best.x)));
        const auto displacement = cv::Point2d(search.tl() + best - pattern.tl()) + subpixel;
        auto& match = matches[i];
        match.point_index = static_cast<std::size_t>(i);
        match.mode = MatchMode::FirstFrame;
        match.match = MatchResult::absolute(displacement, score);
        match.total_displacement = displacement;
        match.current_position = anchor + displacement;
        match.success = true;
    }
    if (dic::common::isCancellationRequested(cancellation))
        throw dic::common::DicCanceledException();
}

struct IndexRange
{
    std::size_t begin = 0; // 条带在全局点数组中的首个包含索引。
    std::size_t end = 0; // 条带在全局点数组中的排他结束索引。
};

// 将点索引平均分配到工作线程；余数优先分配给前几个条带以保持总覆盖完整。
std::vector<IndexRange> buildIndexRanges(std::size_t total, int worker_count)
{
    const std::size_t safe_threads =
        static_cast<std::size_t>(std::max(1, worker_count));
    std::vector<IndexRange> ranges;
    ranges.reserve(safe_threads);

    const std::size_t base = total / safe_threads;
    const std::size_t extra = total % safe_threads;
    std::size_t begin = 0;
    for (std::size_t i = 0; i < safe_threads; ++i)
    {
        const std::size_t count = base + (i < extra ? 1 : 0);
        ranges.push_back(IndexRange{begin, begin + count});
        begin += count;
    }
    return ranges;
}

// 显式生成条带索引，使混合传播器可以保留其局部可靠种子列表而无需读取其他条带。
std::vector<std::size_t> indicesForRange(IndexRange range)
{
    std::vector<std::size_t> indices;
    indices.reserve(range.end - range.begin);
    for (std::size_t i = range.begin; i < range.end; ++i)
    {
        indices.push_back(i);
    }
    return indices;
}

} // namespace

OpenCorrFrameMatcher::OpenCorrFrameMatcher(
    SequenceConfig config,
    float convergence_criterion,
    int max_iterations,
    float integer_search_stop_zncc,
    dic::common::DicCancellationToken* cancellation)
    : config_(config),
      worker_count_(opencorr::internal::algorithmWorkerCount()),
      convergence_criterion_(convergence_criterion),
      max_iterations_(std::max(1, max_iterations)),
      integer_search_stop_zncc_(integer_search_stop_zncc),
      cancellation_(cancellation)
{
    // worker_count_ 取统一算法线程策略，避免单个匹配器绕过应用级并发限制。
}

// 缓存不可变首帧和首帧 POI；后续所有时间帧共享该参考侧预处理结果。
void OpenCorrFrameMatcher::prepareFirstFrame(
    const cv::Mat& first_frame,
    const std::vector<PointState>& states)
{
    if (dic::common::isCancellationRequested(cancellation_))
        throw dic::common::DicCanceledException();

    // 首帧缓存必须在取消检查之后创建，防止取消请求留下半初始化的大图对象。
    cached_first_frame_ =
        std::make_unique<opencorr::Image2D>(makeImage2D(first_frame));

    if (dic::common::isCancellationRequested(cancellation_))
        throw dic::common::DicCanceledException();

    // 只保存参考坐标；每一帧都会根据 PointState 写入不同的位移初值。
    // 每次重新选点都重新检查周期性，避免重用上次标距的纹理信息。
    repeatedTextures_.clear();
    if (config_.reacquire_lost_points) {
        const auto& gray = cached_first_frame_->cv_mat;
        repeatedTextures_.reserve(states.size());
        for (const auto& state : states)
            repeatedTextures_.push_back(hasRepeatedTexture(gray,
                cv::Point(cvRound(state.initial_position.x), cvRound(state.initial_position.y)),
                config_.subset_radius));
    }
    cached_first_points_.clear();
    localFlowReferencePyramid_.clear();
    referenceInverseHessians_.clear();
    referenceHessianReady_.clear();
    cached_first_points_.reserve(states.size());
    for (const PointState& state : states)
    {
        cached_first_points_.push_back({
            static_cast<float>(state.initial_position.x),
            static_cast<float>(state.initial_position.y)});
    }

    // 参考侧积分图、子区模板和梯度由该实例复用，目标侧数据按帧替换。
    first_frame_dic_ = std::make_unique<opencorr::HybridDic2DStripParallel>(
        config_.subset_radius,
        convergence_criterion_,
        static_cast<float>(max_iterations_),
        integer_search_stop_zncc_);
    first_frame_dic_->setCancellationToken(cancellation_);
    first_frame_dic_->setReferenceImage(*cached_first_frame_);
    first_frame_dic_->prepareReference();

    if (dic::common::isCancellationRequested(cancellation_))
        throw dic::common::DicCanceledException();

    if (dic::common::isCancellationRequested(cancellation_))
        throw dic::common::DicCanceledException();
}

std::vector<MatchResult> OpenCorrFrameMatcher::matchToFirstFrame(
    const cv::Mat& first_frame,
    const cv::Mat& current_frame,
    const std::vector<PointState>& states)
{
    // 兼容非混合调用方的批量首帧匹配入口，不涉及前帧补救状态。
    std::vector<MatchResult> results;
    results.reserve(states.size());
    if (states.empty())
    {
        return results;
    }

    // 点数变化意味着参考 POI 缓存失配，必须重新准备以避免索引错位。
    if (!cached_first_frame_ || !first_frame_dic_
        || cached_first_points_.size() != states.size())
    {
        prepareFirstFrame(first_frame, states);
    }

    opencorr::Image2D tar = makeImage2D(current_frame, false);

    // 每个 POI 的初值来自上次成功的绝对位移，优先从连续运动附近开始搜索。
    std::vector<opencorr::POI2D> poi_queue;
    poi_queue.reserve(states.size());
    for (std::size_t i = 0; i < states.size(); ++i)
    {
        const cv::Point2f& point = cached_first_points_[i];
        opencorr::POI2D poi(point.x, point.y);
        seedPoi(poi, config_.subset_radius, states[i].previous_absolute_displacement);
        poi_queue.push_back(poi);
    }

    // 每帧只更新目标侧积分图，参考侧缓存保持不变以减少重复采样和梯度计算。
    first_frame_dic_->setTargetImage(tar);
    first_frame_dic_->prepareTarget();
    first_frame_dic_->computeWithRecycledFirstFrameReferences(poi_queue);

    for (const opencorr::POI2D& poi : poi_queue)
    {
        results.push_back(makeAbsoluteResult(poi, config_.zncc_threshold));
    }
    return results;
}

bool OpenCorrFrameMatcher::supportsHybridFrameMatching() const
{
    // 该实现提供条带内可靠种子传播和上一帧增量补救，分析器可使用混合入口。
    return true;
}

// 并行执行首帧绝对匹配与前帧增量补救；返回数组按全局点索引定位而非条带完成顺序。
std::vector<HybridFramePointMatch> OpenCorrFrameMatcher::matchFrameHybrid(
    const cv::Mat& first_frame,
    const cv::Mat& previous_frame,
    const cv::Mat& current_frame,
    const std::vector<PointState>& states,
    PointCompletionCallback on_point_completed,
    dic::common::DicCancellationToken* cancellation)
{
    std::vector<LocalMatch> localMatches;
    std::optional<cv::Point2d> shift;
    std::size_t localSuccess = 0;
    std::size_t directSuccess = 0;
    if (config_.use_local_displacement_tracking && states.size() >= 32) {
        try {
            const bool continuous = std::any_of(states.begin(), states.end(), [](const auto& state) {
                return state.has_successful_previous;
            });
            if (!continuous)
                shift = estimateFrameTranslation(first_frame, current_frame, states, cancellation);
            if (continuous || shift) {
                const cv::Mat reference = ensureGray8(first_frame);
                const cv::Mat target = ensureGray8(current_frame);
                std::vector<cv::Point2f> anchors, predicted;
                anchors.reserve(states.size());
                predicted.reserve(states.size());
                for (const auto& state : states) {
                    anchors.emplace_back(state.initial_position);
                    predicted.emplace_back(state.initial_position
                        + shift.value_or(state.previous_absolute_displacement));
                }
                const dic::tracking2d::LocalFlowSettings settings{
                    config_.subset_radius, 3.5f, 0.2f,
                    std::max(0.92, config_.zncc_threshold), worker_count_};
                const auto verified = dic::tracking2d::validatedLocalFlow(
                    localFlowReferencePyramid_, reference, target, reference, target,
                    anchors, std::move(predicted), settings, cancellation);
                localMatches.resize(states.size());
                // Accept direct translation for strain only with tight photometric
                // and forward/backward agreement. Use other matches as ICGN seeds.
                constexpr double strainTranslationMinZncc = 0.98;
                constexpr float strainTranslationRoundTrip = 0.07f;
                for (std::size_t i = 0; i < verified.size(); ++i) {
                    const auto& flow = verified[i];
                    if (flow.correlation < settings.minimumCorrelation)
                        continue;
                    auto& local = localMatches[i];
                    local.match = MatchResult::absolute(
                        cv::Point2d(flow.target) - states[i].initial_position, flow.correlation);
                    local.requiresRefinement = config_.refine_local_displacement_tracking
                        && (flow.correlation < strainTranslationMinZncc
                            || flow.roundTripErrorSquared
                                > strainTranslationRoundTrip * strainTranslationRoundTrip);
                    ++localSuccess;
                    directSuccess += !local.requiresRefinement;
                }
            }
        } catch (const cv::Exception&) {
            localMatches.clear();
            localSuccess = 0;
            directSuccess = 0;
        }
    }

    const double anchorCorrelation = std::max(0.98, config_.zncc_threshold);
    if (!config_.refine_local_displacement_tracking && !states.empty() && directSuccess == states.size()
        && std::all_of(localMatches.begin(), localMatches.end(), [&](const auto& local) {
            return local.match.zncc >= anchorCorrelation;
        })) {
        std::vector<HybridFramePointMatch> results(states.size());
        for (std::size_t i = 0; i < results.size(); ++i) {
            if (dic::common::isCancellationRequested(cancellation))
                throw dic::common::DicCanceledException();
            auto& result = results[i];
            result.point_index = i;
            result.mode = MatchMode::FirstFrame;
            result.match = localMatches[i].match;
            result.total_displacement = result.match.displacement;
            result.current_position = states[i].initial_position + result.total_displacement;
            result.success = true;
            if (on_point_completed)
                on_point_completed();
        }
        return results;
    }

    if (!shift && config_.estimate_frame_translation && localSuccess * 10 < states.size() * 9)
        shift = estimateFrameTranslation(first_frame, current_frame, states, cancellation);
    std::vector<PointState> seededStates;
    if (shift) {
        seededStates = states;
        for (auto& state : seededStates)
            state.previous_absolute_displacement = *shift;
    }
    const auto& predictions = shift ? seededStates : states;
    const int searchRadius = config_.estimate_frame_translation
        ? (shift || localSuccess * 10 >= states.size() * 9 ? 32 : 128)
        : config_.initial_search_radius;
    auto results = matchFrameOnce(first_frame, previous_frame, current_frame, predictions,
                                  on_point_completed, cancellation, worker_count_, searchRadius,
                                  localMatches);
    if (shift && !config_.refine_local_displacement_tracking
        && std::any_of(results.begin(), results.end(), [&](const auto& result) {
            return needsLocalTranslation(result, *shift);
        })) {
        recoverLocalTranslations(first_frame, current_frame, states, *shift, config_,
                                 cancellation, worker_count_, results);
    }
    // If the solver failed before returning any usable candidate, rebuild its
    // caches before advancing the sequence. Progress was reported by the first pass.
    if (worker_count_ > 1 && !results.empty()
        && std::all_of(results.begin(), results.end(), [](const auto& match) {
            return !match.success && match.match.zncc < 0.0;
        })) {
        prepareFirstFrame(first_frame, predictions);
        results = matchFrameOnce(first_frame, previous_frame, current_frame, predictions,
                                 {}, cancellation, 1, searchRadius, localMatches);
    }
    return results;
}

std::vector<HybridFramePointMatch> OpenCorrFrameMatcher::matchFrameOnce(
    const cv::Mat& first_frame,
    const cv::Mat& previous_frame,
    const cv::Mat& current_frame,
    const std::vector<PointState>& states,
    PointCompletionCallback on_point_completed,
    dic::common::DicCancellationToken* cancellation,
    int threadCount, int searchRadius, const std::vector<LocalMatch>& localMatches)
{
    // 空测点集合直接返回；非空时先绑定本次调用的取消令牌，再确保首帧缓存有效。
    std::vector<HybridFramePointMatch> empty;
    if (states.empty())
    {
        return empty;
    }

    cancellation_ = cancellation;
    // 缩略图在本帧内按需构建，跨帧不复用旧图。
    RecoveryFrame recoveryFrame;
    const cv::Mat recoveryReference = config_.reacquire_lost_points ? ensureGray8(first_frame) : cv::Mat();
    const cv::Mat recoveryTarget = config_.reacquire_lost_points ? ensureGray8(current_frame) : cv::Mat();

    if (!cached_first_frame_ || !first_frame_dic_
        || cached_first_points_.size() != states.size())
    {
        prepareFirstFrame(first_frame, states);
    }

    // 目标图及其预处理结果在所有条带间只读共享，避免每个工作线程重复构建积分图。
    auto tar = std::make_shared<opencorr::Image2D>(
        makeImage2D(current_frame, false));
    if (dic::common::isCancellationRequested(cancellation))
        throw dic::common::DicCanceledException();
    auto prepared_target = opencorr::PreparedTarget2D::create(tar);

    first_frame_dic_->setCancellationToken(cancellation);
    first_frame_dic_->setPreparedTarget(prepared_target);
    first_frame_dic_->setSearchRadius(searchRadius);

    // Reuse the fixed reference inverse Hessian per POI without retaining the
    // much larger per-pixel gradient arrays from every subset.
    constexpr std::size_t referenceCacheBudget = 128u * 1024u * 1024u;
    if (config_.estimate_frame_translation && referenceInverseHessians_.empty()
        && states.size() <= referenceCacheBudget / (sizeof(Matrix12f) + sizeof(std::uint8_t))) {
        referenceInverseHessians_.resize(states.size());
        referenceHessianReady_.resize(states.size());
    }

    using RescueReferenceContext =
        opencorr::HybridDic2DStripParallel::SubpixelReferenceContext;
    // 前帧补救上下文在第一次真正需要时构建一次，所有条带共享只读参考数据。
    std::shared_ptr<opencorr::Image2D> prev;
    std::unique_ptr<opencorr::HybridDic2DStripParallel> rescue_dic;
    std::unique_ptr<RescueReferenceContext> rescue_context;
    std::once_flag rescue_context_once;
    std::exception_ptr rescue_context_error;

    // 每个条带只写入互不重叠的 point_index，预分配数组避免并行 push_back 竞争。
    std::vector<HybridFramePointMatch> results(states.size());
    const std::vector<IndexRange> ranges =
        buildIndexRanges(states.size(), opencorr::internal::algorithmPartitionCount());
    std::atomic_bool canceled{dic::common::isCancellationRequested(cancellation)};

    using ReferenceWorkspace = opencorr::HybridDic2DStripParallel::ReferenceCacheWorkspace;
    const auto matchFromSeed =
        [&](std::size_t pointIndex, cv::Point2d seed, ReferenceWorkspace& workspace) {
            if (dic::common::isCancellationRequested(cancellation)) {
                canceled.store(true, std::memory_order_release);
                return MatchResult::failure(-1.0);
            }
            opencorr::POI2D poi(cached_first_points_[pointIndex].x,
                               cached_first_points_[pointIndex].y);
            seedPoi(poi, config_.subset_radius, seed);
            const bool cacheEnabled = !referenceInverseHessians_.empty();
            const Matrix12f* inverse = cacheEnabled && referenceHessianReady_[pointIndex]
                ? &referenceInverseHessians_[pointIndex] : nullptr;
            if (first_frame_dic_->buildFirstFrameCache(poi, workspace, inverse)) {
                if (cacheEnabled && !inverse) {
                    referenceInverseHessians_[pointIndex] = workspace.icgn_cache.inv_hessian;
                    referenceHessianReady_[pointIndex] = 1;
                }
                first_frame_dic_->computeSingleWithReferenceCaches(
                    &poi, workspace.integer_cache, workspace.icgn_cache);
            } else {
                first_frame_dic_->computeSingleWithoutReferenceCache(&poi);
            }
            return makeAbsoluteResult(poi, config_.zncc_threshold);
        };

#pragma omp parallel for num_threads(threadCount) schedule(dynamic, 1)
    for (int range_i = 0; range_i < static_cast<int>(ranges.size()); ++range_i)
    {
        if (canceled.load(std::memory_order_acquire))
            continue;

        const std::vector<std::size_t> point_indices =
            indicesForRange(ranges[static_cast<std::size_t>(range_i)]);
        // 两套工作区均为线程私有：首帧缓存与前帧子像素缓存绝不能跨线程复用。
        opencorr::HybridDic2DStripParallel::ReferenceCacheWorkspace
            first_workspace;
        first_workspace.reserveForSubset(
            config_.subset_radius, config_.subset_radius);
        opencorr::HybridDic2DStripParallel::ReferenceCacheWorkspace
            rescue_workspace;
        rescue_workspace.reserveForSubset(
            config_.subset_radius, config_.subset_radius);

        HybridPropagationCallbacks callbacks;
        callbacks.point_completed = on_point_completed;
        callbacks.cancellation = cancellation;
        callbacks.match_first =
            [&](std::size_t point_index, const PointState&, cv::Point2d seed_total_displacement) {
                const auto* local = localMatches.empty() ? nullptr : &localMatches[point_index];
                if (local && local->match.success) {
                    if (!local->requiresRefinement)
                        return local->match;
                    seed_total_displacement = local->match.displacement;
                }
                const auto initial = matchFromSeed(point_index, seed_total_displacement, first_workspace);
                if (!config_.reacquire_lost_points || dic::common::isCancellationRequested(cancellation))
                    return initial;

                // 先从首帧重定位，成功时省去前帧全图梯度计算，且不累积增量漂移。
                const auto seed = findRecoverySeed(recoveryReference, recoveryTarget, recoveryFrame,
                    states[point_index], initial, config_.subset_radius, config_.zncc_threshold,
                    repeatedTextures_[point_index] != 0);
                if (!seed || (initial.success && cv::norm(*seed - initial.displacement) <= 2.0))
                    return initial;
                const auto refined = matchFromSeed(point_index, *seed, first_workspace);
                if (refined.success && cv::norm(refined.displacement - *seed) <= 2.0)
                    return refined;
                return initial;
            };

        // 前帧路径仅在绝对匹配失败时调用，返回的是相邻帧增量而不是总位移。
        callbacks.rescue_previous =
            [&](std::size_t,
                const PointState& state)
        {
            if (dic::common::isCancellationRequested(cancellation)) {
                canceled.store(true, std::memory_order_release);
                return MatchResult::failure(-1.0);
            }

            try
            {
                // 只允许一个线程初始化共享补救上下文；初始化异常缓存下来，所有线程一致失败。
                std::call_once(
                    rescue_context_once,
                    [&]()
                    {
                        try
                        {
                            prev = std::make_shared<opencorr::Image2D>(
                                makeImage2D(previous_frame));
                            rescue_dic = std::make_unique<
                                opencorr::HybridDic2DStripParallel>(
                                    config_.subset_radius,
                                    convergence_criterion_,
                                    static_cast<float>(max_iterations_),
                                    integer_search_stop_zncc_);
                            rescue_dic->setReferenceImage(*prev);
                            rescue_dic->setPreparedTarget(prepared_target);
                            rescue_dic->setSearchRadius(searchRadius);
                            rescue_dic->setCancellationToken(cancellation);
                            RescueReferenceContext prepared =
                                rescue_dic->prepareSubpixelReferenceContext();
                            rescue_context =
                                std::make_unique<RescueReferenceContext>(
                                    std::move(prepared));
                        }
                        catch (...)
                        {
                            rescue_context_error = std::current_exception();
                        }
                    });
                if (rescue_context_error || !rescue_dic || !rescue_context
                    || !rescue_context->ready)
                {
                    return MatchResult::failure(-1.0);
                }

                opencorr::POI2D poi(
                    static_cast<float>(state.current_position.x),
                    static_cast<float>(state.current_position.y));
                seedPoi(poi, config_.subset_radius, {0.0, 0.0});

                // 参考子区无法以双三次支持域采样时，直接标记失败而不执行不可靠的 ICGN。
                if (!rescue_dic->buildSubpixelReferenceCache(
                        poi,
                        *rescue_context,
                        rescue_workspace.integer_cache,
                        rescue_workspace.icgn_cache))
                {
                    return MatchResult::failure(poi.result.zncc);
                }

                seedPoi(poi, config_.subset_radius, {0.0, 0.0});
                rescue_dic->computeSingleWithReferenceCaches(
                    &poi,
                    rescue_workspace.integer_cache,
                    rescue_workspace.icgn_cache);
                return makeIncrementalResult(poi, config_.zncc_threshold);
            }
            catch (...)
            {
                return MatchResult::failure(-1.0);
            }
        };

        // 条带内部先完成可靠种子传播，再将每个结果写回其全局槽位。
        auto stripResults = runHybridPropagationStrip(config_, states, point_indices, callbacks);
        // 完成首帧验证后才进入传播，各条带仅写自己的测点。
        for (const auto& result : stripResults)
            results[result.point_index] = result;

        if (dic::common::isCancellationRequested(cancellation))
            canceled.store(true, std::memory_order_release);
    }

    // 任一条带观察到取消都使整个帧失败，禁止返回只处理了一部分点的正常结果。
    if (canceled.load(std::memory_order_acquire)
        || dic::common::isCancellationRequested(cancellation))
    {
        throw dic::common::DicCanceledException();
    }

    if (config_.use_local_displacement_tracking) {
        // Use only the original high-confidence matches as neighbors. Recovered
        // matches must not propagate into the same frame's verification pass.
        const double anchorCorrelation = std::max(0.98, config_.zncc_threshold);
        const auto trusted = [anchorCorrelation](const HybridFramePointMatch& result) {
            return result.success && result.match.zncc >= anchorCorrelation;
        };
        const int radius = std::clamp(config_.subset_radius, 8, 32);
        const int columns = (first_frame.cols + radius - 1) / radius;
        const int rows = (first_frame.rows + radius - 1) / radius;
        const auto cellFor = [&](const cv::Point2d& position) {
            return cv::Point(
                std::clamp(static_cast<int>(position.x) / radius, 0, columns - 1),
                std::clamp(static_cast<int>(position.y) / radius, 0, rows - 1));
        };
        std::vector<std::vector<std::size_t>> bins(static_cast<std::size_t>(columns) * rows);
        std::vector<cv::Point2d> initialDisplacements(results.size());
        std::vector<std::size_t> suspect;
        for (std::size_t i = 0; i < results.size(); ++i) {
            initialDisplacements[i] = results[i].total_displacement;
            if (trusted(results[i])) {
                const auto cell = cellFor(states[i].initial_position);
                bins[cell.y * columns + cell.x].push_back(i);
            }
            if (!trusted(results[i]) || config_.refine_local_displacement_tracking)
                suspect.push_back(i);
        }
        const double cutoff = std::max(0.90, config_.zncc_threshold);
#pragma omp parallel num_threads(threadCount)
        {
            ReferenceWorkspace workspace;
            workspace.reserveForSubset(config_.subset_radius, config_.subset_radius);
            std::vector<cv::Point2d> neighbors;
#pragma omp for schedule(dynamic, 32)
            for (std::int64_t j = 0; j < static_cast<std::int64_t>(suspect.size()); ++j) {
                if (dic::common::isCancellationRequested(cancellation))
                    continue;
                const auto i = suspect[j];
                auto& result = results[i];
                const auto& state = states[i];
                const auto cell = cellFor(state.initial_position);
                neighbors.clear();
                int agreeing = 0;
                const bool checkStrong = trusted(result);
                constexpr int enoughNearby = 6;
                for (int y = std::max(0, cell.y - 1); y <= std::min(rows - 1, cell.y + 1); ++y) {
                    for (int x = std::max(0, cell.x - 1); x <= std::min(columns - 1, cell.x + 1); ++x) {
                        for (const auto neighbor : bins[y * columns + x]) {
                            if (neighbor == i)
                                continue;
                            const auto offset = states[neighbor].initial_position - state.initial_position;
                            if (offset.dot(offset) > radius * radius)
                                continue;
                            const auto displacement = initialDisplacements[neighbor];
                            neighbors.push_back(displacement);
                            const auto difference = displacement - initialDisplacements[i];
                            if (checkStrong && difference.dot(difference) <= 1.0 && ++agreeing == enoughNearby)
                                break;
                        }
                        if (agreeing == enoughNearby)
                            break;
                    }
                    if (agreeing == enoughNearby)
                        break;
                }
                if (agreeing == enoughNearby)
                    continue;
                const auto seed = agreedLocalTranslation(neighbors);
                if (!seed)
                    continue;
                const auto oldResidual = result.total_displacement - *seed;
                if (result.success && oldResidual.dot(oldResidual) <= 4.0)
                    continue;
                const auto refined = matchFromSeed(i, *seed, workspace);
                const auto newResidual = refined.displacement - *seed;
                if (refined.success && refined.zncc >= cutoff
                    && (!result.success || refined.zncc > result.match.zncc + 0.005)
                    && newResidual.dot(newResidual) <= 4.0) {
                    useFirstFrameMatch(result, state, refined);
                }
            }
        }
        if (dic::common::isCancellationRequested(cancellation))
            throw dic::common::DicCanceledException();
    }

    return results;
}

MatchResult OpenCorrFrameMatcher::rescueWithPreviousFrame(
    const cv::Mat& previous_frame,
    const cv::Mat& current_frame,
    const PointState& state)
{
    // 单点接口复用批量实现，确保参考预处理、异常处理和阈值判断只有一份逻辑。
    const std::vector<MatchResult> results =
        rescueWithPreviousFrameBatch(previous_frame, current_frame, {state});
    if (results.empty())
    {
        return MatchResult::failure(-1.0);
    }
    return results.front();
}

std::vector<MatchResult> OpenCorrFrameMatcher::rescueWithPreviousFrameBatch(
    const cv::Mat& previous_frame,
    const cv::Mat& current_frame,
    const std::vector<PointState>& states)
{
    // 兼容旧的批量补救接口；此路径独立构建前帧参考，不共享 matchFrameHybrid 的惰性上下文。
    std::vector<MatchResult> results;
    results.reserve(states.size());
    if (states.empty())
    {
        return results;
    }

    try
    {
        // 前一帧是增量匹配的参考，当前帧只保存 OpenCV 图像以避免无用 Eigen 副本。
        opencorr::Image2D ref = makeImage2D(previous_frame);
        opencorr::Image2D tar = makeImage2D(current_frame, false);

        std::vector<opencorr::POI2D> poi_queue;
        poi_queue.reserve(states.size());
        for (const PointState& state : states)
        {
            opencorr::POI2D poi(
                static_cast<float>(state.current_position.x),
                static_cast<float>(state.current_position.y));
            seedPoi(poi, config_.subset_radius, {0.0, 0.0});
            poi_queue.push_back(poi);
        }

        opencorr::HybridDic2DStripParallel dic(
            config_.subset_radius,
            convergence_criterion_,
            static_cast<float>(max_iterations_),
            integer_search_stop_zncc_);
        dic.setImages(ref, tar);
        dic.computeBatchWithSubpixelReference(poi_queue);

        for (const opencorr::POI2D& poi : poi_queue)
        {
            MatchResult result =
                makeIncrementalResult(poi, config_.zncc_threshold);
            if (result.success || std::isfinite(result.zncc))
            {
                results.push_back(result);
            }
            else
            {
                results.push_back(MatchResult::failure(-1.0));
            }
        }
    }
    catch (const std::exception&)
    {
        // 批量接口以逐点失败结果表达底层 OpenCV/OpenCorr 异常，保持输出长度与输入一致。
        results.assign(states.size(), MatchResult::failure(-1.0));
    }

    return results;
}

} // namespace seqdic
