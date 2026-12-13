#include "hybrid_dic_2d_strip_parallel.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>

#include <omp.h>

namespace opencorr {

namespace {

// 将有限且小于 1 的 ZNCC 作为后续传播可依赖的成功结果；1 通常保留给
// 算法中的特殊状态或裁剪值，不能据此建立邻域预测。
bool isReliable(float zncc)
{
    return std::isfinite(zncc) && zncc >= 0.8f && zncc < 1.0f;
}

// 复用源图像的 OpenCV 元数据，只以给定的单精度矩阵替换 Eigen 像素视图。
// 该适配器用于把梯度场交给仅接受 Image2D 的插值器。
Image2D makeFloatImageLike(const Image2D& source, const Eigen::MatrixXf& values)
{
    Image2D image(source.width, source.height);
    image.cv_mat = source.cv_mat;
    image.eg_mat = values;
    image.width = source.width;
    image.height = source.height;
    image.size = source.size;
    return image;
}

} // namespace

HybridDic2DStripParallel::HybridDic2DStripParallel(int subset_radius,
                                                   float conv_criterion,
                                                   float stop_condition,
                                                   float integer_search_stop_zncc)
{
    // 粗整数搜索与亚像素 ICGN 使用同一子区几何；前者提供初值，后者负责收敛。
    setSubset(subset_radius, subset_radius);

    integer_search_ = std::make_unique<IntegerSearch2DPropagate>(
        subset_radius, subset_radius, integer_search_stop_zncc);
    icgn_ = std::make_unique<ICGN2D2>(
        subset_radius, subset_radius, conv_criterion, stop_condition);
    integer_images_bound_ = std::make_unique<std::once_flag>();
}

void HybridDic2DStripParallel::setImages(Image2D& ref_img, Image2D& tar_img)
{
    setReferenceImage(ref_img);
    setTargetImage(tar_img);
}

void HybridDic2DStripParallel::setReferenceImage(Image2D& ref_img)
{
    // 两个阶段共享引用图像，但各自维护不同的参考侧预计算数据。
    this->ref_img = &ref_img;
    integer_search_->ref_img = &ref_img;
    icgn_->ref_img = &ref_img;
}

void HybridDic2DStripParallel::setTargetImage(Image2D& tar_img)
{
    // 目标图像变更会使积分图和插值器同时失效，因此丢弃共享的准备结果。
    prepared_target_.reset();
    integer_images_bound_ = std::make_unique<std::once_flag>();
    this->tar_img = &tar_img;
    integer_search_->tar_img = &tar_img;
    icgn_->tar_img = &tar_img;
    const cv::Mat empty;
    integer_search_->setPreparedTarget(tar_img, empty, empty, empty);
}

void HybridDic2DStripParallel::prepare()
{
    // 参考侧准备梯度；目标侧只准备插值器。积分图在首次整数搜索时发布。
    prepareReference();
    prepareTarget();
}

void HybridDic2DStripParallel::prepareReference()
{
    icgn_->prepareRef();
}

void HybridDic2DStripParallel::prepareTarget()
{
    // 以不接管所有权的 shared_ptr 包装调用方图像。插值器在此构建；
    // 积分图保持空，直到第一次整数搜索调用 ensureIntegerImages() 发布后只读共享。
    if (tar_img == nullptr || !tar_img->cv_mat.data)
        return;
    auto target = std::shared_ptr<Image2D>(tar_img, [](Image2D*) {});
    setPreparedTarget(PreparedTarget2D::create(std::move(target)));
}

void HybridDic2DStripParallel::ensureIntegerSearchImages()
{
    if (!prepared_target_ || !integer_images_bound_)
        return;
    std::call_once(*integer_images_bound_, [this]() {
        prepared_target_->ensureIntegerImages();
        integer_search_->setPreparedTarget(
            *prepared_target_->image,
            prepared_target_->integral,
            prepared_target_->squared_integral,
            prepared_target_->float_image);
    });
}

void HybridDic2DStripParallel::setPreparedTarget(
    std::shared_ptr<PreparedTarget2D> prepared)
{
    // 只把插值器交给 ICGN。积分图留到第一次整数搜索再发布并绑定。
    prepared_target_ = std::move(prepared);
    integer_images_bound_ = std::make_unique<std::once_flag>();
    if (!prepared_target_)
        return;
    tar_img = prepared_target_->image.get();
    icgn_->setPreparedTarget(*tar_img, prepared_target_->interpolator);
}

const std::shared_ptr<PreparedTarget2D>&
HybridDic2DStripParallel::preparedTarget() const
{
    return prepared_target_;
}

void HybridDic2DStripParallel::ReferenceCacheWorkspace::reserveForSubset(
    int radius_x, int radius_y)
{
    // 一个条带工作线程重复使用该工作区，避免每个 POI 重分配样本、ZNCC 和 ICGN 缓存。
    const int width = radius_x * 2 + 1;
    const int height = radius_y * 2 + 1;
    const std::size_t pixel_count = static_cast<std::size_t>(width * height);
    samples.resize(pixel_count);
    integer_cache.zero_mean_pixels.resize(pixel_count);
    if (icgn_cache.ref_zero_mean.rows() != height
        || icgn_cache.ref_zero_mean.cols() != width) {
        icgn_cache.ref_zero_mean.resize(height, width);
    }
    icgn_cache.sd_img.resize(pixel_count * 12u);
}

bool HybridDic2DStripParallel::buildFirstFrameCache(
    const POI2D& poi,
    ReferenceCacheWorkspace& workspace,
    const Matrix12f* inverseHessian)
{
    // 首帧参考缓存仅取整像素样本；子区越界、取消或空图像均不能生成可复用数据。
    if (isCancellationRequested() || ref_img == nullptr || !ref_img->cv_mat.data)
        return false;

    const int center_x = static_cast<int>(poi.x);
    const int center_y = static_cast<int>(poi.y);
    if (center_x - subset_radius_x < 0 || center_y - subset_radius_y < 0
        || center_x + subset_radius_x >= ref_img->width
        || center_y + subset_radius_y >= ref_img->height) {
        return false;
    }

    workspace.reserveForSubset(subset_radius_x, subset_radius_y);
    const int subset_width = subset_radius_x * 2 + 1;
    for (int y = -subset_radius_y; y <= subset_radius_y; ++y) {
        const uchar* row = ref_img->cv_mat.ptr<uchar>(center_y + y);
        const std::size_t offset = static_cast<std::size_t>(
            (y + subset_radius_y) * subset_width);
        for (int x = -subset_radius_x; x <= subset_radius_x; ++x) {
            workspace.samples[offset + static_cast<std::size_t>(x + subset_radius_x)] =
                static_cast<float>(row[center_x + x]);
        }
    }

    POI2D cache_poi = poi;
    // 两种缓存必须基于同一参考子区：ZNCC 缓存零均值强度，ICGN 缓存雅可比和逆海森矩阵。
    const bool integer_ok = integer_search_->buildReferenceCacheFromSamples(
        &cache_poi, workspace.samples, workspace.integer_cache);
    const bool icgn_ok = integer_ok
        && icgn_->buildReferenceCacheFromSamples(
            &cache_poi, workspace.samples, workspace.icgn_cache, inverseHessian);
    return integer_ok && icgn_ok;
}

void HybridDic2DStripParallel::setProgressCounter(dic::common::DicProgress* progress)
{
    // 空指针恢复为内部计数器，外部进度对象不参与所有权管理。
    progress_ = progress == nullptr ? &owned_progress_ : progress;
}

void HybridDic2DStripParallel::setCancellationToken(
    dic::common::DicCancellationToken* cancellation)
{
    // 将同一取消令牌下传到两个长耗时阶段，使条带循环和内部搜索均可尽快退出。
    cancellation_ = cancellation;
    if (integer_search_)
        integer_search_->setCancellationToken(cancellation_);
    if (icgn_)
        icgn_->setCancellationToken(cancellation_);
}

std::uint64_t HybridDic2DStripParallel::completedCount() const
{
    return progress_->completed.load();
}

std::uint64_t HybridDic2DStripParallel::totalCount() const
{
    return progress_->total.load();
}

double HybridDic2DStripParallel::progressRatio() const
{
    const std::uint64_t total = totalCount();
    if (total == 0)
        return 0.0;
    return static_cast<double>(completedCount()) / static_cast<double>(total);
}

void HybridDic2DStripParallel::compute(std::vector<POI2D>& poi_queue)
{
    // 每个条带内部按队列顺序传播，条带之间独立，可由 OpenMP 动态调度并行执行。
    resetProgress(poi_queue.size());
    if (poi_queue.empty()) {
        finishProgress();
        return;
    }
    if (isCancellationRequested()) {
        progress_->state.store(dic::common::DicProgress::Canceled);
        throw dic::common::DicCanceledException();
    }

    // 条带数不超过工作线程数；动态调度平衡不同 POI 的相关和迭代工作量。
    const std::vector<Range> strips = buildStripRanges(static_cast<int>(poi_queue.size()));
    const int strip_count = static_cast<int>(strips.size());

    try {
#pragma omp parallel for schedule(dynamic) num_threads(worker_count_)
        for (int strip_index = 0; strip_index < strip_count; ++strip_index) {
            computeStrip(poi_queue, strips[strip_index]);
        }
        // 并行区结束后统一检查取消状态，避免在线程内跨 OpenMP 边界抛出异常。
        if (isCancellationRequested())
            throw dic::common::DicCanceledException();
        finishProgress();
    } catch (const dic::common::DicCanceledException&) {
        progress_->state.store(dic::common::DicProgress::Canceled);
        throw;
    } catch (...) {
        failProgress();
        throw;
    }
}

void HybridDic2DStripParallel::computeWithRecycledFirstFrameReferences(
    std::vector<POI2D>& poi_queue)
{
    // 首帧重复计算时为每个 POI 建立参考缓存，以减少整数搜索和 ICGN 的重复参考侧工作。
    resetProgress(poi_queue.size());
    if (poi_queue.empty()) {
        finishProgress();
        return;
    }
    if (isCancellationRequested()) {
        progress_->state.store(dic::common::DicProgress::Canceled);
        throw dic::common::DicCanceledException();
    }

    const std::vector<Range> strips = buildStripRanges(static_cast<int>(poi_queue.size()));
    const int strip_count = static_cast<int>(strips.size());
    try {
#pragma omp parallel for schedule(dynamic) num_threads(worker_count_)
        for (int strip_index = 0; strip_index < strip_count; ++strip_index)
            computeStripWithRecycledFirstFrameReferences(
                poi_queue, strips[strip_index]);
        if (isCancellationRequested())
            throw dic::common::DicCanceledException();
        finishProgress();
    } catch (const dic::common::DicCanceledException&) {
        progress_->state.store(dic::common::DicProgress::Canceled);
        throw;
    } catch (...) {
        failProgress();
        throw;
    }
}

bool HybridDic2DStripParallel::runFullSearch(POI2D& poi)
{
    ensureIntegerSearchImages();
    // 无传播初值时先做整数搜索，再以其结果启动 ICGN 亚像素迭代。
    if (isCancellationRequested())
        return false;
    integer_search_->compute(&poi);
    if (isCancellationRequested())
        return false;
    icgn_->compute(&poi);
    return isReliable(poi.result.zncc);
}

bool HybridDic2DStripParallel::runPropagatedSearch(POI2D& poi, const Prediction& prediction)
{
    // 邻点预测直接作为 ICGN 初始平移；失败后由调用方回退到扩张整数窗口。
    if (isCancellationRequested())
        return false;
    poi.clear();
    poi.subset_radius.x = static_cast<float>(subset_radius_x);
    poi.subset_radius.y = static_cast<float>(subset_radius_y);
    poi.deformation.u = prediction.u;
    poi.deformation.v = prediction.v;

    icgn_->compute(&poi);
    return isReliable(poi.result.zncc);
}

bool HybridDic2DStripParallel::runPropagatedSearchWithReferenceCache(
    POI2D& poi,
    const Prediction& prediction,
    const ICGN2D2ReferenceCache& icgn_cache)
{
    // 与普通传播路径等价，但复用已构建的参考零均值、敏感度图和逆海森矩阵。
    if (isCancellationRequested())
        return false;
    poi.clear();
    poi.subset_radius.x = static_cast<float>(subset_radius_x);
    poi.subset_radius.y = static_cast<float>(subset_radius_y);
    poi.deformation.u = prediction.u;
    poi.deformation.v = prediction.v;

    icgn_->computeWithReferenceCache(&poi, icgn_cache);
    return isReliable(poi.result.zncc);
}

bool HybridDic2DStripParallel::runDynamicSearch(POI2D& poi, const Prediction& prediction)
{
    ensureIntegerSearchImages();
    const int center_u = static_cast<int>(std::lround(prediction.u));
    const int center_v = static_cast<int>(std::lround(prediction.v));

    if (isCancellationRequested())
        return false;
    integer_search_->compute(&poi, center_u, center_v);
    if (isCancellationRequested())
        return false;
    icgn_->compute(&poi);

    return isReliable(poi.result.zncc);
}

bool HybridDic2DStripParallel::runDynamicSearchWithReferenceCache(
    POI2D& poi,
    const Prediction& prediction,
    const IntegerSearch2DPropagate::ReferenceSubset& integer_cache,
    const ICGN2D2ReferenceCache& icgn_cache)
{
    ensureIntegerSearchImages();
    const int center_u = static_cast<int>(std::lround(prediction.u));
    const int center_v = static_cast<int>(std::lround(prediction.v));

    if (isCancellationRequested())
        return false;
    integer_search_->computeWithReferenceSubset(
        &poi, integer_cache, center_u, center_v);
    if (isCancellationRequested())
        return false;
    icgn_->computeWithReferenceCache(&poi, icgn_cache);

    return isReliable(poi.result.zncc);
}

bool HybridDic2DStripParallel::predictFromReliableNeighbors(
    const POI2D& poi,
    const std::vector<ReliablePoint>& reliable_points,
    Prediction& prediction) const
{
    // 只在半径 10 像素内寻找最近的已接受点，避免跨越大间隙传播不相关位移。
    constexpr float kNeighborRadiusSquared = 100.f;
    const ReliablePoint* best = nullptr;
    float best_distance_sq = std::numeric_limits<float>::infinity();

    for (const ReliablePoint& reliable : reliable_points) {
        const float dx = poi.x - reliable.x;
        const float dy = poi.y - reliable.y;
        const float distance_sq = dx * dx + dy * dy;
        if (distance_sq <= kNeighborRadiusSquared && distance_sq < best_distance_sq) {
            best = &reliable;
            best_distance_sq = distance_sq;
        }
    }

    if (best == nullptr)
        return false;

    prediction.u = best->u;
    prediction.v = best->v;
    return true;
}

void HybridDic2DStripParallel::addReliablePoint(
    std::vector<ReliablePoint>& reliable_points, const POI2D& poi) const
{
    // 保存几何位置、平移和质量分数；后续 POI 仅使用该条带内此前的可靠结果。
    reliable_points.push_back(ReliablePoint{
        poi.x,
        poi.y,
        poi.deformation.u,
        poi.deformation.v,
        poi.result.zncc
    });
}

std::vector<HybridDic2DStripParallel::Range>
HybridDic2DStripParallel::buildStripRanges(int total_points) const
{
    // 连续区间按线程数近似均分，前 remainder 个条带各多一个点，端点采用半开区间。
    std::vector<Range> strips;
    if (total_points <= 0)
        return strips;

    const int worker_count = std::min(worker_count_, total_points);
    const int target_per_strip = total_points / worker_count;
    const int remainder = total_points % worker_count;

    int current_start = 0;
    for (int strip_idx = 0; strip_idx < worker_count; ++strip_idx) {
        const int strip_size = target_per_strip + (strip_idx < remainder ? 1 : 0);
        const int current_end = current_start + strip_size;
        strips.push_back(Range{ current_start, current_end });
        current_start = current_end;
    }

    if (!strips.empty())
        strips.back().end = total_points;

    return strips;
}

void HybridDic2DStripParallel::computeStrip(std::vector<POI2D>& poi_queue, const Range& strip)
{
    // 条带私有可靠点列表形成单向传播次序，避免跨线程共享和加锁。
    std::vector<ReliablePoint> reliable_points;
    reliable_points.reserve(static_cast<std::size_t>(strip.end - strip.begin));

    for (int i = strip.begin; i < strip.end; ++i) {
        if (isCancellationRequested())
            break;
        POI2D& poi = poi_queue[static_cast<std::size_t>(i)];
        Prediction prediction;
        bool accepted = false;

        // 优先尝试最近可靠邻点的纯 ICGN 传播；不收敛则围绕该预测执行动态整数搜索。
        if (!reliable_points.empty()
            && predictFromReliableNeighbors(poi, reliable_points, prediction)) {
            accepted = runPropagatedSearch(poi, prediction);
            if (!accepted)
                accepted = runDynamicSearch(poi, prediction);
        } else {
            accepted = runDynamicSearch(poi, Prediction{});
        }

        if (accepted)
            addReliablePoint(reliable_points, poi);

        incrementProgress();
    }
}

void HybridDic2DStripParallel::computeStripWithRecycledFirstFrameReferences(
    std::vector<POI2D>& poi_queue,
    const Range& strip)
{
    // 工作区与可靠点列表均为条带局部对象，可安全地在动态调度的 OpenMP 线程中复用。
    std::vector<ReliablePoint> reliable_points;
    reliable_points.reserve(static_cast<std::size_t>(strip.end - strip.begin));
    ReferenceCacheWorkspace workspace;
    workspace.reserveForSubset(subset_radius_x, subset_radius_y);

    for (int i = strip.begin; i < strip.end; ++i) {
        if (isCancellationRequested())
            break;
        const std::size_t index = static_cast<std::size_t>(i);
        POI2D& poi = poi_queue[index];
        Prediction prediction;
        bool accepted = false;
        // 缓存构建失败时降级为普通路径，不能因参考缓存缺失跳过该 POI 的相关计算。
        const bool has_cache = buildFirstFrameCache(poi, workspace);

        if (has_cache && !reliable_points.empty()
            && predictFromReliableNeighbors(poi, reliable_points, prediction)) {
            accepted = runPropagatedSearchWithReferenceCache(
                poi,
                prediction,
                workspace.icgn_cache);
            if (!accepted) {
                accepted = runDynamicSearchWithReferenceCache(
                    poi,
                    prediction,
                    workspace.integer_cache,
                    workspace.icgn_cache);
            }
        } else if (has_cache) {
            accepted = runDynamicSearchWithReferenceCache(
                poi,
                Prediction{poi.deformation.u, poi.deformation.v},
                workspace.integer_cache,
                workspace.icgn_cache);
        } else if (!reliable_points.empty()
            && predictFromReliableNeighbors(poi, reliable_points, prediction)) {
            accepted = runPropagatedSearch(poi, prediction);
            if (!accepted)
                accepted = runDynamicSearch(poi, prediction);
        } else {
            accepted = runDynamicSearch(
                poi,
                Prediction{poi.deformation.u, poi.deformation.v});
        }

        if (accepted)
            addReliablePoint(reliable_points, poi);

        incrementProgress();
    }
}

void HybridDic2DStripParallel::compute(POI2D* poi)
{
    // 单点入口仍维护完整进度状态，并把取消与其他异常分别标记为 Canceled 和 Failed。
    if (poi == nullptr)
        return;
    resetProgress(1);
    try {
        if (isCancellationRequested())
            throw dic::common::DicCanceledException();
        runFullSearch(*poi);
        incrementProgress();
        if (isCancellationRequested())
            throw dic::common::DicCanceledException();
        finishProgress();
    } catch (const dic::common::DicCanceledException&) {
        progress_->state.store(dic::common::DicProgress::Canceled);
        throw;
    } catch (...) {
        failProgress();
        throw;
    }
}

void HybridDic2DStripParallel::computeSingleWithoutReferenceCache(POI2D* poi)
{
    if (poi == nullptr || isCancellationRequested())
        return;
    runFullSearch(*poi);
}

void HybridDic2DStripParallel::computeSingleWithReferenceCaches(
    POI2D* poi,
    const IntegerSearch2DPropagate::ReferenceSubset& integer_cache,
    const ICGN2D2ReferenceCache& icgn_cache)
{
    // 单点复用路径先以 POI 自带初值做 ICGN；若未接受再进入使用整数缓存的扩张搜索。
    if (poi == nullptr)
        return;
    if (isCancellationRequested())
        return;

    poi->subset_radius.x = static_cast<float>(subset_radius_x);
    poi->subset_radius.y = static_cast<float>(subset_radius_y);
    const Prediction prediction{poi->deformation.u, poi->deformation.v};
    if (runPropagatedSearchWithReferenceCache(*poi, prediction, icgn_cache))
        return;

    if (isCancellationRequested())
        return;
    runDynamicSearchWithReferenceCache(
        *poi,
        prediction,
        integer_cache,
        icgn_cache);
}

HybridDic2DStripParallel::SubpixelReferenceContext
HybridDic2DStripParallel::prepareSubpixelReferenceContext()
{
    // 子像素参考侧使用 Catmull-Rom 双三次插值，并为两个四点差分梯度场分别建立插值器。
    SubpixelReferenceContext context;
    if (ref_img == nullptr || tar_img == nullptr)
        return context;

    context.ref_interp = std::make_unique<CatmullRomBicubic>(*ref_img);
    context.ref_interp->prepare();

    Gradient2D4 ref_gradient(*ref_img);
    ref_gradient.getGradientX();
    ref_gradient.getGradientY();

    context.gradient_x_image = std::make_unique<Image2D>(
        makeFloatImageLike(*ref_img, ref_gradient.gradient_x));
    context.gradient_y_image = std::make_unique<Image2D>(
        makeFloatImageLike(*ref_img, ref_gradient.gradient_y));
    context.gradient_x_interp =
        std::make_unique<CatmullRomBicubic>(*context.gradient_x_image);
    context.gradient_y_interp =
        std::make_unique<CatmullRomBicubic>(*context.gradient_y_image);
    context.gradient_x_interp->prepare();
    context.gradient_y_interp->prepare();

    // 目标侧仍由共享 PreparedTarget2D 提供积分图和 ICGN 目标插值器。
    if (!prepared_target_)
        prepareTarget();
    if (!prepared_target_)
        return context;
    context.ready = true;
    return context;
}

bool HybridDic2DStripParallel::buildSubpixelReferenceCache(
    POI2D& poi,
    SubpixelReferenceContext& context,
    IntegerSearch2DPropagate::ReferenceSubset& integer_cache,
    ICGN2D2ReferenceCache& icgn_cache)
{
    // 该路径允许非整数 POI；插值器要求距图像边缘至少一个像素的支持域。
    poi.subset_radius.x = static_cast<float>(subset_radius_x);
    poi.subset_radius.y = static_cast<float>(subset_radius_y);

    if (!context.ready
        || !context.ref_interp
        || !context.gradient_x_interp
        || !context.gradient_y_interp)
    {
        poi.result.zncc = -1.f;
        return false;
    }

    // 参考强度缓存与梯度缓存都成功后才能进入复用求解；任一失败统一写入无效质量值。
    const bool integer_ok =
        integer_search_->buildReferenceCacheWithInterpolation(
            &poi,
            *context.ref_interp,
            integer_cache);
    const bool icgn_ok =
        icgn_->buildReferenceCacheWithInterpolation(
            &poi,
            *context.ref_interp,
            *context.gradient_x_interp,
            *context.gradient_y_interp,
            icgn_cache);

    if (!integer_ok || !icgn_ok) {
        poi.result.zncc = -1.f;
        return false;
    }
    return true;
}

void HybridDic2DStripParallel::computeBatchWithSubpixelReference(
    std::vector<POI2D>& poi_queue)
{
    // 批量子像素参考模式先一次性构建共享插值上下文，再按条带并行处理 POI。
    if (poi_queue.empty())
        return;

    // 图像或准备上下文缺失时不抛出部分结果，显式将每个 POI 标为无效。
    if (ref_img == nullptr || tar_img == nullptr) {
        for (POI2D& poi : poi_queue)
            poi.result.zncc = -1.f;
        return;
    }

    SubpixelReferenceContext context = prepareSubpixelReferenceContext();
    if (!context.ready) {
        for (POI2D& poi : poi_queue)
            poi.result.zncc = -1.f;
        return;
    }

    resetProgress(poi_queue.size());
    const std::vector<Range> strips = buildStripRanges(
        static_cast<int>(poi_queue.size()));
    try {
#pragma omp parallel for schedule(dynamic) num_threads(worker_count_)
        for (int strip_index = 0; strip_index < static_cast<int>(strips.size()); ++strip_index) {
            computeStripWithSubpixelReference(
                poi_queue, strips[static_cast<std::size_t>(strip_index)], context);
        }
        if (isCancellationRequested())
            throw dic::common::DicCanceledException();
        finishProgress();
    } catch (const dic::common::DicCanceledException&) {
        progress_->state.store(dic::common::DicProgress::Canceled);
        throw;
    } catch (...) {
        failProgress();
        throw;
    }
}

void HybridDic2DStripParallel::computeStripWithSubpixelReference(
    std::vector<POI2D>& poi_queue,
    const Range& strip,
    SubpixelReferenceContext& context)
{
    // 每个 POI 的子像素参考缓存写入条带私有工作区，公共插值器仅做只读查询。
    std::vector<ReliablePoint> reliable_points;
    reliable_points.reserve(static_cast<std::size_t>(strip.end - strip.begin));
    ReferenceCacheWorkspace workspace;
    workspace.reserveForSubset(subset_radius_x, subset_radius_y);

    for (int i = strip.begin; i < strip.end; ++i) {
        if (isCancellationRequested())
            break;

        POI2D& poi = poi_queue[static_cast<std::size_t>(i)];
        // 无法在插值支持域内取得参考子区时，该 POI 失败但不影响同条带后续点。
        if (!buildSubpixelReferenceCache(
                poi, context, workspace.integer_cache, workspace.icgn_cache)) {
            poi.result.zncc = -1.f;
            incrementProgress();
            continue;
        }

        Prediction prediction;
        bool accepted = false;
        if (!reliable_points.empty()
            && predictFromReliableNeighbors(poi, reliable_points, prediction)) {
            accepted = runPropagatedSearchWithReferenceCache(
                poi, prediction, workspace.icgn_cache);
            if (!accepted) {
                accepted = runDynamicSearchWithReferenceCache(
                    poi, prediction, workspace.integer_cache, workspace.icgn_cache);
            }
        } else {
            accepted = runDynamicSearchWithReferenceCache(
                poi,
                Prediction{poi.deformation.u, poi.deformation.v},
                workspace.integer_cache,
                workspace.icgn_cache);
        }

        if (accepted)
            addReliablePoint(reliable_points, poi);
        incrementProgress();
    }
}

void HybridDic2DStripParallel::resetProgress(std::uint64_t total_points)
{
    // 新批次从零开始计数，并在启动搜索前显式发布 Running 状态。
    progress_->total.store(total_points);
    progress_->completed.store(0);
    progress_->state.store(dic::common::DicProgress::Running);
}

void HybridDic2DStripParallel::finishProgress()
{
    progress_->state.store(dic::common::DicProgress::Finished);
}

void HybridDic2DStripParallel::failProgress()
{
    progress_->state.store(dic::common::DicProgress::Failed);
}

void HybridDic2DStripParallel::incrementProgress()
{
    // 多个 OpenMP 工作线程共同递增，因此使用原子 fetch_add。
    progress_->completed.fetch_add(1);
}

bool HybridDic2DStripParallel::isCancellationRequested() const
{
    return dic::common::isCancellationRequested(cancellation_);
}

} // namespace opencorr
