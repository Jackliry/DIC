#pragma once

#include "integer_search_2d_propagate.h"
#include "algorithm_parallelism.h"
#include "prepared_target_2d.h"
#include "solver2d_icgn2.h"
#include "algorithm/common/dic_cancellation.h"
#include "algorithm/common/dic_progress.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace opencorr {

// 将整数搜索、ICGN 精化和可靠邻点传播组合为可按空间条带并行执行的二维 DIC 求解器。
// 条带内部严格按 POI 队列顺序传播，条带之间不共享可靠点列表；因此 OpenMP
// 只需要保证不同条带写入不同的 POI 元素。目标侧 PreparedTarget2D 在
// ensureIntegerImages() 发布之后只读共享，发布发生在第一次整数搜索；
// 参考缓存则保存在各条带的线程私有工作区中。
class HybridDic2DStripParallel : public DIC
{
public:
    HybridDic2DStripParallel(int subset_radius,
                             float conv_criterion,
                             float stop_condition,
                             float integer_search_stop_zncc = 0.8f);
    ~HybridDic2DStripParallel() override = default;

    // 单线程私有的首帧参考缓存，避免每个 POI 重复采样参考图和重建 ICGN 统计量。
    struct ReferenceCacheWorkspace
    {
        std::vector<float> samples; // 子像素参考图采样值，供整数和 ICGN 缓存共同使用。
        IntegerSearch2DPropagate::ReferenceSubset integer_cache; // 零均值强度与范数等整数搜索数据。
        ICGN2D2ReferenceCache icgn_cache; // ICGN 的反海森矩阵、最速下降图像和参考统计量。

        void reserveForSubset(int radius_x, int radius_y);
    };

    // 前帧补救路径共享的子像素参考上下文，包含图像梯度及对应插值器。
    struct SubpixelReferenceContext
    {
        std::unique_ptr<CatmullRomBicubic> ref_interp; // 参考图强度的 Catmull-Rom 双三次插值器。
        std::unique_ptr<Image2D> gradient_x_image; // 参考图 x 方向梯度图。
        std::unique_ptr<Image2D> gradient_y_image; // 参考图 y 方向梯度图。
        std::unique_ptr<CatmullRomBicubic> gradient_x_interp; // x 梯度的子像素插值器。
        std::unique_ptr<CatmullRomBicubic> gradient_y_interp; // y 梯度的子像素插值器。
        bool ready = false; // 所有图像和插值器已构建并可安全生成子区缓存时为真。
    };

    // 绑定参考图和目标图；对象仅保存非拥有指针，调用方须保证图像生命周期。
    void setImages(Image2D& ref_img, Image2D& tar_img);
    // 仅替换参考图并使参考梯度等派生数据在下一次 prepare 时重建。
    void setReferenceImage(Image2D& ref_img);
    // 仅替换目标图并丢弃旧积分图、浮点副本和插值器缓存。
    void setTargetImage(Image2D& tar_img);
    // 依次准备参考梯度与目标侧共享缓存；调用 compute 前必须完成准备。
    void prepare() override;
    void prepareReference(); // 计算参考侧梯度和可复用模板数据。
    void prepareTarget(); // 构建目标插值器；积分图在首次整数搜索时由 ensureIntegerImages() 发布，此后只读。
    // 注入已构建的目标缓存；调用方须保证其中图像与当前 tar_img 对应。
    void setPreparedTarget(std::shared_ptr<PreparedTarget2D> prepared);
    // 返回当前目标缓存的共享引用；缓存为空表示尚未准备或目标图无效。
    const std::shared_ptr<PreparedTarget2D>& preparedTarget() const;
    // 为一个首帧 POI 构建整数搜索和 ICGN 均可复用的参考缓存。
    bool buildFirstFrameCache(
        const POI2D& poi,
        ReferenceCacheWorkspace& workspace,
        const Matrix12f* inverseHessian = nullptr);
    // 单点入口执行完整整数搜索 + ICGN，并更新进度状态；空指针直接忽略。
    void compute(POI2D* poi) override;
    void setSearchRadius(int pixels) { integer_search_->setSearchRadius(pixels); }
    void computeSingleWithoutReferenceCache(POI2D* poi); // 参考缓存不可用时的完整单点回退路径。
    void computeSingleWithReferenceCaches(
        POI2D* poi,
        const IntegerSearch2DPropagate::ReferenceSubset& integer_cache,
        const ICGN2D2ReferenceCache& icgn_cache);
    // 为以前帧为参考的增量匹配准备共享子像素采样上下文。
    SubpixelReferenceContext prepareSubpixelReferenceContext();
    bool buildSubpixelReferenceCache(
        POI2D& poi,
        SubpixelReferenceContext& context,
        IntegerSearch2DPropagate::ReferenceSubset& integer_cache,
        ICGN2D2ReferenceCache& icgn_cache);
    void computeBatchWithSubpixelReference(std::vector<POI2D>& poi_queue); // 批量前帧补救入口。
    // 批量入口按条带并行处理，条带内按队列顺序传播可靠邻点。
    void compute(std::vector<POI2D>& poi_queue) override;
    // 首帧重复匹配入口，按条带复用每个线程的参考缓存工作区。
    void computeWithRecycledFirstFrameReferences(std::vector<POI2D>& poi_queue);

    void setProgressCounter(dic::common::DicProgress* progress); // 切换外部进度对象，空值时恢复自有对象。
    void setCancellationToken(dic::common::DicCancellationToken* cancellation); // 注入可选协作式取消令牌。
    // 读取进度对象中的原子计数；可在计算线程外轮询。
    std::uint64_t completedCount() const;
    std::uint64_t totalCount() const;
    double progressRatio() const;

private:
    // 来自可靠邻点的整数搜索初始位移预测。
    struct Prediction
    {
        float u = 0.f;
        float v = 0.f;
    };

    // 可用于传播的高质量 POI，保存参考位置、累计位移和 ZNCC。
    struct ReliablePoint
    {
        float x = 0.f;
        float y = 0.f;
        float u = 0.f;
        float v = 0.f;
        float zncc = 0.f;
    };

    // 点队列中一个条带的半开区间 [begin, end)。
    struct Range
    {
        int begin = 0;
        int end = 0;
    };

    bool runFullSearch(POI2D& poi); // 无可靠预测时从全局窗口建立初始位移。
    // 直接用预测平移执行 ICGN，不重新扫描整数候选。
    bool runPropagatedSearch(POI2D& poi, const Prediction& prediction);
    bool runPropagatedSearchWithReferenceCache(
        POI2D& poi,
        const Prediction& prediction,
        const ICGN2D2ReferenceCache& icgn_cache);
    void ensureIntegerSearchImages(); // 第一次整数搜索时发布积分图并绑定到整数搜索器。
    bool runDynamicSearch(POI2D& poi, const Prediction& prediction); // 以预测位移为中心的全域螺旋搜索回退。
    bool runDynamicSearchWithReferenceCache(
        POI2D& poi,
        const Prediction& prediction,
        const IntegerSearch2DPropagate::ReferenceSubset& integer_cache,
        const ICGN2D2ReferenceCache& icgn_cache);

    // 在局部可靠点集合中估计当前 POI 的连续位移初值。
    bool predictFromReliableNeighbors(const POI2D& poi,
                                      const std::vector<ReliablePoint>& reliable_points,
                                      Prediction& prediction) const;
    void addReliablePoint(std::vector<ReliablePoint>& reliable_points, const POI2D& poi) const;
    // 将完整 POI 队列均分为互不重叠的条带，保证每条带拥有独立传播状态。
    std::vector<Range> buildStripRanges(int total_points) const;
    void computeStrip(std::vector<POI2D>& poi_queue, const Range& strip);
    void computeStripWithRecycledFirstFrameReferences(
        std::vector<POI2D>& poi_queue,
        const Range& strip);
    void computeStripWithSubpixelReference(
        std::vector<POI2D>& poi_queue,
        const Range& strip,
        SubpixelReferenceContext& context);
    void resetProgress(std::uint64_t total_points);
    void finishProgress();
    void failProgress();
    void incrementProgress();
    bool isCancellationRequested() const;

    dic::common::DicProgress owned_progress_; // 未注入外部进度对象时使用的内部计数器。
    dic::common::DicProgress* progress_ = &owned_progress_; // 当前活跃进度发布目标。
    dic::common::DicCancellationToken* cancellation_ = nullptr; // 可选取消令牌，所有条带在循环边界检查。
    std::unique_ptr<IntegerSearch2DPropagate> integer_search_; // 整像素候选搜索器。
    std::unique_ptr<ICGN2D2> icgn_; // 子像素 ICGN 精化器及其线程实例池。
    std::shared_ptr<PreparedTarget2D> prepared_target_; // 当前帧所有条带只读共享的目标侧预处理缓存。
    std::unique_ptr<std::once_flag> integer_images_bound_; // 当前目标的整数图像只绑定一次；换目标时更换。
    const int worker_count_ = internal::algorithmWorkerCount(); // 条带数量和 OpenMP 并行度上限。
};

} // namespace opencorr
