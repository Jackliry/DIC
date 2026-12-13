#pragma once

#include "algorithm/common/dic_cancellation.h"
#include "algorithm/common/dic_progress.h"
#include "solver2d_core.h"

#include <vector>

// =============================================================================
// IntegerSearch2DPropagate：带传播策略的二维整数像素位移搜索。
// =============================================================================
// 该类在参考图与目标图之间执行整数位移匹配，输出供 ICGN 使用的平移初值。
// 相似度采用零均值归一化互相关（ZNCC）；参考子区的均值、范数和零均值像素
// 可以缓存，在扩大目标搜索窗口或处理同一参考帧的多个候选时重复使用。
// 搜索从给定中心开始按步长 2 的螺旋网格访问。中心通常来自可靠邻点的传播预测，
// 但合法位移范围始终由目标图像边界决定。达到停止阈值后立即接受候选，否则返回
// 已访问候选中分数最高且在分数相同时位移模长最小的结果。目标积分图用于 O(1)
// 查询每个候选窗口的和与平方和，逐像素循环只计算相关分子。
// =============================================================================

namespace opencorr
{
    class IntegerSearch2DPropagate : public DIC
    {
    private:
        // 一个整数位移候选及其 ZNCC 分数，仅在搜索函数内部使用。
        struct SearchCandidate
        {
            int u; // 水平方向整数位移（像素）。
            int v; // 垂直方向整数位移（像素）。
            float zncc; // 零均值归一化互相关，通常位于 [-1, 1]。
        };

        // 搜索完成后写入 POI 的结果；-2 表示没有合法候选或候选计算失败。
        struct SearchResult
        {
            int u = 0; // 最优候选的水平整数位移（像素）。
            int v = 0; // 最优候选的垂直整数位移（像素）。
            float zncc = -2.f; // 最优 ZNCC；-2 表示搜索失败/无效。
        };

    public:
        // 参考子区的几何尺寸和零均值像素缓存；构建成功后可跨多个目标候选复用。
        struct ReferenceSubset
        {
            int radius_x = 0; // 水平半径（半宽），单位为像素。
            int radius_y = 0; // 垂直半径（半高），单位为像素。
            int width = 0; // 子区宽度，等于 2 * radius_x + 1。
            int height = 0; // 子区高度，等于 2 * radius_y + 1。
            int size = 0; // 子区像素总数，等于 width * height。
            double mean = 0.0; // 原始参考像素的平均灰度。
            double norm = 0.0; // 零均值像素平方和，即 ZNCC 分母的参考侧范数。
            double inverse_sqrt_norm = 0.0; // 1 / sqrt(norm)，供每个目标候选复用。
            std::vector<float> zero_mean_pixels; // 按行主序保存的（原始灰度 - mean）数组。
        };

    private:
        // 由图像边界推导出的合法位移盒；center 只影响螺旋遍历顺序。
        struct SearchWindow
        {
            int center_u = 0; // 螺旋起点的水平位移，通常来自预测值。
            int center_v = 0; // 螺旋起点的垂直位移，通常来自预测值。
            int min_u = 0; // 合法水平位移下界（左边界）。
            int max_u = 0; // 合法水平位移上界（右边界）。
            int min_v = 0; // 合法垂直位移下界（上边界）。
            int max_v = 0; // 合法垂直位移上界（下边界）。
            bool valid = false; // 四个边界均有序时为真，表示至少存在一个合法候选。
        };

        // 局部传播搜索的配置和目标侧预处理缓存。
        int local_radius_x; // 局部搜索水平半径（兼容旧传播配置）。
        int local_radius_y; // 局部搜索垂直半径（兼容旧传播配置）。
        double norm_epsilon; // 范数极小值阈值，用于避免 ZNCC 除零。
        float fallback_zncc_threshold; // 兼容旧配置保留的回退阈值。
        float integer_search_stop_zncc = 0.8f; // 达到该 ZNCC 后停止螺旋搜索。
        dic::common::DicCancellationToken* cancellation_ = nullptr; // 可选取消令牌。

        cv::Mat tar_integral; // CV_64F 目标积分图，含一行一列的零边界。
        // integral[y][x] 表示左上角到 (y-1, x-1) 的像素和。
        cv::Mat tar_sq_integral; // CV_64F 目标像素平方积分图。
        // squared_integral[y][x] 表示同一区域的像素平方和。
        cv::Mat tar_float; // 目标图像的 CV_32F 缓存，供 ZNCC 点积连续读取。

        // 检查参考子区是否完整落在参考图像内部；POI 坐标按整数截断。
        bool isReferenceSubsetInside(const POI2D* poi,
            int subset_radius_x, int subset_radius_y) const;

        // 检查加上给定位移后的目标子区是否完整落在目标图像内部。
        bool isTargetSubsetInside(const POI2D* poi,
            int subset_radius_x, int subset_radius_y,
            int displacement_u, int displacement_v) const;

        // 返回整数搜索网格步长；当前实现固定为 2 像素。
        int chooseCoarseStep() const;

        // 构建参考子区：提取像素、计算均值和平方范数、就地转换为零均值数组。
        // 对整个矩形子区计算零均值和范数。
        // 灰度几乎恒定的子区会返回 false，避免 ZNCC 分母接近零。
        bool buildReferenceSubset(const POI2D* poi,
            int subset_radius_x, int subset_radius_y,
            ReferenceSubset& subset) const;

        // 计算给定位移下的 ZNCC。目标均值和范数由积分图取得，分子逐像素累加。
        // 返回 -2 表示目标子区越界；其他有限结果位于 [-1, 1]。
        float computeZNCC(const POI2D* poi, const ReferenceSubset& subset,
            int displacement_u, int displacement_v) const;

        // 比较两个候选：先选 ZNCC 较高者，分数相同则选位移平方模长较小者。
        bool isBetterCandidate(const SearchCandidate& left,
            const SearchCandidate& right) const;

        // 从队列中已处理的邻点估计当前 POI 的整数位移初值。
        bool tryPredictFromNeighbors(const std::vector<POI2D>& poi_queue,
            int current_index, int& predicted_u, int& predicted_v) const;

        // 判断局部/传播结果是否需要回退到更大搜索范围。
        bool shouldFallback(const SearchResult& result,
            int predicted_u, int predicted_v) const;

        // 在合法位移盒内执行完整搜索；候选按步长 2 的螺旋顺序访问。
        SearchResult runGlobalSearch(
            POI2D* poi, const ReferenceSubset& reference_subset) const;

        // 根据图像边界构造合法位移盒，中心越界时仍保留该中心作为遍历起点。
        SearchWindow makeSearchWindow(const POI2D* poi,
            int subset_radius_x, int subset_radius_y,
            int center_u, int center_v) const;

        // 在窗口内从中心向外螺旋搜索；达到停止阈值时提前返回。
        SearchResult runWindowSearch(POI2D* poi,
            const ReferenceSubset& reference_subset,
            const SearchWindow& window) const;

        // 在传播预测附近执行局部搜索；当前实现由统一窗口搜索逻辑处理。
        SearchResult runLocalSearch(POI2D* poi,
            const ReferenceSubset& reference_subset,
            int predicted_u, int predicted_v) const;

        // 将搜索结果写入 POI 的位移、初值、ZNCC 和实际子区半径字段。
        void storeResult(POI2D* poi, int subset_radius_x, int subset_radius_y,
            const SearchResult& result) const;

        // 清除上一帧的形函数和迭代状态，保留坐标后为本次整数搜索设置半径。
        void resetPoi(POI2D* poi, int subset_radius_x, int subset_radius_y) const;
        bool isCancellationRequested() const;
        int search_radius_ = 0;

    public:
        // 构造搜索器；半径以像素计，停止阈值用于提前接受候选。
        IntegerSearch2DPropagate(int subset_radius_x, int subset_radius_y,
                                 float integer_search_stop_zncc = 0.8f);
        ~IntegerSearch2DPropagate() override = default;

        // 注入可选取消令牌；搜索循环会在候选边界和螺旋步之间检查它。
        void setCancellationToken(dic::common::DicCancellationToken* cancellation);
        void setSearchRadius(int pixels) { search_radius_ = pixels; }

        // 预处理目标图，生成积分图、平方积分图和连续 CV_32F 像素缓存。
        void prepare() override;

        // 使用调用方已构建的目标缓存，避免整数搜索与其他阶段重复计算。
        void setPreparedTarget(
            Image2D& target,
            const cv::Mat& integral,
            const cv::Mat& squared_integral,
            const cv::Mat& float_image);

        // 构建整像素 POI 的参考缓存；失败表示越界、图像无效或纹理退化。
        bool buildReferenceCache(const POI2D* poi, ReferenceSubset& subset) const;

        // 通过子像素插值器构建参考缓存，边界需满足插值器的 4x4 支持域要求。
        // 对整个矩形子区计算零均值和范数。
        bool buildReferenceCacheWithInterpolation(
            const POI2D* poi,
            Interpolation2D& ref_interp,
            ReferenceSubset& subset) const;

        // 根据调用方已采样的行主序强度重建均值、范数和零均值数组。
        // 对整个矩形子区计算零均值和范数。
        bool buildReferenceCacheFromSamples(
            const POI2D* poi,
            const std::vector<float>& samples,
            ReferenceSubset& subset) const;

        // 复用参考缓存，并以指定整数中心改变候选访问顺序。
        void computeWithReferenceSubset(
            POI2D* poi,
            const ReferenceSubset& reference_subset,
            int center_u,
            int center_v);

        // 无传播的单点入口，以零位移为螺旋中心搜索完整合法域。
        void compute(POI2D* poi) override;

        // 以给定整数中心改变候选访问顺序，但不改变合法位移域。
        void compute(POI2D* poi, int center_u, int center_v);

        // 批量虚接口；传播和并行调度由 HybridDic2DStripParallel 负责。
        void compute(std::vector<POI2D>& poi_queue) override;
    };
}
