#include "integer_search_2d_propagate.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>

#include <omp.h>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define DIC_INTEGER_ZNCC_SSE2 1
#endif

namespace
{
    // 整数位移阶段采用步长 2 的规则网格。相邻落点之间空 1 个像素，
    // 任意整数位移离最近落点仍不超过 1 个像素，留给 ICGN 收回。
    constexpr int kIntegerSearchStep = 2;

    // C++ 的负数取模会得到负余数。转成 [0, step) 后才能对齐到 center + n * step。
    int stepRemainder(int offset)
    {
        int remainder = offset % kIntegerSearchStep;
        if (remainder < 0)
            remainder += kIntegerSearchStep;
        return remainder;
    }

    // 将下界向上对齐到以 center 为原点的搜索网格，螺旋访问不会落到窗口外的余数位置。
    int alignAtLeast(int value, int center)
    {
        const int remainder = stepRemainder(value - center);
        if (remainder == 0)
            return value;
        return value + (kIntegerSearchStep - remainder);
    }

    // 将上界向下对齐到同一网格，保证网格候选的首尾都在合法位移范围内。
    int alignAtMost(int value, int center)
    {
        return value - stepRemainder(value - center);
    }
}
namespace opencorr
{
    // 保存子区几何和提前接受 ZNCC 阈值；完整搜索窗口按图像合法边界构建。
    IntegerSearch2DPropagate::IntegerSearch2DPropagate(
        int subset_radius_x, int subset_radius_y,
        float integer_search_stop_zncc)
    {
        this->subset_radius_x = subset_radius_x;
        this->subset_radius_y = subset_radius_y;
        this->integer_search_stop_zncc = integer_search_stop_zncc;
    }

    void IntegerSearch2DPropagate::setCancellationToken(
        dic::common::DicCancellationToken* cancellation)
    {
        cancellation_ = cancellation;
    }

    bool IntegerSearch2DPropagate::buildReferenceCache(
        const POI2D* poi,
        ReferenceSubset& subset) const
    {
        // 整像素参考缓存仅包含零均值强度、均值和范数，可被多个目标窗口反复使用。
        return buildReferenceSubset(poi, subset_radius_x, subset_radius_y, subset);
    }

    bool IntegerSearch2DPropagate::buildReferenceCacheWithInterpolation(
        const POI2D* poi,
        Interpolation2D& ref_interp,
        ReferenceSubset& subset) const
    {
        // 子像素 POI 通过参考插值器采样；边界保留 4x4 双三次插值所需的支持域。
        if (poi == nullptr || ref_img == nullptr || !ref_img->cv_mat.data)
            return false;

        if (poi->x - subset_radius_x < 1.f
            || poi->y - subset_radius_y < 1.f
            || poi->x + subset_radius_x >= ref_img->width - 2
            || poi->y + subset_radius_y >= ref_img->height - 2)
        {
            return false;
        }

        subset.radius_x = subset_radius_x;
        subset.radius_y = subset_radius_y;
        subset.width = subset_radius_x * 2 + 1;
        subset.height = subset_radius_y * 2 + 1;
        subset.size = subset.width * subset.height;
        subset.mean = 0.0;
        subset.norm = 0.0;
        subset.inverse_sqrt_norm = 0.0;
        subset.zero_mean_pixels.assign(static_cast<std::size_t>(subset.size), 0.f);

        double sum = 0.0;
        double square_sum = 0.0;
        std::size_t index = 0;
        Point2D sample;
        for (int local_y = -subset_radius_y; local_y <= subset_radius_y; ++local_y) {
            for (int local_x = -subset_radius_x; local_x <= subset_radius_x; ++local_x) {
                sample.x = poi->x + static_cast<float>(local_x);
                sample.y = poi->y + static_cast<float>(local_y);
                const double value = static_cast<double>(ref_interp.compute(sample));
                if (!std::isfinite(value) || value < 0.0)
                    return false;

                sum += value;
                square_sum += value * value;
                subset.zero_mean_pixels[index] = static_cast<float>(value);
                ++index;
            }
        }

        // ZNCC 分母中的参考平方范数只与参考子区有关，构建一次后无需为每个候选重算。
        subset.mean = sum / subset.size;
        subset.norm = square_sum - sum * sum / subset.size;
        if (subset.norm <= norm_epsilon)
            return false;
        subset.inverse_sqrt_norm = 1.0 / std::sqrt(subset.norm);

        for (float& value : subset.zero_mean_pixels)
        {
            value = static_cast<float>(static_cast<double>(value) - subset.mean);
        }
        return true;
    }

    bool IntegerSearch2DPropagate::buildReferenceCacheFromSamples(
        const POI2D* poi,
        const std::vector<float>& samples,
        ReferenceSubset& subset) const
    {
        // 首帧复用路径已抽取好强度样本，此处仅重建零均值表示和统计量。
        if (poi == nullptr)
            return false;

        const int width = subset_radius_x * 2 + 1;
        const int height = subset_radius_y * 2 + 1;
        const int size = width * height;
        if (samples.size() != static_cast<std::size_t>(size))
            return false;

        subset.radius_x = subset_radius_x;
        subset.radius_y = subset_radius_y;
        subset.width = width;
        subset.height = height;
        subset.size = size;
        subset.mean = 0.0;
        subset.norm = 0.0;
        subset.inverse_sqrt_norm = 0.0;
        subset.zero_mean_pixels.assign(static_cast<std::size_t>(size), 0.f);

        double sum = 0.0;
        double square_sum = 0.0;
        for (int index = 0; index < size; ++index) {
            const double value = static_cast<double>(samples[static_cast<std::size_t>(index)]);
            sum += value;
            square_sum += value * value;
            subset.zero_mean_pixels[static_cast<std::size_t>(index)] =
                static_cast<float>(value);
        }
        subset.mean = sum / size;
        subset.norm = square_sum - sum * sum / size;
        if (subset.norm <= norm_epsilon)
            return false;
        subset.inverse_sqrt_norm = 1.0 / std::sqrt(subset.norm);

        for (int index = 0; index < size; ++index) {
            float& value = subset.zero_mean_pixels[static_cast<std::size_t>(index)];
            value = static_cast<float>(static_cast<double>(value) - subset.mean);
        }
        return true;
    }

    void IntegerSearch2DPropagate::prepare()
    {
        // 目标图像的强度和强度平方积分图使每个候选子区的统计量查询为 O(1)。
        tar_integral.release();
        tar_sq_integral.release();
        tar_float.release();

        // 准备失败时保持积分图为空，compute 会把 POI 标记为未就绪。
        if (tar_img == nullptr || !tar_img->cv_mat.data)
        {
            return;
        }

        cv::integral(tar_img->cv_mat, tar_integral, tar_sq_integral, CV_64F, CV_64F);
        tar_img->cv_mat.convertTo(tar_float, CV_32F);
    }

    void IntegerSearch2DPropagate::setPreparedTarget(
        Image2D& target,
        const cv::Mat& integral,
        const cv::Mat& squared_integral,
        const cv::Mat& float_image)
    {
        // 接受外部共享的目标预处理结果，避免整数搜索和 ICGN 重复构造目标侧数据。
        tar_img = &target;
        tar_integral = integral;
        tar_sq_integral = squared_integral;
        tar_float = float_image;
    }

    bool IntegerSearch2DPropagate::isReferenceSubsetInside(
        const POI2D* poi,
        int subset_radius_x, int subset_radius_y) const
    {
        // 将 POI 坐标截断为整数后，要求以两个半径扩张的闭区间完全落在参考图内。

        if (ref_img == nullptr || poi == nullptr)
        {
            return false;
        }

        const int poi_x = static_cast<int>(poi->x);
        const int poi_y = static_cast<int>(poi->y);

        return poi_x - subset_radius_x >= 0
            && poi_x + subset_radius_x <= ref_img->width - 1
            && poi_y - subset_radius_y >= 0
            && poi_y + subset_radius_y <= ref_img->height - 1;
    }

    bool IntegerSearch2DPropagate::isTargetSubsetInside(
        const POI2D* poi,
        int subset_radius_x, int subset_radius_y,
        int displacement_u, int displacement_v) const
    {
        // 目标子区中心为 POI 加整数位移；该检查先于任何目标图像访问执行。
        if (tar_img == nullptr || poi == nullptr)
        {
            return false;
        }

        const int target_x = static_cast<int>(poi->x) + displacement_u;
        const int target_y = static_cast<int>(poi->y) + displacement_v;

        return target_x - subset_radius_x >= 0
            && target_x + subset_radius_x <= tar_img->width - 1
            && target_y - subset_radius_y >= 0
            && target_y + subset_radius_y <= tar_img->height - 1;
    }


    bool IntegerSearch2DPropagate::buildReferenceSubset(
        const POI2D* poi,
        int subset_radius_x, int subset_radius_y,
        ReferenceSubset& subset) const
    {
        // 读取整像素参考子区，计算强度和及平方和，再原地转换为零均值样本数组。
        if (!isReferenceSubsetInside(poi, subset_radius_x, subset_radius_y)
            || !ref_img->cv_mat.data)
        {
            return false;
        }

        subset.radius_x = subset_radius_x;
        subset.radius_y = subset_radius_y;
        subset.width = 2 * subset_radius_x + 1;
        subset.height = 2 * subset_radius_y + 1;
        subset.size = subset.width * subset.height;

        subset.mean = 0.0;
        subset.norm = 0.0;
        subset.inverse_sqrt_norm = 0.0;

        subset.zero_mean_pixels.assign(
            static_cast<std::size_t>(subset.size), 0.f);

        const int poi_x = static_cast<int>(poi->x);
        const int poi_y = static_cast<int>(poi->y);

        double sum = 0.0;
        double square_sum = 0.0;
        std::size_t index = 0;

        for (int local_y = -subset_radius_y; local_y <= subset_radius_y; ++local_y)
        {
            const uchar* ref_row = ref_img->cv_mat.ptr<uchar>(poi_y + local_y);
            for (int local_x = -subset_radius_x; local_x <= subset_radius_x; ++local_x)
            {
                const double value = static_cast<double>(ref_row[poi_x + local_x]);
                sum += value;
                square_sum += value * value;
                subset.zero_mean_pixels[index] = static_cast<float>(value);
                ++index;
            }
        }

        subset.mean = sum / subset.size;
        subset.norm = square_sum - sum * sum / subset.size;
        if (subset.norm <= norm_epsilon)
        {
            return false;
        }
        subset.inverse_sqrt_norm = 1.0 / std::sqrt(subset.norm);

        for (float& value : subset.zero_mean_pixels)
        {
            value = static_cast<float>(static_cast<double>(value) - subset.mean);
        }
        return true;
    }

    float IntegerSearch2DPropagate::computeZNCC(
        const POI2D* poi,
        const ReferenceSubset& subset,
        int displacement_u, int displacement_v) const
    {
        // 返回 -2 表示该候选的目标子区越界；其余有限值是标准零均值归一化相关系数。
        if (!isTargetSubsetInside(poi, subset.radius_x, subset.radius_y,
                                  displacement_u, displacement_v))
        {
            return -2.f;
        }

        const int poi_x = static_cast<int>(poi->x);
        const int poi_y = static_cast<int>(poi->y);

        const int tar_left = poi_x + displacement_u - subset.radius_x;
        const int tar_top = poi_y + displacement_v - subset.radius_y;
        const int tar_right = poi_x + displacement_u + subset.radius_x;
        const int tar_bottom = poi_y + displacement_v + subset.radius_y;

        // 目标均值和平方范数来自积分图，逐像素循环只保留相关系数分子。
        const double* const integral_top = tar_integral.ptr<double>(tar_top);
        const double* const integral_bottom = tar_integral.ptr<double>(tar_bottom + 1);
        const double* const sq_integral_top = tar_sq_integral.ptr<double>(tar_top);
        const double* const sq_integral_bottom = tar_sq_integral.ptr<double>(tar_bottom + 1);
        const double tar_sum = integral_bottom[tar_right + 1]
                             - integral_top[tar_right + 1]
                             - integral_bottom[tar_left]
                             + integral_top[tar_left];
        const double tar_square_sum = sq_integral_bottom[tar_right + 1]
                                    - sq_integral_top[tar_right + 1]
                                    - sq_integral_bottom[tar_left]
                                    + sq_integral_top[tar_left];

        const double tar_norm = tar_square_sum
                              - tar_sum * tar_sum / subset.size;

        double numerator = 0.0;
        const float* const reference_pixels = subset.zero_mean_pixels.data();
        for (int row = 0; row < subset.height; ++row)
        {
            const float* const tar_row = tar_float.ptr<float>(tar_top + row) + tar_left;
            const float* const ref_row = reference_pixels + row * subset.width;
            int column = 0;
#if defined(DIC_INTEGER_ZNCC_SSE2)
            // 四列并行相乘，仍按原像素顺序以双精度累加，保证 ZNCC 排序稳定。
            for (; column + 4 <= subset.width; column += 4)
            {
                const __m128 products = _mm_mul_ps(_mm_loadu_ps(ref_row + column),
                                                   _mm_loadu_ps(tar_row + column));
                alignas(16) float lanes[4];
                _mm_store_ps(lanes, products);
                numerator += lanes[0];
                numerator += lanes[1];
                numerator += lanes[2];
                numerator += lanes[3];
            }
#endif
            for (; column < subset.width; ++column)
                numerator += ref_row[column] * tar_row[column];
        }

        // zero_mean_pixels 与目标原始强度相乘等价于两边都去均值后的内积。
        return static_cast<float>(
            numerator * subset.inverse_sqrt_norm / std::sqrt(tar_norm));
    }

    bool IntegerSearch2DPropagate::isBetterCandidate(
        const SearchCandidate& left,
        const SearchCandidate& right) const
    {
        // 首先选择更高 ZNCC；分数相同时优先较小位移模长，使结果稳定地偏向窗口中心。
        if (left.zncc > right.zncc)
        {
            return true;
        }
        if (right.zncc > left.zncc)
        {
            return false;
        }

        const double left_distance =
            static_cast<double>(left.u) * left.u
          + static_cast<double>(left.v) * left.v;

        const double right_distance =
            static_cast<double>(right.u) * right.u
          + static_cast<double>(right.v) * right.v;

        if (left_distance != right_distance)
        {
            return left_distance < right_distance;
        }

        return true;
    }

    IntegerSearch2DPropagate::SearchWindow
    IntegerSearch2DPropagate::makeSearchWindow(
        const POI2D* poi,
        int subset_radius_x,
        int subset_radius_y,
        int center_u,
        int center_v) const
    {
        // 合法位移盒即完整搜索域，中心仅决定螺旋遍历顺序。
        SearchWindow window;

        if (poi == nullptr || tar_img == nullptr)
        {
            return window;
        }

        const int poi_x = static_cast<int>(poi->x);
        const int poi_y = static_cast<int>(poi->y);

        const int legal_min_u = subset_radius_x - poi_x;
        const int legal_max_u = tar_img->width - 1
                              - subset_radius_x - poi_x;
        const int legal_min_v = subset_radius_y - poi_y;
        const int legal_max_v = tar_img->height - 1
                              - subset_radius_y - poi_y;

        window.center_u = center_u;
        window.center_v = center_v;

        window.min_u = legal_min_u;
        window.max_u = legal_max_u;
        window.min_v = legal_min_v;
        window.max_v = legal_max_v;
        if (search_radius_ > 0) {
            window.min_u = std::max(legal_min_u, center_u - search_radius_);
            window.max_u = std::min(legal_max_u, center_u + search_radius_);
            window.min_v = std::max(legal_min_v, center_v - search_radius_);
            window.max_v = std::min(legal_max_v, center_v + search_radius_);
        }

        // 中心不必位于合法盒内；runWindowSearch 会跳过越界中心并继续遍历剩余网格。
        window.valid = (window.min_u <= window.max_u)
                    && (window.min_v <= window.max_v);

        return window;
    }

    IntegerSearch2DPropagate::SearchResult
    IntegerSearch2DPropagate::runWindowSearch(
        POI2D* poi,
        const ReferenceSubset& reference_subset,
        const SearchWindow& window) const
    {
        // 从窗口中心开始按螺旋顺序枚举，优先验证传播或预测给出的位移。
        if (!window.valid)
        {
            return SearchResult{};
        }
        if (isCancellationRequested())
        {
            return SearchResult{};
        }

        // best 保存已评估候选中的最优项，即使没有达到提前接受阈值也可作为回退结果。
        SearchCandidate best{
            0, 0, -std::numeric_limits<float>::infinity()};

        const int first_u = alignAtLeast(window.min_u, window.center_u);
        const int last_u = alignAtMost(window.max_u, window.center_u);
        const int first_v = alignAtLeast(window.min_v, window.center_v);
        const int last_v = alignAtMost(window.max_v, window.center_v);

        if (first_u > last_u || first_v > last_v)
        {
            return SearchResult{};
        }

        const std::size_t u_count =
            static_cast<std::size_t>((last_u - first_u) / kIntegerSearchStep + 1);
        const std::size_t v_count =
            static_cast<std::size_t>((last_v - first_v) / kIntegerSearchStep + 1);
        const std::size_t target_count = u_count * v_count;

        std::size_t visited_count = 0;

        // 单点评价统一处理取消、窗口边界、ZNCC 计算、比较规则与提前接受。
        auto evaluate = [&](int displacement_u, int displacement_v,
                            SearchResult& accepted_result) -> bool
        {
            if (isCancellationRequested())
            {
                return false;
            }

            if (displacement_u < first_u || displacement_u > last_u
                || displacement_v < first_v || displacement_v > last_v)
            {
                return false;
            }

            ++visited_count;

            const float zncc = computeZNCC(
                poi, reference_subset,
                displacement_u, displacement_v);

            if (std::isfinite(zncc) && zncc != -2.f)
            {
                SearchCandidate candidate{
                    displacement_u, displacement_v, zncc};

                if (isBetterCandidate(candidate, best))
                {
                    best = candidate;
                }

                // 阈值由构造参数提供；命中后不必继续搜索更远的螺旋环。
                if (zncc >= integer_search_stop_zncc)
                {
                    accepted_result.u = candidate.u;
                    accepted_result.v = candidate.v;
                    accepted_result.zncc = candidate.zncc;
                    return true;
                }
            }
            return false;
        };

        // 中心候选先行，常见的传播初值正确时可在一次 ZNCC 计算后返回。
        SearchResult accepted_result;
        if (evaluate(window.center_u, window.center_v, accepted_result))
        {
            return accepted_result;
        }

        int max_distance = 0;
        max_distance = std::max(max_distance,
            std::abs(first_u - window.center_u));
        max_distance = std::max(max_distance,
            std::abs(last_u - window.center_u));
        max_distance = std::max(max_distance,
            std::abs(first_v - window.center_v));
        max_distance = std::max(max_distance,
            std::abs(last_v - window.center_v));

        // 上限覆盖窗口的最远网格点；额外余量防止对齐和整除导致的少遍历。
        const int max_grid_radius = max_distance / kIntegerSearchStep + 2;
        const std::size_t max_spiral_steps =
            static_cast<std::size_t>(2 * max_grid_radius + 1)
          * static_cast<std::size_t>(2 * max_grid_radius + 1);

        int current_u = window.center_u;
        int current_v = window.center_v;
        int leg_length = 1;
        std::size_t spiral_steps = 0;

        // 螺旋依次向右、向下、向左、向上移动，每走两条边将边长加一。
        while (visited_count < target_count
               && spiral_steps < max_spiral_steps
               && !isCancellationRequested())
        {
            for (int i = 0;
                 i < leg_length && visited_count < target_count
                     && !isCancellationRequested();
                 ++i)
            {
                current_u += kIntegerSearchStep;
                ++spiral_steps;
                if (evaluate(current_u, current_v, accepted_result))
                {
                    return accepted_result;
                }
            }
            for (int i = 0;
                 i < leg_length && visited_count < target_count
                     && !isCancellationRequested();
                 ++i)
            {
                current_v += kIntegerSearchStep;
                ++spiral_steps;
                if (evaluate(current_u, current_v, accepted_result))
                {
                    return accepted_result;
                }
            }
            ++leg_length;

            for (int i = 0;
                 i < leg_length && visited_count < target_count
                     && !isCancellationRequested();
                 ++i)
            {
                current_u -= kIntegerSearchStep;
                ++spiral_steps;
                if (evaluate(current_u, current_v, accepted_result))
                {
                    return accepted_result;
                }
            }
            for (int i = 0;
                 i < leg_length && visited_count < target_count
                     && !isCancellationRequested();
                 ++i)
            {
                current_v -= kIntegerSearchStep;
                ++spiral_steps;
                if (evaluate(current_u, current_v, accepted_result))
                {
                    return accepted_result;
                }
            }
            ++leg_length;
        }

        // 没有候选达到阈值时返回已访问候选中按确定性规则选择的最优结果。
        SearchResult result;
        result.u = best.u;
        result.v = best.v;
        result.zncc = best.zncc;
        return result;
    }

    void IntegerSearch2DPropagate::resetPoi(
        POI2D* poi, int subset_radius_x, int subset_radius_y) const
    {
        // 整数阶段只输出平移初值，因此清除先前形函数和迭代状态，避免串帧残留。
        std::fill(std::begin(poi->deformation.p),
                  std::end(poi->deformation.p), 0.f);

        poi->result.u0 = 0.f;
        poi->result.v0 = 0.f;
        poi->result.iteration = 0.f;
        poi->result.convergence = 0.f;
        poi->subset_radius.x = static_cast<float>(subset_radius_x);
        poi->subset_radius.y = static_cast<float>(subset_radius_y);
    }

    void IntegerSearch2DPropagate::storeResult(
        POI2D* poi,
        int subset_radius_x, int subset_radius_y,
        const SearchResult& result) const
    {
        // 将离散搜索结果写入平移和 ICGN 初值字段，并将特殊返回值裁剪到约定范围 [-2,1]。
        poi->subset_radius.x = static_cast<float>(subset_radius_x);
        poi->subset_radius.y = static_cast<float>(subset_radius_y);

        poi->deformation.u = static_cast<float>(result.u);
        poi->deformation.v = static_cast<float>(result.v);
        poi->result.u0 = poi->deformation.u;
        poi->result.v0 = poi->deformation.v;

        poi->result.zncc = std::max(-2.f, std::min(1.f, result.zncc));
    }

    void IntegerSearch2DPropagate::compute(POI2D* poi)
    {
        compute(poi, 0, 0);
    }

    void IntegerSearch2DPropagate::compute(
        POI2D* poi,
        int center_u, int center_v)
    {
        // 预测值只影响遍历优先级，整数阶段始终搜索全部合法目标位移。
        if (poi == nullptr)
        {
            return;
        }
        if (isCancellationRequested())
        {
            poi->result.zncc = -1.f;
            return;
        }

        int subset_rx = subset_radius_x;
        int subset_ry = subset_radius_y;

        resetPoi(poi, subset_rx, subset_ry);

        if (ref_img == nullptr || tar_img == nullptr
            || !ref_img->cv_mat.data || !tar_img->cv_mat.data
            || tar_integral.empty() || tar_sq_integral.empty() || tar_float.empty())
        {
            poi->result.zncc = -1.f;
            return;
        }

        ReferenceSubset reference_subset;
        if (!buildReferenceSubset(poi, subset_rx, subset_ry,
                                  reference_subset))
        {
            poi->result.zncc = isReferenceSubsetInside(
                poi, subset_rx, subset_ry) ? -2.f : -1.f;
            return;
        }

        const SearchWindow window = makeSearchWindow(
            poi, subset_rx, subset_ry,
            center_u, center_v);

        storeResult(poi, subset_rx, subset_ry,
                    runWindowSearch(poi, reference_subset, window));
    }

    void IntegerSearch2DPropagate::computeWithReferenceSubset(
        POI2D* poi,
        const ReferenceSubset& reference_subset,
        int center_u,
        int center_v)
    {
        // 复用调用方提供的参考数据，同时扫描完整合法目标位移域。
        if (poi == nullptr)
            return;
        if (isCancellationRequested()) {
            poi->result.zncc = -1.f;
            return;
        }

        resetPoi(poi, subset_radius_x, subset_radius_y);
        if (ref_img == nullptr || tar_img == nullptr
            || !ref_img->cv_mat.data || !tar_img->cv_mat.data
            || tar_integral.empty() || tar_sq_integral.empty() || tar_float.empty()
            || reference_subset.zero_mean_pixels.empty())
        {
            poi->result.zncc = -1.f;
            return;
        }

        const SearchWindow window = makeSearchWindow(
            poi,
            subset_radius_x,
            subset_radius_y,
            center_u,
            center_v);
        // 没有任何合法目标位移时使用 -2，区别于图像或缓存尚未准备的 -1。
        if (!window.valid) {
            poi->result.zncc = -2.f;
            return;
        }

        storeResult(
            poi,
            subset_radius_x,
            subset_radius_y,
            runWindowSearch(poi, reference_subset, window));
    }

    void IntegerSearch2DPropagate::compute(std::vector<POI2D>& poi_queue)
    {
        // 批量传播次序由 HybridDic2DStripParallel 管理，本类保留该虚接口但不在此并行处理。
    }
    bool IntegerSearch2DPropagate::isCancellationRequested() const
    {
        return dic::common::isCancellationRequested(cancellation_);
    }
}
