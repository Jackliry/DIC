#include "least_squares_strain_calculator_2d.h"

#include "algorithm/dic2d/engine/algorithm_parallelism.h"
#include "algorithm/common/robust_displacement_fit.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace
{

using dic::strain2d::DisplacementSample2D;
using dic::strain2d::StrainMeasures2D;

struct BucketKey
{
    std::int64_t x = 0; // 参考坐标按窗口半径量化后的水平桶索引。
    std::int64_t y = 0; // 参考坐标按窗口半径量化后的垂直桶索引。

    bool operator==(const BucketKey& other) const noexcept
    {
        return x == other.x && y == other.y;
    }
};

struct BucketKeyHash
{
    std::size_t operator()(const BucketKey& key) const noexcept
    {
        const std::size_t xHash = std::hash<std::int64_t>{}(key.x);
        const std::size_t yHash = std::hash<std::int64_t>{}(key.y);
        return xHash ^ (yHash + 0x9e3779b9U + (xHash << 6U)
                        + (xHash >> 2U));
    }
};

using SpatialIndex =
    std::unordered_map<BucketKey, std::vector<std::size_t>, BucketKeyHash>;

struct FitScratch
{
    std::vector<double> residualScratch;
    std::vector<std::size_t> candidates; // 当前目标点窗口内的候选样本索引。
    Eigen::MatrixXd design; // 局部仿射模型 [1, dx, dy] 的设计矩阵。
    Eigen::Matrix<double, Eigen::Dynamic, 2> displacement; // 候选样本的 u、v 观测列。
};

// 有效样本必须同时满足匹配成功、数值有限和 ZNCC 阈值，防止坏点进入局部拟合。
bool isEligible(const DisplacementSample2D& sample, double znccThreshold)
{
    return sample.matchValid && std::isfinite(sample.referenceX)
        && std::isfinite(sample.referenceY) && std::isfinite(sample.u)
        && std::isfinite(sample.v) && std::isfinite(sample.zncc)
        && sample.zncc >= znccThreshold;
}

// 限制窗口半径和相关系数阈值，避免空间分桶溢出或生成无意义的邻域。
bool hasValidParameters(
    const dic::strain2d::StrainFitParameters2D& parameters)
{
    return std::isfinite(parameters.windowRadius)
        && parameters.windowRadius >= 1.0
        && parameters.windowRadius <= 100.0
        && std::isfinite(parameters.znccThreshold)
        && parameters.znccThreshold >= 0.0
        && parameters.znccThreshold <= 1.0;
}

// 将参考坐标映射到空间哈希桶；转换前检查有限性和 int64 边界以避免未定义截断。
bool bucketFor(double referenceX,
               double referenceY,
               double cellSize,
               BucketKey* bucket)
{
    const double x = std::floor(referenceX / cellSize);
    const double y = std::floor(referenceY / cellSize);
    const double minimum = static_cast<double>(
        std::numeric_limits<std::int64_t>::min());
    const double maximum = -minimum;
    if (!std::isfinite(x) || !std::isfinite(y)
        || x <= minimum || x >= maximum
        || y <= minimum || y >= maximum) {
        return false;
    }

    bucket->x = static_cast<std::int64_t>(x);
    bucket->y = static_cast<std::int64_t>(y);
    return true;
}

// 所有应变分量均有限才可向调用方声明该点的局部拟合有效。
bool isFinite(const StrainMeasures2D& measure)
{
    return std::isfinite(measure.cauchyExx) && std::isfinite(measure.cauchyEyy)
        && std::isfinite(measure.cauchyExy) && std::isfinite(measure.greenExx)
        && std::isfinite(measure.greenEyy) && std::isfinite(measure.greenExy);
}

// 对一个目标点收集半径内样本，以仿射位移场最小二乘估计位移梯度并换算两种应变定义。
StrainMeasures2D fitTarget(std::size_t targetIndex,
                           const std::vector<DisplacementSample2D>& samples,
                           const std::vector<unsigned char>& eligibility,
                           const SpatialIndex& spatialIndex,
                           double windowRadius,
                           FitScratch& scratch)
{
    StrainMeasures2D measure;
    if (eligibility[targetIndex] == 0U)
        return measure;

    const DisplacementSample2D& target = samples[targetIndex];
    BucketKey targetBucket;
    if (!bucketFor(target.referenceX,
                   target.referenceY,
                   windowRadius,
                   &targetBucket)) {
        return measure;
    }
    // 只需查看目标桶及其八邻域；桶宽等于窗口半径，覆盖完整圆形邻域而无需扫描全体样本。
    const double radiusSquared = windowRadius * windowRadius;

    std::vector<std::size_t>& candidates = scratch.candidates;
    candidates.clear();
    for (int yOffset = -1; yOffset <= 1; ++yOffset) {
        for (int xOffset = -1; xOffset <= 1; ++xOffset) {
            const BucketKey bucket{targetBucket.x + xOffset,
                                   targetBucket.y + yOffset};
            const auto bucketIt = spatialIndex.find(bucket);
            if (bucketIt == spatialIndex.end())
                continue;

            for (const std::size_t candidateIndex : bucketIt->second) {
                const DisplacementSample2D& candidate =
                    samples[candidateIndex];
                const double dx = candidate.referenceX - target.referenceX;
                const double dy = candidate.referenceY - target.referenceY;
                if (dx * dx + dy * dy <= radiusSquared)
                    candidates.push_back(candidateIndex);
            }
        }
    }

    // 三参数仿射面至少需要三点；使用五点下限为退化或近共线邻域留下余量。
    if (candidates.size() < 5U)
        return measure;

    const Eigen::Index rowCount =
        static_cast<Eigen::Index>(candidates.size());
    scratch.design.resize(rowCount, 3);
    scratch.displacement.resize(rowCount, 2);
    Eigen::Index targetRow = -1;
    for (Eigen::Index row = 0; row < rowCount; ++row) {
        if (candidates[static_cast<std::size_t>(row)] == targetIndex)
            targetRow = row;
        const DisplacementSample2D& candidate =
            samples[candidates[static_cast<std::size_t>(row)]];
        const double dx = candidate.referenceX - target.referenceX;
        const double dy = candidate.referenceY - target.referenceY;
        // 两列坐标偏移的回归系数分别是 u、v 对 x、y 的一阶导数。
        scratch.design(row, 0) = 1.0;
        scratch.design(row, 1) = dx;
        scratch.design(row, 2) = dy;
        scratch.displacement(row, 0) = candidate.u;
        scratch.displacement(row, 1) = candidate.v;
    }

    Eigen::Matrix<double, Eigen::Dynamic, 2> coefficients;
    if (!dic::common::fitLocalDisplacement(scratch.design, scratch.displacement,
                                            targetRow, 5, scratch.residualScratch, coefficients))
        return measure;

    const double ux = coefficients(1, 0);
    const double uy = coefficients(2, 0);
    const double vx = coefficients(1, 1);
    const double vy = coefficients(2, 1);

    // Cauchy 小应变取对称位移梯度；Green-Lagrange 应变额外保留有限变形二次项。
    measure.cauchyExx = ux;
    measure.cauchyEyy = vy;
    measure.cauchyExy = 0.5 * (uy + vx);
    measure.greenExx = ux + 0.5 * (ux * ux + vx * vx);
    measure.greenEyy = vy + 0.5 * (uy * uy + vy * vy);
    measure.greenExy = 0.5 * (uy + vx + uy * ux + vy * vx);
    measure.valid = isFinite(measure);
    return measure;
}

} // namespace

namespace dic::strain2d
{

std::vector<StrainMeasures2D> LeastSquaresStrainCalculator2D::calculate(
    const std::vector<DisplacementSample2D>& samples,
    const StrainFitParameters2D& parameters)
{
    // 结果与输入样本一一对应；任何无效点保留默认 invalid 测量而不改变索引关系。
    std::vector<StrainMeasures2D> results(samples.size());
    if (!hasValidParameters(parameters))
        return results;

    std::vector<unsigned char> eligibility(samples.size(), 0U);
    SpatialIndex spatialIndex;

    // 先串行构建只读空间索引，随后并行拟合阶段可以无锁共享它。
    for (std::size_t sampleIndex = 0; sampleIndex < samples.size();
         ++sampleIndex) {
        const DisplacementSample2D& sample = samples[sampleIndex];
        if (!isEligible(sample, parameters.znccThreshold))
            continue;

        BucketKey bucket;
        if (!bucketFor(sample.referenceX,
                       sample.referenceY,
                       parameters.windowRadius,
                       &bucket)) {
            continue;
        }

        eligibility[sampleIndex] = 1U;
        spatialIndex[bucket].push_back(sampleIndex);
    }

#pragma omp parallel num_threads(opencorr::internal::algorithmWorkerCount())
    {
        // 每个 OpenMP 线程拥有独立的临时矩阵和候选列表，避免 Eigen 缓冲区竞争。
        FitScratch scratch;

#pragma omp for schedule(static)
        for (int targetIndex = 0;
             targetIndex < static_cast<int>(samples.size());
             ++targetIndex) {
            results[static_cast<std::size_t>(targetIndex)] = fitTarget(
                static_cast<std::size_t>(targetIndex),
                samples,
                eligibility,
                spatialIndex,
                parameters.windowRadius,
                scratch);
        }
    }

    return results;
}

} // namespace dic::strain2d
