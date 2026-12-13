#include "sequence3d_strain_calculator.h"

#include "algorithm/common/robust_displacement_fit.h"
#include <algorithm/dic2d/engine/algorithm_parallelism.h>
#include <algorithm/third_party/eigen/Eigen/Dense>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <unordered_map>
#include <vector>

namespace dic::sequence3d {
namespace {

// 局部仿射模型含常数和三个空间导数，至少五个邻点为秩与抗噪声预留余量。
constexpr std::size_t kMinimumNeighborCount = 5;
constexpr int kDesignColumnCount = 4;
constexpr std::size_t kCancellationCheckInterval = 64;

struct FitSample
{
    std::size_t pointIndex;
    cv::Point3d referencePoint; // 左参考相机坐标系中的三维位置，用于邻域和设计矩阵中心化。
    cv::Point3d displacement; // 当前帧相对于参考帧的三维位移观测值。
};

struct GridCell
{
    std::int64_t x = 0; // 参考空间按窗口半径量化后的 x 桶坐标。
    std::int64_t y = 0; // 参考空间按窗口半径量化后的 y 桶坐标。
    std::int64_t z = 0; // 参考空间按窗口半径量化后的 z 桶坐标。

    bool operator==(const GridCell& other) const
    {
        return x == other.x && y == other.y && z == other.z;
    }
};

struct GridCellHash
{
    std::size_t operator()(const GridCell& cell) const
    {
        const std::size_t x = std::hash<std::int64_t>{}(cell.x);
        const std::size_t y = std::hash<std::int64_t>{}(cell.y);
        const std::size_t z = std::hash<std::int64_t>{}(cell.z);
        return x ^ (y + 0x9e3779b9U + (x << 6U) + (x >> 2U))
            ^ (z + 0x9e3779b9U + (y << 6U) + (y >> 2U));
    }
};

// 只读空间哈希将局部邻点搜索从全量扫描缩减为目标桶及其 26 个相邻桶。
class ReferenceSpaceGrid
{
public:
    bool build(const std::vector<FitSample>& samples, double cellSize)
    {
        // 桶宽等于拟合半径，因此 3x3x3 桶集合一定覆盖球形窗口的所有候选点。
        cellSize_ = cellSize;
        cells_.clear();
        cells_.reserve(samples.size());
        for (std::size_t index = 0; index < samples.size(); ++index) {
            GridCell cell;
            if (!toCell(samples[index].referencePoint, &cell))
                return false;
            cells_[cell].push_back(index);
        }
        return true;
    }

    bool collectCandidates(const cv::Point3d& center,
                           std::vector<std::size_t>* candidateIndices) const
    {
        GridCell centerCell;
        if (!toCell(center, &centerCell))
            return false;

        // 此处仅收集包围盒候选；精确球半径筛选由调用方随后完成。
        candidateIndices->clear();
        for (std::int64_t zOffset = -1; zOffset <= 1; ++zOffset) {
            for (std::int64_t yOffset = -1; yOffset <= 1; ++yOffset) {
                for (std::int64_t xOffset = -1; xOffset <= 1; ++xOffset) {
                    const GridCell cell{centerCell.x + xOffset,
                                        centerCell.y + yOffset,
                                        centerCell.z + zOffset};
                    const auto found = cells_.find(cell);
                    if (found != cells_.end()) {
                        candidateIndices->insert(candidateIndices->end(),
                                                 found->second.begin(),
                                                 found->second.end());
                    }
                }
            }
        }
        return true;
    }

private:
    // 三个维度都必须能安全量化，任一非法坐标都使该点不能进入空间索引。
    bool toCell(const cv::Point3d& point, GridCell* cell) const
    {
        return toCellCoordinate(point.x, &cell->x)
            && toCellCoordinate(point.y, &cell->y)
            && toCellCoordinate(point.z, &cell->z);
    }

    bool toCellCoordinate(double value, std::int64_t* coordinate) const
    {
        const double scaled = std::floor(value / cellSize_);
        const std::int64_t minimum = std::numeric_limits<std::int64_t>::min() + 1;
        const std::int64_t maximum = std::numeric_limits<std::int64_t>::max() - 1;
        if (!std::isfinite(scaled)
            || scaled < static_cast<double>(minimum)
            || scaled > static_cast<double>(maximum)) {
            return false;
        }
        *coordinate = static_cast<std::int64_t>(scaled);
        return true;
    }

    double cellSize_ = 1.0; // 当前参数窗口半径，也是参考空间哈希的单元边长。
    std::unordered_map<GridCell, std::vector<std::size_t>, GridCellHash> cells_; // 每个桶持有可用于拟合的样本索引。
};

// 每个 OpenMP 工作线程复用自己的 float 拟合缓冲区；容量按实际邻点数增长，避免为每个线程预分配全体样本规模。
struct FitWorkspace
{
    void resize(Eigen::Index sampleCount)
    {
        design.resize(sampleCount, kDesignColumnCount);
        displacement.resize(sampleCount, 3);
    }

    Eigen::MatrixXf design;
    Eigen::Matrix<float, Eigen::Dynamic, 3> displacement;
    std::vector<double> residualScratch;
    std::vector<std::size_t> candidateIndices;
    std::vector<std::size_t> neighborIndices;
};

// 点坐标和矩阵结果都必须有限；一旦发现 NaN/Inf，结果保持默认 invalid 而不参与应变计算。
bool isFinite(const cv::Point3d& point)
{
    return std::isfinite(point.x) && std::isfinite(point.y)
        && std::isfinite(point.z);
}

// 在并行区外的准备和提交阶段轮询取消，保证大点云可及时停止。
void throwIfCanceled(const dic::common::DicCancellationToken* cancellationToken)
{
    if (dic::common::isCancellationRequested(cancellationToken))
        throw dic::common::DicCanceledException();
}

bool cancellationRequested(
    const dic::common::DicCancellationToken* cancellationToken,
    const std::atomic_bool* cancellationObserved)
{
    return cancellationObserved->load(std::memory_order_relaxed)
        || dic::common::isCancellationRequested(cancellationToken);
}

// 对 u、v、w 三个分量分别执行 float 列主元 QR 最小二乘，输出以参考坐标为自变量的九个位移梯度。
bool fitGradient(const std::vector<FitSample>& samples,
                 const std::vector<std::size_t>& neighborIndices,
                 std::size_t targetIndex,
                 const cv::Point3d& center,
                 FitWorkspace* workspace,
                 const dic::common::DicCancellationToken* cancellationToken,
                 std::atomic_bool* cancellationObserved,
                 double* ux,
                 double* uy,
                 double* uz,
                 double* vx,
                 double* vy,
                 double* vz,
                 double* wx,
                 double* wy,
                 double* wz)
{
    const Eigen::Index sampleCount = static_cast<Eigen::Index>(neighborIndices.size());
    workspace->resize(sampleCount);
    Eigen::Index targetRow = -1;
    for (Eigen::Index row = 0; row < sampleCount; ++row) {
        if ((static_cast<std::size_t>(row) % kCancellationCheckInterval) == 0
            && cancellationRequested(cancellationToken, cancellationObserved)) {
            cancellationObserved->store(true, std::memory_order_relaxed);
            return false;
        }
        const FitSample& sample = samples[neighborIndices[static_cast<std::size_t>(row)]];
        if (sample.pointIndex == targetIndex)
            targetRow = row;
        // 以目标参考坐标中心化，可使常数项表示局部平移，后三项直接对应位移偏导。
        const float dx = static_cast<float>(sample.referencePoint.x - center.x);
        const float dy = static_cast<float>(sample.referencePoint.y - center.y);
        const float dz = static_cast<float>(sample.referencePoint.z - center.z);
        const float displacementX = static_cast<float>(sample.displacement.x);
        const float displacementY = static_cast<float>(sample.displacement.y);
        const float displacementZ = static_cast<float>(sample.displacement.z);
        if (!std::isfinite(dx) || !std::isfinite(dy) || !std::isfinite(dz)
            || !std::isfinite(displacementX) || !std::isfinite(displacementY)
            || !std::isfinite(displacementZ)) {
            return false;
        }

        workspace->design(row, 0) = 1.0F;
        workspace->design(row, 1) = dx;
        workspace->design(row, 2) = dy;
        workspace->design(row, 3) = dz;
        workspace->displacement.row(row) << displacementX, displacementY, displacementZ;
    }

    if (cancellationRequested(cancellationToken, cancellationObserved)) {
        cancellationObserved->store(true, std::memory_order_relaxed);
        return false;
    }

    Eigen::Matrix<float, kDesignColumnCount, 3> gradient;
    if (!dic::common::fitLocalDisplacement(workspace->design, workspace->displacement,
            targetRow, kMinimumNeighborCount, workspace->residualScratch, gradient))
        return false;

    // 第 0 行是截距；第 1 至 3 行分别是对参考坐标 x、y、z 的导数。
    *ux = gradient(1, 0);
    *uy = gradient(2, 0);
    *uz = gradient(3, 0);
    *vx = gradient(1, 1);
    *vy = gradient(2, 1);
    *vz = gradient(3, 1);
    *wx = gradient(1, 2);
    *wy = gradient(2, 2);
    *wz = gradient(3, 2);
    return true;
}

// 将九个位移梯度投影为用户请求的六个对称应变分量，并在写回前验证全部分量有限。
bool projectStrain(Sequence3DStrainType type,
                   double ux,
                   double uy,
                   double uz,
                   double vx,
                   double vy,
                   double vz,
                   double wx,
                   double wy,
                   double wz,
                   Sequence3DStrainResult* strain)
{
    if (type == Sequence3DStrainType::Cauchy) {
        // 小应变张量取位移梯度的对称部分，适用于小转角和小变形近似。
        strain->ex = ux;
        strain->ey = vy;
        strain->ez = wz;
        strain->exy = 0.5 * (uy + vx);
        strain->eyz = 0.5 * (vz + wy);
        strain->ezx = 0.5 * (wx + uz);
    } else if (type == Sequence3DStrainType::GreenLagrange) {
        // Green-Lagrange 形式保留梯度的二次项，可描述有限变形。
        strain->ex = ux + 0.5 * (ux * ux + vx * vx + wx * wx);
        strain->ey = vy + 0.5 * (uy * uy + vy * vy + wy * wy);
        strain->ez = wz + 0.5 * (uz * uz + vz * vz + wz * wz);
        strain->exy = 0.5 * (uy + vx + uy * ux + vy * vx + wy * wx);
        strain->eyz = 0.5 * (vz + wy + uz * uy + vz * vy + wz * wy);
        strain->ezx = 0.5 * (wx + uz + ux * uz + vx * vz + wx * wz);
    } else {
        return false;
    }

    strain->valid = std::isfinite(strain->ex) && std::isfinite(strain->ey)
        && std::isfinite(strain->ez) && std::isfinite(strain->exy)
        && std::isfinite(strain->eyz) && std::isfinite(strain->ezx);
    return strain->valid;
}

// 仅接受公开枚举中实现了投影公式的两种应变测度；未知枚举值按无效参数处理。
bool hasValidStrainType(Sequence3DStrainType type)
{
    return type == Sequence3DStrainType::Cauchy
        || type == Sequence3DStrainType::GreenLagrange;
}

// 在参考三维坐标中使用欧氏距离筛选邻点，半径单位与标定平移和点坐标一致。
bool withinRadius(const cv::Point3d& point,
                  const cv::Point3d& center,
                  double radiusSquared)
{
    const double dx = point.x - center.x;
    const double dy = point.y - center.y;
    const double dz = point.z - center.z;
    return dx * dx + dy * dy + dz * dz <= radiusSquared;
}

} // namespace

// 在参考三维空间中对每个有效点做局部仿射拟合；计算过程暂存结果，成功结束时才一次性提交到帧对象。
void calculateSequence3DStrain(
    const Sequence3DReferenceResult& reference,
    Sequence3DFrameResult& frame,
    const Sequence3DStrainParameters& parameters,
    const dic::common::DicCancellationToken* cancellationToken)
{
    throwIfCanceled(cancellationToken);
    // 先复制并清空应变字段，取消或参数无效时仍可原子地发布一致的无效应变结果。
    std::vector<Sequence3DPointResult> stagedPoints = frame.points;
    for (std::size_t index = 0; index < stagedPoints.size(); ++index) {
        if ((index % kCancellationCheckInterval) == 0)
            throwIfCanceled(cancellationToken);
        stagedPoints[index].strain = {};
    }

    if (parameters.windowRadius < 1 || parameters.windowRadius > 100
        || !hasValidStrainType(parameters.type)
        || reference.points.size() != stagedPoints.size()) {
        throwIfCanceled(cancellationToken);
        frame.points.swap(stagedPoints);
        return;
    }

    // 仅收集参考重建、当前重建和位移均有效的点；三者缺一都会破坏空间导数的物理含义。
    std::vector<FitSample> samples;
    samples.reserve(reference.points.size());
    for (std::size_t index = 0; index < reference.points.size(); ++index) {
        if ((index % kCancellationCheckInterval) == 0)
            throwIfCanceled(cancellationToken);
        const auto& referencePoint = reference.points[index];
        const auto& framePoint = stagedPoints[index];
        if (referencePoint.reference3DValid && framePoint.current3DValid
            && framePoint.displacementValid
            && isFinite(referencePoint.referencePoint)
            && isFinite(framePoint.currentPoint)
            && isFinite(framePoint.displacement)) {
            samples.push_back({index, referencePoint.referencePoint, framePoint.displacement});
        }
    }

    const double radius = static_cast<double>(parameters.windowRadius);
    const double radiusSquared = radius * radius;

    // 网格建立失败通常表示坐标无法安全量化，此时整帧保持应变无效而非产生部分错误值。
    ReferenceSpaceGrid grid;
    if (!grid.build(samples, radius)) {
        throwIfCanceled(cancellationToken);
        frame.points.swap(stagedPoints);
        return;
    }
    if (samples.size()
        > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throwIfCanceled(cancellationToken);
        frame.points.swap(stagedPoints);
        return;
    }

    // POI 间没有写冲突：样本和网格只读，每个线程持有自己的缓冲区且只写自己的暂存点。
    std::atomic_bool cancellationObserved{false};
    std::exception_ptr workerException;
    const std::int64_t targetCount = static_cast<std::int64_t>(stagedPoints.size());
#pragma omp parallel num_threads(opencorr::internal::algorithmWorkerCount())
    {
        FitWorkspace workspace;
#pragma omp for schedule(dynamic)
        for (std::int64_t targetOffset = 0; targetOffset < targetCount; ++targetOffset) {
            if (cancellationRequested(cancellationToken, &cancellationObserved)) {
                cancellationObserved.store(true, std::memory_order_relaxed);
                continue;
            }

            try {
                const std::size_t targetIndex = static_cast<std::size_t>(targetOffset);
                const auto& targetReference = reference.points[targetIndex];
                const auto& targetFrame = stagedPoints[targetIndex];
                if (!targetReference.reference3DValid || !targetFrame.current3DValid
                    || !targetFrame.displacementValid
                    || !isFinite(targetReference.referencePoint)
                    || !isFinite(targetFrame.currentPoint)
                    || !isFinite(targetFrame.displacement)) {
                    continue;
                }

                // 先取 27 个空间桶的候选，再做欧氏半径精筛，兼顾查询开销与圆球邻域精度。
                if (!grid.collectCandidates(targetReference.referencePoint,
                                            &workspace.candidateIndices)) {
                    continue;
                }

                workspace.neighborIndices.clear();
                for (std::size_t candidateOffset = 0;
                     candidateOffset < workspace.candidateIndices.size(); ++candidateOffset) {
                    if ((candidateOffset % kCancellationCheckInterval) == 0
                        && cancellationRequested(cancellationToken, &cancellationObserved)) {
                        cancellationObserved.store(true, std::memory_order_relaxed);
                        break;
                    }
                    const std::size_t sampleIndex = workspace.candidateIndices[candidateOffset];
                    if (withinRadius(samples[sampleIndex].referencePoint,
                                     targetReference.referencePoint, radiusSquared)) {
                        workspace.neighborIndices.push_back(sampleIndex);
                    }
                }
                if (cancellationObserved.load(std::memory_order_relaxed)
                    || workspace.neighborIndices.size() < kMinimumNeighborCount) {
                    continue;
                }

                double ux = 0.0;
                double uy = 0.0;
                double uz = 0.0;
                double vx = 0.0;
                double vy = 0.0;
                double vz = 0.0;
                double wx = 0.0;
                double wy = 0.0;
                double wz = 0.0;
                if (!fitGradient(samples, workspace.neighborIndices, targetIndex,
                                 targetReference.referencePoint,
                                 &workspace,
                                 cancellationToken,
                                 &cancellationObserved,
                                 &ux, &uy, &uz, &vx, &vy, &vz, &wx, &wy, &wz)) {
                    continue;
                }

                // 只有梯度拟合成功后才写入目标点的六分量应变。
                projectStrain(parameters.type,
                              ux, uy, uz, vx, vy, vz, wx, wy, wz,
                              &stagedPoints[targetIndex].strain);
            } catch (...) {
                cancellationObserved.store(true, std::memory_order_relaxed);
#pragma omp critical(sequence3d_strain_calculator_exception)
                {
                    if (!workerException)
                        workerException = std::current_exception();
                }
            }
        }
    }

    if (workerException)
        std::rethrow_exception(workerException);
    if (cancellationRequested(cancellationToken, &cancellationObserved))
        throw dic::common::DicCanceledException();
    // 所有点都处理完且未取消后再提交，保证观察者不会看到半计算帧。
    frame.points.swap(stagedPoints);
}

} // namespace dic::sequence3d
