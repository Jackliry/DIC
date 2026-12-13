#pragma once

#include <vector>

namespace dic::strain2d
{

// 参与局部二维位移梯度拟合的单个测量样本。
struct DisplacementSample2D
{
    double referenceX = 0.0; // 参考图坐标系中的 x 位置。
    double referenceY = 0.0; // 参考图坐标系中的 y 位置。
    double u = 0.0; // 该位置的累计水平位移。
    double v = 0.0; // 该位置的累计垂直位移。
    double zncc = -1.0; // 生成位移时的相关系数质量。
    bool matchValid = false; // 仅成功匹配样本可进入应变拟合。
};

// 局部最小二乘拟合的空间邻域和质量筛选参数。
struct StrainFitParameters2D
{
    double windowRadius = 20.0; // 以目标点为中心的圆形邻域半径。
    double znccThreshold = 0.8; // 候选样本被纳入拟合所需的最低 ZNCC。
};

// 一个 POI 的 Cauchy 小应变和 Green-Lagrange 有限应变测度。
struct StrainMeasures2D
{
    double cauchyExx = 0.0; // x 方向小正应变 du/dx。
    double cauchyEyy = 0.0; // y 方向小正应变 dv/dy。
    double cauchyExy = 0.0; // 小剪应变 0.5 * (du/dy + dv/dx)。
    double greenExx = 0.0; // 包含二次项的 Green-Lagrange x 正应变。
    double greenEyy = 0.0; // 包含二次项的 Green-Lagrange y 正应变。
    double greenExy = 0.0; // 包含二次项的 Green-Lagrange 剪应变。
    bool valid = false; // 邻域数量、矩阵秩和所有结果分量均满足要求时为真。
};

// 以参考坐标构建局部仿射位移模型并批量计算与输入样本同序的应变结果。
class LeastSquaresStrainCalculator2D
{
public:
    static std::vector<StrainMeasures2D> calculate(
        const std::vector<DisplacementSample2D>& samples,
        const StrainFitParameters2D& parameters);
};

} // namespace dic::strain2d
