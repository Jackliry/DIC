#pragma once

#include "algorithm/dic3d/sequence3d_types.h"

namespace dic::sequence3d {

// 在参考三维空间中为当前帧每个有效点拟合局部位移梯度，
// 并将请求的应变测度写入 frame.points。
// reference 提供固定的参考三维坐标，frame 提供当前三维点与位移；
// 只有 referencePoint、currentPoint 和 displacement 均有效的点才参与拟合。
// parameters.windowRadius 决定邻域范围，parameters.type 选择输出的应变定义；
// 邻域不足或矩阵求解失败的点保留无效应变，不会改变其位移有效标记。
// cancellationToken 可以在大批量点计算期间终止工作；取消时暂存结果不会部分写回 frame。
void calculateSequence3DStrain(
    const Sequence3DReferenceResult& reference,
    Sequence3DFrameResult& frame,
    const Sequence3DStrainParameters& parameters,
    const dic::common::DicCancellationToken* cancellationToken = nullptr);

} // namespace dic::sequence3d
