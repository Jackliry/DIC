#pragma once

#include "algorithm/dic3d/sequence3d_types.h"

// 三维 DIC 序列算法的公共入口。
// 具体实现负责校准加载、参考双目匹配、左右相机时间跟踪、
// 参考/当前三维点重建以及三维位移计算。调用方只需要准备请求对象，
// 不必直接管理中间的二维跟踪结果或几何校正缓存。
namespace dic::sequence3d {

// 执行一次完整的三维 DIC 序列分析。
// request 中包含左右参考图、同步当前帧（或成对加载器）、初始 POI、
// 标定文件和算法参数；返回值包含参考三维形貌以及每个当前帧的三维位移结果。
// 左右帧数量、图像尺寸、POI 边界和标定矩阵会在计算前校验；不满足约束时抛出
// Sequence3DException，调用方请求取消时抛出 dic::common::DicCanceledException。
// 函数不会修改 request，也不会要求调用方持有算法内部缓存的生命周期。
Sequence3DResult runSequence3D(const Sequence3DRequest& request);

} // namespace dic::sequence3d
