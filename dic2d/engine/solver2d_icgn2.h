// Local ICGN2D2 subset of OpenCorr for this demo.
//
// Adapted from OpenCorr, an open source C++ library for digital image
// correlation.
//
// Copyright (C) 2021-2025, Zhenyu Jiang <zhenyujiang@scut.edu.cn>
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one from http://mozilla.org/MPL/2.0/.

#pragma once

#include "algorithm/common/dic_cancellation.h"
#include "algorithm/common/dic_progress.h"
#include "algorithm_parallelism.h"
#include "solver2d_core.h"

namespace opencorr
{
    // 一个 POI 的参考侧 ICGN 缓存，可在目标窗口扩张时重复使用而无需重建雅可比和海森矩阵。
    // 缓存只读且不拥有图像；调用方必须保证其尺寸、参考坐标和子区半径与 POI 匹配。
    struct ICGN2D2ReferenceCache
    {
        Eigen::MatrixXf ref_zero_mean; // 零均值参考子区灰度，参与归一化残差计算。
        Matrix12f inv_hessian; // 逆海森矩阵，固定参考图时可跨候选目标重用。
        std::vector<float> sd_img; // 每个像素的 12 维最速下降图像展开数据。
        float ref_mean_norm = 0.f; // 参考子区零均值范数，ZNSSD 分母的参考侧常量。
        int radius_x = 0; // 缓存对应的水平子区半径。
        int radius_y = 0; // 缓存对应的垂直子区半径。
        int width = 0; // 缓存子区宽度。
        int height = 0; // 缓存子区高度。
    };

    // 一个工作线程私有的 ICGN 临时实例，容纳子区、误差图、海森矩阵和最速下降图像。
    class ICGN2D2_
    {
    public:
        std::unique_ptr<Subset2D> ref_subset; // 当前 POI 的参考子区。
        std::unique_ptr<Subset2D> tar_subset; // 当前迭代采样得到的目标子区。
        Eigen::MatrixXf error_img; // 参考与目标的零均值残差图。
        Matrix12f hessian; // 形函数参数的二阶近似矩阵。
        Matrix12f inv_hessian; // 可逆时供迭代增量求解使用的逆矩阵。
        float*** sd_img = nullptr; // 按像素组织的最速下降图像三维指针视图。

        // 按子区尺寸分配线程私有工作区及连续的最速下降图像。
        static std::unique_ptr<ICGN2D2_> allocate(int subset_radius_x, int subset_radius_y);
        // 释放工作区全部资源，并将 unique_ptr 置空。
        static void release(std::unique_ptr<ICGN2D2_>& instance);
        // 尺寸变化时重建工作区；尺寸不变则保留已有缓冲以便复用。
        static void update(std::unique_ptr<ICGN2D2_>& instance, int subset_radius_x, int subset_radius_y);
    };

    // 12 参数二阶逆组合高斯-牛顿求解器，负责将整数位移初值精化到子像素精度。
    class ICGN2D2 : public DIC
    {
    private:
        std::shared_ptr<Interpolation2D> tar_interp; // 目标图的子像素插值器。
        std::unique_ptr<Gradient2D4> ref_gradient; // 参考图梯度，用于构造最速下降图像。
        float conv_criterion = 0.f; // 参数增量收敛阈值。
        float stop_condition = 0.f; // 达到该迭代次数或条件后停止求解。
        dic::common::DicCancellationToken* cancellation_ = nullptr; // 可选协作式取消令牌。
        std::vector<std::unique_ptr<ICGN2D2_>> instance_pool; // 每工作线程一个临时实例，避免矩阵竞争。
        const int worker_count_ = internal::algorithmWorkerCount(); // 实例池和 OpenMP 并行度上限。

        // 返回线程 tid 专属工作实例，调用方不得跨线程共享其内部矩阵。
        std::unique_ptr<ICGN2D2_>& getInstance(int tid);
        bool isCancellationRequested() const;

    public:
        ICGN2D2(int subset_radius_x, int subset_radius_y, float conv_criterion, float stop_condition);
        ~ICGN2D2() override;

        // 注入迭代循环检查的取消令牌；传入空指针表示不启用取消。
        void setCancellationToken(dic::common::DicCancellationToken* cancellation);
        // 设置参数增量收敛阈值和最大迭代次数，下一次 compute 使用新配置。
        void setIteration(float conv_criterion, float stop_condition);
        // 从 POI 结果字段恢复该 POI 保存的迭代配置。
        void setIteration(POI2D* poi);
        void prepareRef(); // 预计算参考图梯度和参考侧不变量。
        void prepareTar(); // 预计算当前目标图的插值器。
        // 注入已准备好的目标插值器；target 必须与插值器内部图像保持一致。
        void setPreparedTarget(
            Image2D& target,
            std::shared_ptr<Interpolation2D> interpolator);
        // 以整数参考子区构建可跨候选搜索窗口复用的 ICGN 缓存。
        bool buildReferenceCache(POI2D* poi, ICGN2D2ReferenceCache& cache);
        bool buildReferenceCacheWithInterpolation(
            POI2D* poi,
            Interpolation2D& ref_interp,
            Interpolation2D& ref_gradient_x_interp,
            Interpolation2D& ref_gradient_y_interp,
            ICGN2D2ReferenceCache& cache);
        bool buildReferenceCacheFromSamples(
            POI2D* poi,
            const std::vector<float>& samples,
            ICGN2D2ReferenceCache& cache,
            const Matrix12f* inverseHessian = nullptr);
        // 按当前参考图和目标图完成梯度、插值器等前置准备。
        void prepare() override;
        // 对单个 POI 执行标准 ICGN；deformation.u/v 应包含整数搜索初值。
        void compute(POI2D* poi) override;
        // 使用调用方提供的参考缓存执行子像素精化，避免重复计算雅可比和逆海森矩阵。
        void computeWithReferenceCache(POI2D* poi, const ICGN2D2ReferenceCache& cache);
        // 逐个精化队列中的 POI；每个 OpenMP 线程使用独占临时实例。
        void compute(std::vector<POI2D>& poi_queue) override;
        // 以给定局部坐标偏移执行单点精化，适用于参考子区原点不在中心的调用方。
        void compute(POI2D* poi, Point2D& center_offset);
        // 批量偏移版本；两个队列长度必须相同且按索引对应。
        void compute(std::vector<POI2D>& poi_queue, std::vector<Point2D>& center_offset_queue);
    };
}
