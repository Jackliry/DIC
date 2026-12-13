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

#include "solver2d_icgn2.h"

#include <cmath>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace opencorr
{
    namespace
    {
        // 实例池按 OpenMP 线程编号索引；串行构建时统一使用槽位 0。
        int currentThreadId()
        {
#ifdef _OPENMP
            return omp_get_thread_num();
#else
            return 0;
#endif
        }

        // 仅在并行区外启动 OpenMP 团队，避免预处理和批处理发生嵌套并行。
        bool canStartOpenMpTeam()
        {
#ifdef _OPENMP
            return omp_in_parallel() == 0;
#else
            return true;
#endif
        }

        // 缓存中的敏感度图按像素行主序排列，每个像素连续存放 12 个形函数分量。
        float sdAt(const ICGN2D2ReferenceCache& cache, int r, int c, int k)
        {
            const std::size_t index =
                (static_cast<std::size_t>(r) * cache.width
                 + static_cast<std::size_t>(c)) * 12
                + static_cast<std::size_t>(k);
            return cache.sd_img[index];
        }

    }

    std::unique_ptr<ICGN2D2_> ICGN2D2_::allocate(int subset_radius_x, int subset_radius_y)
    {
        // 每个工作线程拥有独立子区、误差图和敏感度图，迭代过程无需同步。
        int subset_width = 2 * subset_radius_x + 1;
        int subset_height = 2 * subset_radius_y + 1;
        Point2D subset_center(0, 0);

        std::unique_ptr<ICGN2D2_> instance = std::make_unique<ICGN2D2_>();
        instance->ref_subset = std::make_unique<Subset2D>(subset_center, subset_radius_x, subset_radius_y);
        instance->tar_subset = std::make_unique<Subset2D>(subset_center, subset_radius_x, subset_radius_y);
        instance->error_img = Eigen::MatrixXf::Zero(subset_height, subset_width);
        instance->sd_img = new3D(subset_height, subset_width, 12);
        return instance;
    }

    void ICGN2D2_::release(std::unique_ptr<ICGN2D2_>& instance)
    {
        // sd_img 由 new3D 分配，必须配对 delete3D；其余资源由智能指针自动释放。
        if (!instance)
            return;

        if (instance->sd_img != nullptr)
            delete3D(instance->sd_img);

        instance->ref_subset.reset();
        instance->tar_subset.reset();
    }

    void ICGN2D2_::update(std::unique_ptr<ICGN2D2_>& instance, int subset_radius_x, int subset_radius_y)
    {
        // 自适应子区半径变化时先销毁旧工作缓冲，再以新几何尺寸重建。
        release(instance);

        int subset_width = 2 * subset_radius_x + 1;
        int subset_height = 2 * subset_radius_y + 1;
        Point2D subset_center(0, 0);

        instance->ref_subset = std::make_unique<Subset2D>(subset_center, subset_radius_x, subset_radius_y);
        instance->tar_subset = std::make_unique<Subset2D>(subset_center, subset_radius_x, subset_radius_y);
        instance->error_img.resize(subset_height, subset_width);
        instance->sd_img = new3D(subset_height, subset_width, 12);
    }

    std::unique_ptr<ICGN2D2_>& ICGN2D2::getInstance(int tid)
    {
        // 调用者必须在 worker_count_ 范围内执行，越界说明线程池配置与 OpenMP 不一致。
        if (tid >= static_cast<int>(instance_pool.size()))
            throw std::runtime_error("CPU thread ID over limit");

        return instance_pool[tid];
    }

    bool ICGN2D2::isCancellationRequested() const
    {
        return dic::common::isCancellationRequested(cancellation_);
    }

    ICGN2D2::ICGN2D2(int subset_radius_x, int subset_radius_y, float conv_criterion, float stop_condition)
    {
        // 构造时按算法工作线程数预分配实例池，防止单点求解期间分配大块临时矩阵。
        this->subset_radius_x = subset_radius_x;
        this->subset_radius_y = subset_radius_y;
        this->conv_criterion = conv_criterion;
        this->stop_condition = stop_condition;
        self_adaptive = false;

        instance_pool.resize(static_cast<std::size_t>(worker_count_));
#pragma omp parallel for if(canStartOpenMpTeam()) num_threads(worker_count_)
        for (int i = 0; i < worker_count_; i++)
            instance_pool[static_cast<std::size_t>(i)] = ICGN2D2_::allocate(subset_radius_x, subset_radius_y);
    }

    ICGN2D2::~ICGN2D2()
    {
        // 插值器和参考梯度先释放，再依次回收各线程专属的 3D 敏感度图。
        ref_gradient.reset();
        tar_interp.reset();

        for (auto& instance : instance_pool)
        {
            ICGN2D2_::release(instance);
            instance.reset();
        }
    }

    void ICGN2D2::setCancellationToken(
        dic::common::DicCancellationToken* cancellation)
    {
        cancellation_ = cancellation;
    }

    void ICGN2D2::setIteration(float conv_criterion, float stop_condition)
    {
        // conv_criterion 是加权参数增量范数阈值，stop_condition 是最大迭代次数。
        this->conv_criterion = conv_criterion;
        this->stop_condition = stop_condition;
    }

    void ICGN2D2::setIteration(POI2D* poi)
    {
        // 该重载从 POI 结果字段恢复调用方保存的迭代配置。
        conv_criterion = poi->result.convergence;
        stop_condition = poi->result.iteration;
    }

    void ICGN2D2::prepareRef()
    {
        // ICGN 固定参考侧雅可比，先用四阶差分预计算参考图的 x/y 梯度。
        ref_gradient = std::make_unique<Gradient2D4>(*ref_img);
        ref_gradient->getGradientX();
        ref_gradient->getGradientY();
    }

    void ICGN2D2::prepareTar()
    {
        // 迭代时目标子区坐标为亚像素，目标图像使用双三次 B 样条插值。
        tar_interp = std::make_shared<BicubicBspline>(*tar_img);
        tar_interp->prepare();
    }

    void ICGN2D2::setPreparedTarget(
        Image2D& target,
        std::shared_ptr<Interpolation2D> interpolator)
    {
        // 接受外部共享的目标插值器，使多个求解器复用同一次准备结果。
        tar_img = &target;
        tar_interp = std::move(interpolator);
    }

    void ICGN2D2::prepare()
    {
        // 参考梯度与目标插值器互不依赖，但两者都是标准 compute 路径的前置条件。
        prepareRef();
        prepareTar();
    }

    bool ICGN2D2::buildReferenceCacheWithInterpolation(
        POI2D* poi,
        Interpolation2D& ref_interp,
        Interpolation2D& ref_gradient_x_interp,
        Interpolation2D& ref_gradient_y_interp,
        ICGN2D2ReferenceCache& cache)
    {
        // 子像素 POI 通过三个插值器采样参考强度及梯度；边界预留 4x4 插值支持域。
        if (poi == nullptr || ref_img == nullptr || !ref_img->cv_mat.data)
            return false;

        const int subset_rx = subset_radius_x;
        const int subset_ry = subset_radius_y;
        if (poi->x - subset_rx < 1.f
            || poi->y - subset_ry < 1.f
            || poi->x + subset_rx >= ref_img->width - 2
            || poi->y + subset_ry >= ref_img->height - 2)
        {
            return false;
        }

        const int subset_width = 2 * subset_rx + 1;
        const int subset_height = 2 * subset_ry + 1;
        const int subset_area = subset_width * subset_height;

        // 先构造零均值参考强度，后续每轮迭代仅更新被形函数扭曲的目标子区。
        Eigen::MatrixXf ref_subset =
            Eigen::MatrixXf::Zero(subset_height, subset_width);

        Point2D sample;
        for (int r = 0; r < subset_height; ++r) {
            for (int c = 0; c < subset_width; ++c) {
                sample.x = poi->x + static_cast<float>(c - subset_rx);
                sample.y = poi->y + static_cast<float>(r - subset_ry);
                const float value = ref_interp.compute(sample);
                if (!std::isfinite(value) || value < 0.f)
                    return false;
                ref_subset(r, c) = value;
            }
        }

        const float ref_mean = ref_subset.mean();
        ref_subset.array() -= ref_mean;
        const float ref_mean_norm = std::sqrt(ref_subset.squaredNorm());
        if (!std::isfinite(ref_mean_norm) || ref_mean_norm <= 0.f) {
            return false;
        }

        // 缓存同时保存参考归一化结果、12 维敏感度图和其常量海森矩阵的逆。
        cache.radius_x = subset_rx;
        cache.radius_y = subset_ry;
        cache.width = subset_width;
        cache.height = subset_height;
        cache.ref_zero_mean = ref_subset;
        cache.ref_mean_norm = ref_mean_norm;
        cache.sd_img.assign(
            static_cast<std::size_t>(subset_area * 12),
            0.f);

        // ICGN 的雅可比仅依赖参考梯度与局部坐标，故雅可比、海森矩阵可跨迭代复用。
        Matrix12f hessian;
        hessian.setZero();
        for (int r = 0; r < subset_height; ++r) {
            for (int c = 0; c < subset_width; ++c) {
                const int x_local = c - subset_rx;
                const int y_local = r - subset_ry;
                sample.x = poi->x + static_cast<float>(x_local);
                sample.y = poi->y + static_cast<float>(y_local);

                    const float gx = ref_gradient_x_interp.compute(sample);
                    const float gy = ref_gradient_y_interp.compute(sample);
                    if (!std::isfinite(gx) || !std::isfinite(gy))
                    return false;

                const float xx_local = (x_local * x_local) * 0.5f;
                const float xy_local = static_cast<float>(x_local * y_local);
                const float yy_local = (y_local * y_local) * 0.5f;
                // 二次形函数的前六项由 gx 乘 [1,x,y,x^2/2,xy,y^2/2]，
                // 后六项以 gy 对应 v 分量，合起来构成每像素 12 维敏感度。
                const float sd[12] = {
                    gx,
                    gx * x_local,
                    gx * y_local,
                    gx * xx_local,
                    gx * xy_local,
                    gx * yy_local,
                    gy,
                    gy * x_local,
                    gy * y_local,
                    gy * xx_local,
                    gy * xy_local,
                    gy * yy_local};

                for (int k = 0; k < 12; ++k) {
                    cache.sd_img[
                        (static_cast<std::size_t>(r) * subset_width
                         + static_cast<std::size_t>(c)) * 12
                        + static_cast<std::size_t>(k)] = sd[k];
                }

                for (int i = 0; i < 12; ++i) {
                    for (int j = 0; j <= i; ++j) {
                        hessian(i, j) += sd[i] * sd[j];
                        hessian(j, i) = hessian(i, j);
                    }
                }
            }
        }

        // 缓存逆矩阵前检查有限性；奇异或病态子区会在此路径被拒绝。
        cache.inv_hessian = hessian.inverse();
        return cache.inv_hessian.allFinite();
    }

    bool ICGN2D2::buildReferenceCache(
        POI2D* poi,
        ICGN2D2ReferenceCache& cache)
    {
        // 整像素参考缓存直接从图像和预计算梯度裁取，不经过子像素插值。
        if (poi == nullptr || ref_img == nullptr || !ref_img->cv_mat.data
            || ref_gradient == nullptr)
        {
            return false;
        }

        const int subset_rx = subset_radius_x;
        const int subset_ry = subset_radius_y;
        if (poi->y - subset_ry < 0 || poi->x - subset_rx < 0
            || poi->y + subset_ry > ref_img->height - 1
            || poi->x + subset_rx > ref_img->width - 1)
        {
            return false;
        }

        const int subset_width = 2 * subset_rx + 1;
        const int subset_height = 2 * subset_ry + 1;
        const int subset_area = subset_width * subset_height;

        // 整窗去均值后写入缓存，避免迭代中重复处理参考强度。
        Subset2D ref_subset(static_cast<Point2D>(*poi), subset_rx, subset_ry);
        ref_subset.fill(ref_img);
        const float ref_mean_norm = ref_subset.zeroMeanNorm();
        if (!std::isfinite(ref_mean_norm) || ref_mean_norm <= 0.f) {
            return false;
        }

        cache.radius_x = subset_rx;
        cache.radius_y = subset_ry;
        cache.width = subset_width;
        cache.height = subset_height;
        cache.ref_zero_mean = ref_subset.eg_mat;
        cache.ref_mean_norm = ref_mean_norm;
        cache.sd_img.assign(static_cast<std::size_t>(subset_area * 12), 0.f);

        Matrix12f hessian;
        hessian.setZero();
        for (int r = 0; r < subset_height; ++r) {
            for (int c = 0; c < subset_width; ++c) {
                const int x_local = c - subset_rx;
                const int y_local = r - subset_ry;
                const float xx_local = (x_local * x_local) * 0.5f;
                    const float xy_local = static_cast<float>(x_local * y_local);
                    const float yy_local = (y_local * y_local) * 0.5f;
                    const int x_global = static_cast<int>(poi->x) + x_local;
                    const int y_global = static_cast<int>(poi->y) + y_local;
                    const float gx = ref_gradient->gradient_x(y_global, x_global);
                    const float gy = ref_gradient->gradient_y(y_global, x_global);
                    const float sd[12] = {
                        gx,
                        gx * x_local,
                        gx * y_local,
                        gx * xx_local,
                        gx * xy_local,
                        gx * yy_local,
                        gy,
                        gy * x_local,
                        gy * y_local,
                        gy * xx_local,
                        gy * xy_local,
                        gy * yy_local};

                    for (int k = 0; k < 12; ++k) {
                        cache.sd_img[
                            (static_cast<std::size_t>(r) * subset_width
                             + static_cast<std::size_t>(c)) * 12
                            + static_cast<std::size_t>(k)] = sd[k];
                    }

                    for (int i = 0; i < 12; ++i) {
                        for (int j = 0; j <= i; ++j) {
                            hessian(i, j) += sd[i] * sd[j];
                            hessian(j, i) = hessian(i, j);
                        }
                    }
            }
        }

        cache.inv_hessian = hessian.inverse();
        return cache.inv_hessian.allFinite();
    }

    bool ICGN2D2::buildReferenceCacheFromSamples(
        POI2D* poi,
        const std::vector<float>& samples,
        ICGN2D2ReferenceCache& cache,
        const Matrix12f* inverseHessian)
    {
        // 首帧路径传入已经采集好的参考样本，只补做零均值、梯度敏感度和逆海森计算。
        if (poi == nullptr || ref_gradient == nullptr)
            return false;

        const int subset_rx = subset_radius_x;
        const int subset_ry = subset_radius_y;
        const int subset_width = 2 * subset_rx + 1;
        const int subset_height = 2 * subset_ry + 1;
        const int subset_area = subset_width * subset_height;
        if (samples.size() != static_cast<std::size_t>(subset_area))
        {
            return false;
        }

        // 工作区可跨 POI 复用；尺寸不匹配时才调整参考矩阵。
        if (cache.ref_zero_mean.rows() != subset_height
            || cache.ref_zero_mean.cols() != subset_width) {
            cache.ref_zero_mean.resize(subset_height, subset_width);
        }
        for (int r = 0; r < subset_height; ++r) {
            for (int c = 0; c < subset_width; ++c) {
                const float sample = samples[
                    static_cast<std::size_t>(r * subset_width + c)];
                cache.ref_zero_mean(r, c) = sample;
            }
        }
        const float ref_mean = cache.ref_zero_mean.mean();
        cache.ref_zero_mean.array() -= ref_mean;
        const float ref_mean_norm = std::sqrt(cache.ref_zero_mean.squaredNorm());
        if (!std::isfinite(ref_mean_norm) || ref_mean_norm <= 0.f) {
            return false;
        }

        cache.radius_x = subset_rx;
        cache.radius_y = subset_ry;
        cache.width = subset_width;
        cache.height = subset_height;
        cache.ref_mean_norm = ref_mean_norm;
        cache.sd_img.resize(static_cast<std::size_t>(subset_area * 12));

        // 该分支的敏感度使用整像素参考梯度，数学形式与普通缓存构建完全一致。
        Matrix12f hessian;
        hessian.setZero();
        for (int r = 0; r < subset_height; ++r) {
                for (int c = 0; c < subset_width; ++c) {
                    const int x_local = c - subset_rx;
                    const int y_local = r - subset_ry;
                    const int x_global = static_cast<int>(poi->x) + x_local;
                    const int y_global = static_cast<int>(poi->y) + y_local;
                    const float gx = ref_gradient->gradient_x(y_global, x_global);
                    const float gy = ref_gradient->gradient_y(y_global, x_global);
                    const float xx = (x_local * x_local) * 0.5f;
                    const float xy = static_cast<float>(x_local * y_local);
                    const float yy = (y_local * y_local) * 0.5f;
                    const float sd[12] = {
                        gx, gx * x_local, gx * y_local, gx * xx, gx * xy, gx * yy,
                        gy, gy * x_local, gy * y_local, gy * xx, gy * xy, gy * yy};

                    for (int k = 0; k < 12; ++k) {
                        cache.sd_img[
                            (static_cast<std::size_t>(r) * subset_width
                             + static_cast<std::size_t>(c)) * 12
                            + static_cast<std::size_t>(k)] = sd[k];
                    }
                    if (!inverseHessian) {
                        for (int i = 0; i < 12; ++i) {
                            for (int j = 0; j <= i; ++j)
                                hessian(i, j) += sd[i] * sd[j];
                        }
                    }
            }
        }
        if (inverseHessian) {
            cache.inv_hessian = *inverseHessian;
            return true;
        }
        for (int i = 0; i < 12; ++i) {
            for (int j = 0; j < i; ++j)
                hessian(j, i) = hessian(i, j);
        }
        cache.inv_hessian = hessian.inverse();
        return cache.inv_hessian.allFinite();
    }

    void ICGN2D2::compute(POI2D* poi)
    {
        // 标准路径按当前 POI 构造参考缓存；缓存路径在 computeWithReferenceCache 中避免该工作。
        if (poi == nullptr || isCancellationRequested())
            return;

        std::unique_ptr<ICGN2D2_>& icgn = getInstance(currentThreadId());
        int subset_rx = subset_radius_x;
        int subset_ry = subset_radius_y;

        // 自适应模式以 POI 保存的子区半径重建本线程工作区。
        if (self_adaptive)
        {
            ICGN2D2_::update(icgn, static_cast<int>(poi->subset_radius.x), static_cast<int>(poi->subset_radius.y));
            subset_rx = static_cast<int>(poi->subset_radius.x);
            subset_ry = static_cast<int>(poi->subset_radius.y);
        }

        // 拒绝参考子区越界、初值位移异常、负质量或 NaN；-3 表示输入不适合进入 ICGN。
        if (poi->y - subset_ry < 0 || poi->x - subset_rx < 0
            || poi->y + subset_ry > ref_img->height - 1 || poi->x + subset_rx > ref_img->width - 1
            || std::fabs(poi->deformation.u) >= ref_img->width || std::fabs(poi->deformation.v) >= ref_img->height
            || poi->result.zncc < 0 || std::isnan(poi->deformation.u) || std::isnan(poi->deformation.v))
        {
            poi->result.zncc = poi->result.zncc >= 0 ? -3.f : poi->result.zncc;
            return;
        }

        int subset_width = 2 * subset_rx + 1;
        int subset_height = 2 * subset_ry + 1;

        // 标准路径将参考子区去均值并在此 POI 上一次性构建雅可比和逆海森矩阵。
        icgn->ref_subset->center = static_cast<Point2D>(*poi);
        icgn->ref_subset->fill(ref_img);
        const float ref_mean_norm = icgn->ref_subset->zeroMeanNorm();
        if (!std::isfinite(ref_mean_norm) || ref_mean_norm <= 0.f) {
            poi->result.zncc = -5.f;
            return;
        }

        // 每个 sd 图像分量对应二次位移模型的一个参数，海森矩阵是其内积和。
        icgn->hessian.setZero();
        for (int r = 0; r < subset_height; r++)
            {
                for (int c = 0; c < subset_width; c++)
                {
                    int x_local = c - subset_rx;
                    int y_local = r - subset_ry;
                    float xx_local = (x_local * x_local) * 0.5f;
                    float xy_local = static_cast<float>(x_local * y_local);
                    float yy_local = (y_local * y_local) * 0.5f;
                    int x_global = static_cast<int>(poi->x) + x_local;
                    int y_global = static_cast<int>(poi->y) + y_local;
                    float ref_gradient_x = ref_gradient->gradient_x(y_global, x_global);
                    float ref_gradient_y = ref_gradient->gradient_y(y_global, x_global);

                    icgn->sd_img[r][c][0] = ref_gradient_x;
                    icgn->sd_img[r][c][1] = ref_gradient_x * x_local;
                    icgn->sd_img[r][c][2] = ref_gradient_x * y_local;
                    icgn->sd_img[r][c][3] = ref_gradient_x * xx_local;
                    icgn->sd_img[r][c][4] = ref_gradient_x * xy_local;
                    icgn->sd_img[r][c][5] = ref_gradient_x * yy_local;
                    icgn->sd_img[r][c][6] = ref_gradient_y;
                    icgn->sd_img[r][c][7] = ref_gradient_y * x_local;
                    icgn->sd_img[r][c][8] = ref_gradient_y * y_local;
                    icgn->sd_img[r][c][9] = ref_gradient_y * xx_local;
                    icgn->sd_img[r][c][10] = ref_gradient_y * xy_local;
                    icgn->sd_img[r][c][11] = ref_gradient_y * yy_local;

                    for (int i = 0; i < 12; i++)
                    {
                        for (int j = 0; j < i + 1; j++)
                        {
                            icgn->hessian(i, j) += icgn->sd_img[r][c][i] * icgn->sd_img[r][c][j];
                            icgn->hessian(j, i) = icgn->hessian(i, j);
                        }
                    }
            }
        }

        // 在整个 ICGN 迭代中，固定参考侧使该逆海森矩阵保持不变。
        icgn->inv_hessian = icgn->hessian.inverse();
        icgn->tar_subset->center = static_cast<Point2D>(*poi);

        Deformation2D1 p_initial(poi->deformation.u, poi->deformation.ux, poi->deformation.uy,
                                 poi->deformation.v, poi->deformation.vx, poi->deformation.vy);

        int iteration_counter = 0;
        Deformation2D2 p_current;
        Deformation2D2 p_increment;
        p_current.setDeformation(p_initial);
        float dp_norm_max = 0.f;
        float znssd = 0.f;
        Point2D local_coor;
        Point2D warped_coor;
        Point2D global_coor;

        // 逆组合 Gauss-Newton：采样当前扭曲目标、计算零均值残差、解参数增量并逆组合形函数。
        do
        {
            iteration_counter++;
            for (int r = 0; r < subset_height; r++)
            {
                for (int c = 0; c < subset_width; c++)
                {
                    int x_local = c - subset_rx;
                    int y_local = r - subset_ry;
                    local_coor.x = static_cast<float>(x_local);
                    local_coor.y = static_cast<float>(y_local);
                    warped_coor = p_current.warp(local_coor);
                    global_coor = icgn->tar_subset->center + warped_coor;
                    icgn->tar_subset->eg_mat(r, c) = tar_interp->compute(global_coor);
                }
            }

            // 目标强度同样去均值，并按参考范数缩放以消除亮度偏置与对比度比例。
            const float tar_mean_norm = icgn->tar_subset->zeroMeanNorm();
            if (!std::isfinite(tar_mean_norm) || tar_mean_norm <= 0.f) {
                poi->result.zncc = -5.f;
                return;
            }
            icgn->error_img = icgn->tar_subset->eg_mat * (ref_mean_norm / tar_mean_norm) - icgn->ref_subset->eg_mat;
            znssd = icgn->error_img.squaredNorm() / (ref_mean_norm * ref_mean_norm);

            // sd^T * error 是 12 维正规方程右端，左端逆矩阵已在参考侧预计算。
            float numerator[12] = { 0.f };
            for (int r = 0; r < subset_height; r++)
            {
                for (int c = 0; c < subset_width; c++)
                {
                    for (int i = 0; i < 12; i++)
                        numerator[i] += icgn->sd_img[r][c][i] * icgn->error_img(r, c);
                }
            }

            float dp[12] = { 0.f };
            for (int i = 0; i < 12; i++)
            {
                for (int j = 0; j < 12; j++)
                    dp[i] += icgn->inv_hessian(i, j) * numerator[j];
            }
            p_increment.setDeformation(dp);

            // 逆组合更新保证增量定义在固定参考坐标系中，而非随当前变形漂移。
            p_current.warp_matrix = p_current.warp_matrix * p_increment.warp_matrix.inverse();
            p_current.setDeformation();

            int subset_rx2 = subset_rx * subset_rx;
            int subset_ry2 = subset_ry * subset_ry;
            int subset_radius_xy2 = subset_rx2 * subset_ry2;
            float subset_rx4 = subset_rx2 * subset_rx2 * 0.25f;
            float subset_ry4 = subset_ry2 * subset_ry2 * 0.25f;

            // 以子区尺度加权一阶、二阶项，得到可比较的位移场最大量级收敛指标。
            dp_norm_max = p_increment.u * p_increment.u
                + p_increment.ux * p_increment.ux * subset_rx2
                + p_increment.uy * p_increment.uy * subset_ry2
                + p_increment.uxx * p_increment.uxx * subset_rx4
                + p_increment.uyy * p_increment.uyy * subset_ry4
                + p_increment.uxy * p_increment.uxy * subset_radius_xy2
                + p_increment.v * p_increment.v
                + p_increment.vx * p_increment.vx * subset_rx2
                + p_increment.vy * p_increment.vy * subset_ry2
                + p_increment.vxx * p_increment.vxx * subset_rx4
                + p_increment.vyy * p_increment.vyy * subset_ry4
                + p_increment.vxy * p_increment.vxy * subset_radius_xy2;
            dp_norm_max = std::sqrt(dp_norm_max);
        // 达到最大轮次、加权增量低于阈值或收到取消请求时终止。
        } while (iteration_counter < stop_condition
                 && dp_norm_max >= conv_criterion
                 && !isCancellationRequested());

        poi->deformation.u = p_current.u;
        poi->deformation.ux = p_current.ux;
        poi->deformation.uy = p_current.uy;
        poi->deformation.uxx = p_current.uxx;
        poi->deformation.uxy = p_current.uxy;
        poi->deformation.uyy = p_current.uyy;
        poi->deformation.v = p_current.v;
        poi->deformation.vx = p_current.vx;
        poi->deformation.vy = p_current.vy;
        poi->deformation.vxx = p_current.vxx;
        poi->deformation.vxy = p_current.vxy;
        poi->deformation.vyy = p_current.vyy;

        poi->result.u0 = p_initial.u;
        poi->result.v0 = p_initial.v;
        poi->result.zncc = 0.5f * (2.f - znssd);
        poi->result.iteration = static_cast<float>(iteration_counter);
        poi->result.convergence = dp_norm_max;
        poi->subset_radius.x = static_cast<float>(subset_rx);
        poi->subset_radius.y = static_cast<float>(subset_ry);

        // 数值传播出 NaN 时回退平移初值并用 -5 明确标记数值失败。
        if (std::isnan(poi->result.zncc) || std::isnan(poi->deformation.u) || std::isnan(poi->deformation.v))
        {
            poi->deformation.u = poi->result.u0;
            poi->deformation.v = poi->result.v0;
            poi->result.zncc = -5.f;
        }
    }

    void ICGN2D2::computeWithReferenceCache(
        POI2D* poi,
        const ICGN2D2ReferenceCache& cache)
    {
        // 此路径直接消费预构建的参考强度、敏感度图和逆海森，适合首帧和子像素参考复用。
        if (poi == nullptr)
            return;
        if (isCancellationRequested())
            return;

        std::unique_ptr<ICGN2D2_>& icgn = getInstance(currentThreadId());
        const int subset_rx = cache.radius_x;
        const int subset_ry = cache.radius_y;
        const int subset_width = cache.width;
        const int subset_height = cache.height;

        // 除常规初值检查外，严格验证缓存维度、范数和逆海森均可用。
        if (tar_interp == nullptr || tar_img == nullptr
            || subset_width <= 0 || subset_height <= 0
            || cache.ref_zero_mean.rows() != subset_height
            || cache.ref_zero_mean.cols() != subset_width
            || static_cast<int>(cache.sd_img.size()) != subset_width * subset_height * 12
            || !cache.inv_hessian.allFinite()
            || std::fabs(poi->deformation.u) >= tar_img->width
            || std::fabs(poi->deformation.v) >= tar_img->height
            || poi->result.zncc < 0
            || std::isnan(poi->deformation.u)
            || std::isnan(poi->deformation.v))
        {
            poi->result.zncc = poi->result.zncc >= 0 ? -3.f : poi->result.zncc;
            return;
        }
        if (!std::isfinite(cache.ref_mean_norm)
            || cache.ref_mean_norm <= 0.f)
        {
            poi->result.zncc = -5.f;
            return;
        }

        // 缓存几何变化时只重建该线程的目标工作区，参考缓存本身不被改写。
        if (icgn->tar_subset->radius_x != subset_rx
            || icgn->tar_subset->radius_y != subset_ry)
        {
            ICGN2D2_::update(icgn, subset_rx, subset_ry);
        }

        icgn->tar_subset->center = static_cast<Point2D>(*poi);
        // 将常量逆海森复制到线程局部实例，以下迭代只访问缓存而不重算参考侧量。
        icgn->inv_hessian = cache.inv_hessian;

        Deformation2D1 p_initial(
            poi->deformation.u,
            poi->deformation.ux,
            poi->deformation.uy,
            poi->deformation.v,
            poi->deformation.vx,
            poi->deformation.vy);

        int iteration_counter = 0;
        Deformation2D2 p_current;
        Deformation2D2 p_increment;
        p_current.setDeformation(p_initial);
        float dp_norm_max = 0.f;
        float znssd = 0.f;
        Point2D local_coor;
        Point2D warped_coor;
        Point2D global_coor;

        // 迭代步骤与标准路径相同，区别仅在于敏感度图和参考零均值均从 cache 读取。
        do {
            ++iteration_counter;

            for (int r = 0; r < subset_height; ++r) {
                for (int c = 0; c < subset_width; ++c) {
                    const int x_local = c - subset_rx;
                    const int y_local = r - subset_ry;
                    local_coor.x = static_cast<float>(x_local);
                    local_coor.y = static_cast<float>(y_local);
                    warped_coor = p_current.warp(local_coor);
                    global_coor = icgn->tar_subset->center + warped_coor;
                    icgn->tar_subset->eg_mat(r, c) =
                        tar_interp->compute(global_coor);
                }
            }

            // 退化目标无法归一化时以 -5 返回。
            const float tar_mean_norm = icgn->tar_subset->zeroMeanNorm();
            if (!std::isfinite(tar_mean_norm) || tar_mean_norm <= 0.f) {
                poi->result.zncc = -5.f;
                return;
            }

            icgn->error_img =
                icgn->tar_subset->eg_mat
                    * (cache.ref_mean_norm / tar_mean_norm)
                - cache.ref_zero_mean;
            znssd = icgn->error_img.squaredNorm()
                / (cache.ref_mean_norm * cache.ref_mean_norm);

            // 按缓存扁平索引取敏感度，累计正规方程右端。
            float numerator[12] = {0.f};
            for (int r = 0; r < subset_height; ++r) {
                for (int c = 0; c < subset_width; ++c) {
                    for (int i = 0; i < 12; ++i) {
                        numerator[i] += sdAt(cache, r, c, i)
                            * icgn->error_img(r, c);
                    }
                }
            }

            float dp[12] = {0.f};
            for (int i = 0; i < 12; ++i) {
                for (int j = 0; j < 12; ++j)
                    dp[i] += cache.inv_hessian(i, j) * numerator[j];
            }
            p_increment.setDeformation(dp);

            // 对当前二次形函数进行逆组合，保持 ICGN 的固定参考雅可比假设。
            p_current.warp_matrix =
                p_current.warp_matrix * p_increment.warp_matrix.inverse();
            p_current.setDeformation();

            const int subset_rx2 = subset_rx * subset_rx;
            const int subset_ry2 = subset_ry * subset_ry;
            const int subset_radius_xy2 = subset_rx2 * subset_ry2;
            const float subset_rx4 = subset_rx2 * subset_rx2 * 0.25f;
            const float subset_ry4 = subset_ry2 * subset_ry2 * 0.25f;

            // 与标准路径相同的尺度加权增量范数决定收敛。
            dp_norm_max = p_increment.u * p_increment.u
                + p_increment.ux * p_increment.ux * subset_rx2
                + p_increment.uy * p_increment.uy * subset_ry2
                + p_increment.uxx * p_increment.uxx * subset_rx4
                + p_increment.uyy * p_increment.uyy * subset_ry4
                + p_increment.uxy * p_increment.uxy * subset_radius_xy2
                + p_increment.v * p_increment.v
                + p_increment.vx * p_increment.vx * subset_rx2
                + p_increment.vy * p_increment.vy * subset_ry2
                + p_increment.vxx * p_increment.vxx * subset_rx4
                + p_increment.vyy * p_increment.vyy * subset_ry4
                + p_increment.vxy * p_increment.vxy * subset_radius_xy2;
            dp_norm_max = std::sqrt(dp_norm_max);

        // 迭代次数、收敛阈值和取消令牌共同构成退出条件。
        } while (iteration_counter < stop_condition
                 && dp_norm_max >= conv_criterion
                 && !isCancellationRequested());

        poi->deformation.u = p_current.u;
        poi->deformation.ux = p_current.ux;
        poi->deformation.uy = p_current.uy;
        poi->deformation.uxx = p_current.uxx;
        poi->deformation.uxy = p_current.uxy;
        poi->deformation.uyy = p_current.uyy;
        poi->deformation.v = p_current.v;
        poi->deformation.vx = p_current.vx;
        poi->deformation.vy = p_current.vy;
        poi->deformation.vxx = p_current.vxx;
        poi->deformation.vxy = p_current.vxy;
        poi->deformation.vyy = p_current.vyy;
        poi->result.u0 = p_initial.u;
        poi->result.v0 = p_initial.v;
        poi->result.zncc = 0.5f * (2.f - znssd);
        poi->result.iteration = static_cast<float>(iteration_counter);
        poi->result.convergence = dp_norm_max;
        poi->subset_radius.x = static_cast<float>(subset_rx);
        poi->subset_radius.y = static_cast<float>(subset_ry);

        // 将 NaN 结果退回到整数阶段提供的平移初值，并显式报告数值失败。
        if (std::isnan(poi->result.zncc)
            || std::isnan(poi->deformation.u)
            || std::isnan(poi->deformation.v))
        {
            poi->deformation.u = poi->result.u0;
            poi->deformation.v = poi->result.v0;
            poi->result.zncc = -5.f;
        }
    }

    void ICGN2D2::compute(std::vector<POI2D>& poi_queue)
    {
        // 队列元素相互独立；每个 OpenMP 线程从实例池取得专属计算缓冲。
        auto queue_length = poi_queue.size();
#pragma omp parallel for if(canStartOpenMpTeam()) num_threads(worker_count_)
        for (int i = 0; i < static_cast<int>(queue_length); i++) {
            if (isCancellationRequested())
                continue;
            compute(&poi_queue[static_cast<std::size_t>(i)]);
        }
    }

    void ICGN2D2::compute(POI2D* poi, Point2D& center_offset)
    {
        // 偏移版本将二次基原点移至 center_offset，适用于局部坐标不是子区中心的调用方。
        if (poi == nullptr || isCancellationRequested())
            return;

        std::unique_ptr<ICGN2D2_>& icgn = getInstance(currentThreadId());
        int subset_rx = subset_radius_x;
        int subset_ry = subset_radius_y;

        if (self_adaptive)
        {
            ICGN2D2_::update(icgn, static_cast<int>(poi->subset_radius.x), static_cast<int>(poi->subset_radius.y));
            subset_rx = static_cast<int>(poi->subset_radius.x);
            subset_ry = static_cast<int>(poi->subset_radius.y);
        }

        // 保持与标准路径一致的输入有效性约束和 -3 失败语义。
        if (poi->y - subset_ry < 0 || poi->x - subset_rx < 0
            || poi->y + subset_ry > ref_img->height - 1 || poi->x + subset_rx > ref_img->width - 1
            || std::fabs(poi->deformation.u) >= ref_img->width || std::fabs(poi->deformation.v) >= ref_img->height
            || poi->result.zncc < 0 || std::isnan(poi->deformation.u) || std::isnan(poi->deformation.v))
        {
            poi->result.zncc = poi->result.zncc >= 0 ? -3.f : poi->result.zncc;
            return;
        }

        int subset_width = 2 * subset_rx + 1;
        int subset_height = 2 * subset_ry + 1;

        icgn->ref_subset->center = static_cast<Point2D>(*poi);
        icgn->ref_subset->fill(ref_img);
        const float ref_mean_norm = icgn->ref_subset->zeroMeanNorm();
        if (!std::isfinite(ref_mean_norm) || ref_mean_norm <= 0.f) {
            poi->result.zncc = -5.f;
            return;
        }

        // 敏感度使用减去 center_offset 的局部坐标，因此需为该偏移重新构建海森矩阵。
        icgn->hessian.setZero();
        for (int r = 0; r < subset_height; r++)
            {
                for (int c = 0; c < subset_width; c++)
                {
                    int x_local_int = c - subset_rx;
                    int y_local_int = r - subset_ry;
                    int x_global = static_cast<int>(poi->x) + x_local_int;
                    int y_global = static_cast<int>(poi->y) + y_local_int;
                    float ref_gradient_x = ref_gradient->gradient_x(y_global, x_global);
                    float ref_gradient_y = ref_gradient->gradient_y(y_global, x_global);
                    float x_local = x_local_int - center_offset.x;
                    float y_local = y_local_int - center_offset.y;
                    float xx_local = (x_local * x_local) * 0.5f;
                    float xy_local = x_local * y_local;
                    float yy_local = (y_local * y_local) * 0.5f;

                    icgn->sd_img[r][c][0] = ref_gradient_x;
                    icgn->sd_img[r][c][1] = ref_gradient_x * x_local;
                    icgn->sd_img[r][c][2] = ref_gradient_x * y_local;
                    icgn->sd_img[r][c][3] = ref_gradient_x * xx_local;
                    icgn->sd_img[r][c][4] = ref_gradient_x * xy_local;
                    icgn->sd_img[r][c][5] = ref_gradient_x * yy_local;
                    icgn->sd_img[r][c][6] = ref_gradient_y;
                    icgn->sd_img[r][c][7] = ref_gradient_y * x_local;
                    icgn->sd_img[r][c][8] = ref_gradient_y * y_local;
                    icgn->sd_img[r][c][9] = ref_gradient_y * xx_local;
                    icgn->sd_img[r][c][10] = ref_gradient_y * xy_local;
                    icgn->sd_img[r][c][11] = ref_gradient_y * yy_local;

                    for (int i = 0; i < 12; i++)
                    {
                        for (int j = 0; j < i + 1; j++)
                        {
                            icgn->hessian(i, j) += icgn->sd_img[r][c][i] * icgn->sd_img[r][c][j];
                            icgn->hessian(j, i) = icgn->hessian(i, j);
                        }
                    }
            }
        }

        icgn->inv_hessian = icgn->hessian.inverse();
        icgn->tar_subset->center.x = poi->x + center_offset.x;
        icgn->tar_subset->center.y = poi->y + center_offset.y;

        Deformation2D1 p_initial(poi->deformation.u, poi->deformation.ux, poi->deformation.uy,
                                 poi->deformation.v, poi->deformation.vx, poi->deformation.vy);
        int iteration_counter = 0;
        Deformation2D2 p_current;
        Deformation2D2 p_increment;
        p_current.setDeformation(p_initial);
        float dp_norm_max = 0.f;
        float znssd = 0.f;
        Point2D local_coor;
        Point2D warped_coor;
        Point2D global_coor;

        // 目标子区中心也加上偏移，后续逆组合迭代与标准路径一致。
        do
        {
            iteration_counter++;
            for (int r = 0; r < subset_height; r++)
            {
                for (int c = 0; c < subset_width; c++)
                {
                    int x_local = c - subset_rx;
                    int y_local = r - subset_ry;
                    local_coor.x = x_local - center_offset.x;
                    local_coor.y = y_local - center_offset.y;
                    warped_coor = p_current.warp(local_coor);
                    global_coor = icgn->tar_subset->center + warped_coor;
                    icgn->tar_subset->eg_mat(r, c) = tar_interp->compute(global_coor);
                }
            }

            const float tar_mean_norm = icgn->tar_subset->zeroMeanNorm();
            if (!std::isfinite(tar_mean_norm) || tar_mean_norm <= 0.f) {
                poi->result.zncc = -5.f;
                return;
            }
            icgn->error_img = icgn->tar_subset->eg_mat * (ref_mean_norm / tar_mean_norm) - icgn->ref_subset->eg_mat;
            znssd = icgn->error_img.squaredNorm() / (ref_mean_norm * ref_mean_norm);

            float numerator[12] = { 0.f };
            for (int r = 0; r < subset_height; r++)
            {
                for (int c = 0; c < subset_width; c++)
                {
                    for (int i = 0; i < 12; i++)
                        numerator[i] += icgn->sd_img[r][c][i] * icgn->error_img(r, c);
                }
            }

            float dp[12] = { 0.f };
            for (int i = 0; i < 12; i++)
            {
                for (int j = 0; j < 12; j++)
                    dp[i] += icgn->inv_hessian(i, j) * numerator[j];
            }
            p_increment.setDeformation(dp);

            p_current.warp_matrix = p_current.warp_matrix * p_increment.warp_matrix.inverse();
            p_current.setDeformation();

            int subset_rx2 = subset_rx * subset_rx;
            int subset_ry2 = subset_ry * subset_ry;
            int subset_radius_xy2 = subset_rx2 * subset_ry2;
            float subset_rx4 = subset_rx2 * subset_rx2 * 0.25f;
            float subset_ry4 = subset_ry2 * subset_ry2 * 0.25f;

            dp_norm_max = p_increment.u * p_increment.u
                + p_increment.ux * p_increment.ux * subset_rx2
                + p_increment.uy * p_increment.uy * subset_ry2
                + p_increment.uxx * p_increment.uxx * subset_rx4
                + p_increment.uyy * p_increment.uyy * subset_ry4
                + p_increment.uxy * p_increment.uxy * subset_radius_xy2
                + p_increment.v * p_increment.v
                + p_increment.vx * p_increment.vx * subset_rx2
                + p_increment.vy * p_increment.vy * subset_ry2
                + p_increment.vxx * p_increment.vxx * subset_rx4
                + p_increment.vyy * p_increment.vyy * subset_ry4
                + p_increment.vxy * p_increment.vxy * subset_radius_xy2;
            dp_norm_max = std::sqrt(dp_norm_max);
        // 同一加权增量范数控制收敛，取消请求优先终止批处理中的剩余工作。
        } while (iteration_counter < stop_condition
                 && dp_norm_max >= conv_criterion
                 && !isCancellationRequested());

        poi->deformation.u = p_current.u;
        poi->deformation.ux = p_current.ux;
        poi->deformation.uy = p_current.uy;
        poi->deformation.uxx = p_current.uxx;
        poi->deformation.uxy = p_current.uxy;
        poi->deformation.uyy = p_current.uyy;
        poi->deformation.v = p_current.v;
        poi->deformation.vx = p_current.vx;
        poi->deformation.vy = p_current.vy;
        poi->deformation.vxx = p_current.vxx;
        poi->deformation.vxy = p_current.vxy;
        poi->deformation.vyy = p_current.vyy;
        poi->result.u0 = p_initial.u;
        poi->result.v0 = p_initial.v;
        poi->result.zncc = 0.5f * (2.f - znssd);
        poi->result.iteration = static_cast<float>(iteration_counter);
        poi->result.convergence = dp_norm_max;
        poi->subset_radius.x = static_cast<float>(subset_rx);
        poi->subset_radius.y = static_cast<float>(subset_ry);

        if (std::isnan(poi->result.zncc) || std::isnan(poi->deformation.u) || std::isnan(poi->deformation.v))
        {
            poi->deformation.u = poi->result.u0;
            poi->deformation.v = poi->result.v0;
            poi->result.zncc = -5.f;
        }
    }

    void ICGN2D2::compute(std::vector<POI2D>& poi_queue, std::vector<Point2D>& center_offset_queue)
    {
        // 每个 POI 使用索引对应的坐标原点偏移；调用方须保证两个队列长度匹配。
        auto queue_length = poi_queue.size();
#pragma omp parallel for if(canStartOpenMpTeam()) num_threads(worker_count_)
        for (int i = 0; i < static_cast<int>(queue_length); i++) {
            if (isCancellationRequested())
                continue;
            compute(&poi_queue[static_cast<std::size_t>(i)], center_offset_queue[static_cast<std::size_t>(i)]);
        }
    }
}
