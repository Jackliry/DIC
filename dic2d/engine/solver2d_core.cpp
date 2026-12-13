// Local 2D subset of OpenCorr for this demo.
//
// Adapted from OpenCorr, an open source C++ library for digital image
// correlation.
//
// Copyright (C) 2021-2025, Zhenyu Jiang <zhenyujiang@scut.edu.cn>
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one from http://mozilla.org/MPL/2.0/.

#include "solver2d_core.h"

#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

// 核心二维数据类型、插值器与基础算法实现。
namespace opencorr
{
    namespace
    {
        // 仅在当前调用不处于 OpenMP 并行区时启动新的团队，避免嵌套并行产生额外线程。
        bool canStartOpenMpTeam()
        {
#ifdef _OPENMP
            return omp_in_parallel() == 0;
#else
            return true;
#endif
        }

        // Catmull-Rom 一维三次插值核；二维插值先沿 x 方向计算四行，再沿 y 合成。
        float catmullRomInterpolate(float p0, float p1, float p2, float p3, float t)
        {
            return p1
                + 0.5f * t * (p2 - p0
                + t * (2.f * p0 - 5.f * p1 + 4.f * p2 - p3
                + t * (3.f * (p1 - p2) + p3 - p0)));
        }
    } // namespace

    Point2D::Point2D(float x, float y)
        : x(x), y(y)
    {
    }

    Point2D::Point2D(int x, int y)
        : x(static_cast<float>(x)), y(static_cast<float>(y))
    {
    }

    float Point2D::vectorNorm() const
    {
        // 欧氏范数用于几何距离，不改变坐标本身。
        return std::sqrt(x * x + y * y);
    }

    Point2D operator+(Point2D point, Point2D offset)
    {
        return Point2D(point.x + offset.x, point.y + offset.y);
    }

    Point2D operator-(Point2D point, Point2D offset)
    {
        return Point2D(point.x - offset.x, point.y - offset.y);
    }

    Point2D operator*(float factor, Point2D point)
    {
        return Point2D(factor * point.x, factor * point.y);
    }

    Point2D operator*(Point2D point, float factor)
    {
        return factor * point;
    }

    float operator*(Point2D point1, Point2D point2)
    {
        return point1.x * point2.x + point1.y * point2.y;
    }

    Point2D operator/(Point2D point, float factor)
    {
        return Point2D(point.x / factor, point.y / factor);
    }

    float operator/(Point2D point1, Point2D point2)
    {
        return point1.x * point2.y - point1.y * point2.x;
    }

    Image2D::Image2D(int width, int height)
        : Image2D(width, height, true, true)
    {
        // 默认构造同时建立 8 位灰度矩阵和同尺寸 Eigen 浮点矩阵，便于后续梯度/插值。
    }

    Image2D::Image2D(int width, int height,
                     bool initialize_pixels, bool initialize_eigen)
    {
        // 尺寸只记录元数据；调用方通过两个布尔参数决定是否分配对应像素存储。
        if (initialize_pixels)
            cv_mat = cv::Mat::zeros(height, width, CV_8UC1);
        if (initialize_eigen)
            eg_mat = Eigen::MatrixXf::Zero(height, width);
        this->width = width;
        this->height = height;
        size = static_cast<unsigned int>(height * width);
    }

    Image2D::Image2D(std::string file_path)
    {
        load(std::move(file_path));
    }

    void Image2D::load(std::string file_path)
    {
        // 读取灰度图后同步 OpenCV/Eigen 两种视图；文件不存在或不是有效图像时立即抛异常。
        cv_mat = cv::imread(file_path, cv::IMREAD_GRAYSCALE);
        if (!cv_mat.data)
            throw std::runtime_error("Fail to load file: " + file_path);

        this->file_path = std::move(file_path);
        width = cv_mat.cols;
        height = cv_mat.rows;
        size = static_cast<unsigned int>(height * width);
        eg_mat.resize(height, width);
        cv::cv2eigen(cv_mat, eg_mat);
    }

    Deformation2D1::Deformation2D1()
    {
        setWarp();
    }

    Deformation2D1::Deformation2D1(float u, float ux, float uy, float v, float vx, float vy)
        : u(u), ux(ux), uy(uy), v(v), vx(vx), vy(vy)
    {
        setWarp();
    }

    void Deformation2D1::setWarp()
    {
        // 一阶形函数写成齐次 3x3 仿射矩阵，平移项位于最后一列。
        warp_matrix(0, 0) = 1.f + ux;
        warp_matrix(0, 1) = uy;
        warp_matrix(0, 2) = u;
        warp_matrix(1, 0) = vx;
        warp_matrix(1, 1) = 1.f + vy;
        warp_matrix(1, 2) = v;
        warp_matrix(2, 0) = 0.f;
        warp_matrix(2, 1) = 0.f;
        warp_matrix(2, 2) = 1.f;
    }

    Deformation2D2::Deformation2D2()
    {
        setWarp();
    }

    Deformation2D2::Deformation2D2(float p[12])
    {
        setDeformation(p);
    }

    void Deformation2D2::setDeformation()
    {
        // 从二次齐次组合矩阵的线性行恢复 12 个物理形函数参数。
        u = warp_matrix(3, 5);
        ux = warp_matrix(3, 3) - 1.f;
        uy = warp_matrix(3, 4);
        uxx = warp_matrix(3, 0) * 2.f;
        uxy = warp_matrix(3, 1);
        uyy = warp_matrix(3, 2) * 2.f;

        v = warp_matrix(4, 5);
        vx = warp_matrix(4, 3);
        vy = warp_matrix(4, 4) - 1.f;
        vxx = warp_matrix(4, 0) * 2.f;
        vxy = warp_matrix(4, 1);
        vyy = warp_matrix(4, 2) * 2.f;
    }

    void Deformation2D2::setDeformation(float p[12])
    {
        // 参数顺序为 u 的常数、一阶、二阶项，随后为 v 的对应六项。
        u = p[0];
        ux = p[1];
        uy = p[2];
        uxx = p[3];
        uxy = p[4];
        uyy = p[5];
        v = p[6];
        vx = p[7];
        vy = p[8];
        vxx = p[9];
        vxy = p[10];
        vyy = p[11];
        setWarp();
    }

    void Deformation2D2::setDeformation(Deformation2D1& another_deformation)
    {
        // 由仿射初值升阶时，二阶项置零而保留平移和一阶梯度。
        u = another_deformation.u;
        ux = another_deformation.ux;
        uy = another_deformation.uy;
        uxx = 0.f;
        uxy = 0.f;
        uyy = 0.f;
        v = another_deformation.v;
        vx = another_deformation.vx;
        vy = another_deformation.vy;
        vxx = 0.f;
        vxy = 0.f;
        vyy = 0.f;
        setWarp();
    }

    void Deformation2D2::setWarp()
    {
        // 6x6 矩阵表示二次基 [x^2, xy, y^2, x, y, 1] 的复合变换；
        // ICGN 通过该矩阵与增量逆矩阵相乘完成逆组合更新。
        warp_matrix(0, 0) = 1.f + 2.f * ux + ux * ux + u * uxx;
        warp_matrix(0, 1) = 2.f * u * uxy + 2.f * (1.f + ux) * uy;
        warp_matrix(0, 2) = uy * uy + u * uyy;
        warp_matrix(0, 3) = 2.f * u * (1 + ux);
        warp_matrix(0, 4) = 2.f * u * uy;
        warp_matrix(0, 5) = u * u;

        warp_matrix(1, 0) = 0.5f * (v * uxx + 2.f * (1.f + ux) * vx + u * vxx);
        warp_matrix(1, 1) = 1.f + uy * vx + ux * vy + v * uxy + u * vxy + vy + ux;
        warp_matrix(1, 2) = 0.5f * (v * uyy + 2.f * uy * (1.f + vy) + u * vyy);
        warp_matrix(1, 3) = v + v * ux + u * vx;
        warp_matrix(1, 4) = u + v * uy + u * vy;
        warp_matrix(1, 5) = u * v;

        warp_matrix(2, 0) = vx * vx + v * vxx;
        warp_matrix(2, 1) = 2.f * v * vxy + 2.f * vx * (1.f + vy);
        warp_matrix(2, 2) = 1.f + 2.f * vy + vy * vy + v * vyy;
        warp_matrix(2, 3) = 2.f * v * vx;
        warp_matrix(2, 4) = 2.f * v * (1.f + vy);
        warp_matrix(2, 5) = v * v;

        warp_matrix(3, 0) = 0.5f * uxx;
        warp_matrix(3, 1) = uxy;
        warp_matrix(3, 2) = 0.5f * uyy;
        warp_matrix(3, 3) = 1.f + ux;
        warp_matrix(3, 4) = uy;
        warp_matrix(3, 5) = u;

        warp_matrix(4, 0) = 0.5f * vxx;
        warp_matrix(4, 1) = vxy;
        warp_matrix(4, 2) = 0.5f * vyy;
        warp_matrix(4, 3) = vx;
        warp_matrix(4, 4) = 1.f + vy;
        warp_matrix(4, 5) = v;

        warp_matrix(5, 0) = 0.f;
        warp_matrix(5, 1) = 0.f;
        warp_matrix(5, 2) = 0.f;
        warp_matrix(5, 3) = 0.f;
        warp_matrix(5, 4) = 0.f;
        warp_matrix(5, 5) = 1.f;
    }

    Point2D Deformation2D2::warp(Point2D location)
    {
        // 将局部坐标投影到二次基，变换后第 3、4 行给出实际二维坐标。
        Vector6f point_vector;
        point_vector(0) = location.x * location.x;
        point_vector(1) = location.x * location.y;
        point_vector(2) = location.y * location.y;
        point_vector(3) = location.x;
        point_vector(4) = location.y;
        point_vector(5) = 1.f;

        Vector6f warped_vector = warp_matrix * point_vector;
        return Point2D(warped_vector(3), warped_vector(4));
    }

    POI2D::POI2D(int x, int y)
        : Point2D(x, y)
    {
        clear();
    }

    POI2D::POI2D(float x, float y)
        : Point2D(x, y)
    {
        clear();
    }

    POI2D::POI2D(Point2D location)
        : Point2D(location)
    {
        clear();
    }

    void POI2D::clear()
    {
        // 清空完整形函数、结果向量和子区半径，调用方随后写入本次计算的初值。
        std::fill(std::begin(deformation.p), std::end(deformation.p), 0.f);
        std::fill(std::begin(result.r), std::end(result.r), 0.f);
        subset_radius.x = 0.f;
        subset_radius.y = 0.f;
    }

    Subset2D::Subset2D(Point2D center, int radius_x, int radius_y)
        : center(center), radius_x(radius_x), radius_y(radius_y)
    {
        width = radius_x * 2 + 1;
        height = radius_y * 2 + 1;
        size = height * width;
        eg_mat = Eigen::MatrixXf::Zero(height, width);
    }

    void Subset2D::fill(Image2D* image)
    {
        // 从 Eigen 图像视图裁取以 center 为中心的闭区间子区；调用方须先保证边界合法。
        // 该函数不做边界裁剪，越界会由 Eigen block 触发断言，因此搜索阶段必须预检。
        int upperleft_y = static_cast<int>(center.y) - radius_y;
        int upperleft_x = static_cast<int>(center.x) - radius_x;
        eg_mat = image->eg_mat.block(upperleft_y, upperleft_x, height, width);
    }

    float Subset2D::zeroMeanNorm()
    {
        // 原地去均值并返回 L2 范数，供零均值 SSD/相关系数的强度归一化使用。
        const float subset_mean = eg_mat.mean();
        eg_mat.array() -= subset_mean;
        return std::sqrt(eg_mat.squaredNorm());
    }

    BicubicBspline::BicubicBspline(Image2D& image)
    {
        setImage(image);
    }

    BicubicBspline::~BicubicBspline() = default;

    void BicubicBspline::setImage(Image2D& image)
    {
        // 图像尺寸变化会改变可插值边界和系数来源，因此同时使瓦片缓存失效。
        interp_img = &image;
        height = image.height;
        width = image.width;
        resetCoefficientCache();
    }

    void BicubicBspline::prepare()
    {
        // prepare() 只建立槽位表和工作线程时钟，不分配系数瓦片负载。
        resetCoefficientCache();
        ensureCoefficientCache();
    }

    void BicubicBspline::resetCoefficientCache()
    {
        // 不释放缓存内存，只将瓦片标签和每工作线程的 LRU 时钟复位。
        if (coefficient_slots)
        {
            for (std::size_t i = 0; i < coefficient_slot_count; ++i)
            {
                coefficient_slots[i].tile_row = -1;
                coefficient_slots[i].tile_column = -1;
                coefficient_slots[i].last_use = 0;
                coefficient_slots[i].valid = false;
            }
        }
        if (worker_clocks)
        {
            for (int i = 0; i < worker_count; ++i)
                worker_clocks[i] = 0;
        }
    }

    void BicubicBspline::ensureCoefficientCache()
    {
        if (coefficient_slots)
            return;

        const std::size_t max_slots =
            kCoefficientCachePayloadBytes / coefficientTilePayloadBytes();

#ifdef _OPENMP
        const int requested_worker_count = std::max(1, omp_get_max_threads());
#else
        const int requested_worker_count = 1;
#endif
        worker_count = std::min(
            requested_worker_count, static_cast<int>(max_slots));
        slots_per_worker = std::max<std::size_t>(
            1u, max_slots / static_cast<std::size_t>(worker_count));
        coefficient_slot_count = slots_per_worker
            * static_cast<std::size_t>(worker_count);

        coefficient_slots = std::make_unique<CoefficientCacheSlot[]>(
            coefficient_slot_count);
        worker_clocks = std::make_unique<std::uint64_t[]>(
            static_cast<std::size_t>(worker_count));
        resetCoefficientCache();
    }

    void BicubicBspline::fillCoefficientCell(
        float* output, int row, int column) const
    {
        // 固定系数的乘积只求一次。对每个系数保留原来的像素累加顺序。
        static constexpr auto weights = [] {
            std::array<std::array<float, 16>, 16> result{};
            for (int y = 0; y < 4; ++y) {
                for (int x = 0; x < 4; ++x) {
                    auto& coefficient = result[(3 - y) * 4 + (3 - x)];
                    for (int columnOffset = 0; columnOffset < 4; ++columnOffset) {
                        for (int rowOffset = 0; rowOffset < 4; ++rowOffset) {
                            coefficient[columnOffset * 4 + rowOffset] =
                                BC_MATRIX[x][columnOffset] * BC_MATRIX[y][rowOffset];
                        }
                    }
                }
            }
            return result;
        }();

        std::array<float, 16> pixels;
        for (int rowOffset = 0; rowOffset < 4; ++rowOffset) {
            const uchar* source = interp_img->cv_mat.ptr<uchar>(row - 1 + rowOffset)
                + column - 1;
            for (int columnOffset = 0; columnOffset < 4; ++columnOffset)
                pixels[columnOffset * 4 + rowOffset] = source[columnOffset];
        }

        for (std::size_t coefficient = 0; coefficient < weights.size(); ++coefficient) {
            float value = 0.0f;
            for (std::size_t pixel = 0; pixel < pixels.size(); ++pixel)
                value += weights[coefficient][pixel] * pixels[pixel];
            output[coefficient] = value;
        }
    }

    void BicubicBspline::fillCoefficientTile(
        CoefficientCacheSlot& slot,
        int tile_row,
        int tile_column,
        std::uint64_t use_stamp)
    {
        // 以固定边长填充一个系数瓦片；循环严格避开插值需要 4x4 邻域的图像边界。
        const int top = tile_row * kCoefficientTileSide;
        const int left = tile_column * kCoefficientTileSide;
        const int bottom = std::min(height - 2, top + kCoefficientTileSide);
        const int right = std::min(width - 2, left + kCoefficientTileSide);

        for (int row = std::max(1, top); row < bottom; ++row)
        {
            for (int column = std::max(1, left); column < right; ++column)
            {
                float* output = slot.values.get()
                    + (static_cast<std::size_t>(row - top)
                           * static_cast<std::size_t>(kCoefficientTileSide)
                       + static_cast<std::size_t>(column - left)) * 16u;
                fillCoefficientCell(output, row, column);
            }
        }
        slot.tile_row = tile_row;
        slot.tile_column = tile_column;
        slot.last_use = use_stamp;
        slot.valid = true;
    }

    float* BicubicBspline::coefficientTile(int row, int column)
    {
        // 缓存未命中时分配一块系数瓦片；槽位表未建立时由 compute() 栈回退。
        if (!coefficient_slots)
            return nullptr;

        std::size_t worker_index = 0;
#ifdef _OPENMP
        worker_index = static_cast<std::size_t>(omp_get_thread_num());
#endif
        // OpenMP 线程编号超出预留工作线程数时不能触碰其他线程的槽位。
        if (worker_index >= static_cast<std::size_t>(worker_count))
            return nullptr;

        const int tile_row = row / kCoefficientTileSide;
        const int tile_column = column / kCoefficientTileSide;
        const std::size_t coefficient_offset =
            (static_cast<std::size_t>(row % kCoefficientTileSide) * kCoefficientTileSide
             + static_cast<std::size_t>(column % kCoefficientTileSide)) * 16u;
        CoefficientCacheSlot* const slots =
            coefficient_slots.get() + worker_index * slots_per_worker;
        CoefficientCacheSlot& recent = slots[0];
        const std::uint64_t use_stamp = ++worker_clocks[worker_index];

        // 相邻像素通常命中同一瓦片，将最近使用项放在每线程槽位的首位。
        if (recent.valid && recent.tile_row == tile_row && recent.tile_column == tile_column) {
            recent.last_use = use_stamp;
            return recent.values.get() + coefficient_offset;
        }

        CoefficientCacheSlot* replacement = &recent;
        for (std::size_t i = 1; i < slots_per_worker; ++i)
        {
            CoefficientCacheSlot& slot = slots[i];
            if (slot.valid && slot.tile_row == tile_row && slot.tile_column == tile_column) {
                std::swap(recent, slot);
                recent.last_use = use_stamp;
                return recent.values.get() + coefficient_offset;
            }
            if (replacement->valid && (!slot.valid || slot.last_use < replacement->last_use))
                replacement = &slot;
        }

        if (!replacement->values)
            replacement->values = std::make_unique<float[]>(kCoefficientValuesPerTile);
        fillCoefficientTile(*replacement, tile_row, tile_column, use_stamp);
        if (replacement != &recent)
            std::swap(recent, *replacement);
        return recent.values.get() + coefficient_offset;
    }

    float BicubicBspline::compute(Point2D& location)
    {
        // 双三次 B 样条需要中心点四周各至少一个像素；越界或 NaN 返回 -1 作为无效采样。
        if (location.x < 1 || location.y < 1
            || location.x >= width - 2 || location.y >= height - 2
            || std::isnan(location.x) || std::isnan(location.y))
        {
            return -1.f;
        }

        const int x_integral = static_cast<int>(location.x);
        const int y_integral = static_cast<int>(location.y);

        float x_decimal = location.x - x_integral;
        float y_decimal = location.y - y_integral;
        float x2_decimal = x_decimal * x_decimal;
        float y2_decimal = y_decimal * y_decimal;
        float x3_decimal = x2_decimal * x_decimal;
        float y3_decimal = y2_decimal * y_decimal;

        // 缓存命中直接使用瓦片内 16 系数，否则只计算当前单元并存入栈数组。
        float local_coefficients[16];
        float* local_coefficient = coefficientTile(y_integral, x_integral);
        if (local_coefficient == nullptr)
        {
            fillCoefficientCell(local_coefficients, y_integral, x_integral);
            local_coefficient = local_coefficients;
        }

        return local_coefficient[0]
            + local_coefficient[1] * x_decimal
            + local_coefficient[2] * x2_decimal
            + local_coefficient[3] * x3_decimal
            + local_coefficient[4] * y_decimal
            + local_coefficient[5] * y_decimal * x_decimal
            + local_coefficient[6] * y_decimal * x2_decimal
            + local_coefficient[7] * y_decimal * x3_decimal
            + local_coefficient[8] * y2_decimal
            + local_coefficient[9] * y2_decimal * x_decimal
            + local_coefficient[10] * y2_decimal * x2_decimal
            + local_coefficient[11] * y2_decimal * x3_decimal
            + local_coefficient[12] * y3_decimal
            + local_coefficient[13] * y3_decimal * x_decimal
            + local_coefficient[14] * y3_decimal * x2_decimal
            + local_coefficient[15] * y3_decimal * x3_decimal;
    }

    CatmullRomBicubic::CatmullRomBicubic(Image2D& image)
    {
        setImage(image);
    }

    void CatmullRomBicubic::setImage(Image2D& image)
    {
        interp_img = &image;
        height = image.height;
        width = image.width;
    }

    void CatmullRomBicubic::prepare()
    {
    }

    float CatmullRomBicubic::compute(Point2D& location)
    {
        // Catmull-Rom 同样依赖 4x4 支持域；使用浮点 Eigen 图像以插值梯度场和原始强度。
        if (interp_img == nullptr
            || location.x < 1.f || location.y < 1.f
            || location.x >= width - 2 || location.y >= height - 2
            || std::isnan(location.x) || std::isnan(location.y))
        {
            return -1.f;
        }

        const int x = static_cast<int>(std::floor(location.x));
        const int y = static_cast<int>(std::floor(location.y));
        const float tx = location.x - static_cast<float>(x);
        const float ty = location.y - static_cast<float>(y);

        // 可分离实现：四个相邻行先做 x 插值，再对所得四值做 y 插值。
        float row_values[4] = {0.f, 0.f, 0.f, 0.f};
        for (int row = -1; row <= 2; ++row) {
            row_values[row + 1] = catmullRomInterpolate(
                interp_img->eg_mat(y + row, x - 1),
                interp_img->eg_mat(y + row, x),
                interp_img->eg_mat(y + row, x + 1),
                interp_img->eg_mat(y + row, x + 2),
                tx);
        }

        return catmullRomInterpolate(
            row_values[0],
            row_values[1],
            row_values[2],
            row_values[3],
            ty);
    }

    Gradient2D4::Gradient2D4(Image2D& image)
    {
        setImage(image);
    }

    Gradient2D4::~Gradient2D4() = default;

    void Gradient2D4::setImage(Image2D& image)
    {
        grad_img = &image;
    }

    void Gradient2D4::getGradientX()
    {
        // 五点四阶差分近似 x 导数；最外两列缺少完整模板，保持初始化后的零值。
        const float first_factor = 1.f / 12.f;
        const float second_factor = 8.f / 12.f;
        int height = grad_img->height;
        int width = grad_img->width;
        gradient_x = Eigen::MatrixXf::Zero(height, width);

        // 行之间独立，可并行计算；嵌套并行时退回串行循环。
#pragma omp parallel for if(canStartOpenMpTeam())
        for (int r = 0; r < height; r++)
        {
            for (int c = 2; c < width - 2; c++)
            {
                float result = 0.f;
                result -= grad_img->eg_mat(r, c + 2) * first_factor;
                result += grad_img->eg_mat(r, c + 1) * second_factor;
                result -= grad_img->eg_mat(r, c - 1) * second_factor;
                result += grad_img->eg_mat(r, c - 2) * first_factor;
                gradient_x(r, c) = result;
            }
        }
    }

    void Gradient2D4::getGradientY()
    {
        // 与 x 导数对称的五点四阶差分；最外两行保留为零。
        const float first_factor = 1.f / 12.f;
        const float second_factor = 8.f / 12.f;
        int height = grad_img->height;
        int width = grad_img->width;
        gradient_y = Eigen::MatrixXf::Zero(height, width);

#pragma omp parallel for if(canStartOpenMpTeam())
        for (int c = 0; c < width; c++)
        {
            for (int r = 2; r < height - 2; r++)
            {
                float result = 0.f;
                result -= grad_img->eg_mat(r + 2, c) * first_factor;
                result += grad_img->eg_mat(r + 1, c) * second_factor;
                result -= grad_img->eg_mat(r - 1, c) * second_factor;
                result += grad_img->eg_mat(r - 2, c) * first_factor;
                gradient_y(r, c) = result;
            }
        }
    }

    void Gradient2D4::getGradientXY()
    {
        // 混合导数通过已计算的 x 梯度再沿 y 做同一差分模板得到。
        const float first_factor = 1.f / 12.f;
        const float second_factor = 8.f / 12.f;
        int height = grad_img->height;
        int width = grad_img->width;
        gradient_xy = Eigen::MatrixXf::Zero(height, width);

        if (gradient_x.rows() != height || gradient_x.cols() != width)
            getGradientX();

#pragma omp parallel for if(canStartOpenMpTeam())
        for (int r = 2; r < height - 2; r++)
        {
            for (int c = 0; c < width; c++)
            {
                float result = 0.f;
                result -= gradient_x(r + 2, c) * first_factor;
                result += gradient_x(r + 1, c) * second_factor;
                result -= gradient_x(r - 1, c) * second_factor;
                result += gradient_x(r - 2, c) * first_factor;
                gradient_xy(r, c) = result;
            }
        }
    }

    DIC::DIC() = default;

    void DIC::setImages(Image2D& ref_img, Image2D& tar_img)
    {
        // 基类只保存非拥有指针；图像生命周期由调用方负责。
        this->ref_img = &ref_img;
        this->tar_img = &tar_img;
    }

    void DIC::setSubset(int radius_x, int radius_y)
    {
        // 半径按 x/y 分开保存，允许非正方形相关子区。
        subset_radius_x = radius_x;
        subset_radius_y = radius_y;
    }

    void DIC::setSelfAdaptive(bool is_self_adaptive)
    {
        self_adaptive = is_self_adaptive;
    }

    void IO2D::setPath(std::string file_path)
    {
        this->file_path = std::move(file_path);
    }

    void IO2D::setDelimiter(std::string delimiter)
    {
        this->delimiter = std::move(delimiter);
    }

    void IO2D::setWidth(int width)
    {
        this->width = width;
    }

    void IO2D::setHeight(int height)
    {
        this->height = height;
    }

    void IO2D::saveTable2D(std::vector<POI2D>& poi_queue)
    {
        // 输出固定列顺序，包含整数搜索初值、ICGN 迭代信息和实际使用的子区半径。
        std::ofstream file_out(file_path);
        file_out.setf(std::ios::fixed);
        file_out << std::setprecision(6);

        if (!file_out.is_open())
            throw std::runtime_error("failed to write file: " + file_path);

        file_out << "x" << delimiter
                 << "y" << delimiter
                 << "u" << delimiter
                 << "v" << delimiter
                 << "u0" << delimiter
                 << "v0" << delimiter
                 << "zncc" << delimiter
                 << "iteration" << delimiter
                 << "convergence" << delimiter
                 << "feature" << delimiter
                 << "subset_rx" << delimiter
                 << "subset_ry" << '\n';

        for (const POI2D& poi : poi_queue)
        {
            file_out << poi.x << delimiter
                     << poi.y << delimiter
                     << poi.deformation.u << delimiter
                     << poi.deformation.v << delimiter
                     << poi.result.u0 << delimiter
                     << poi.result.v0 << delimiter
                     << poi.result.zncc << delimiter
                     << poi.result.iteration << delimiter
                     << poi.result.convergence << delimiter
                     << poi.result.feature << delimiter
                     << poi.subset_radius.x << delimiter
                     << poi.subset_radius.y << '\n';
        }
    }
}
