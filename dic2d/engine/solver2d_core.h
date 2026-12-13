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

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include <Eigen>
#include <opencv2/opencv.hpp>
#include <opencv2/core/eigen.hpp>

typedef Eigen::Matrix<float, 6, 6> Matrix6f; // 一阶形函数的 6x6 海森矩阵或仿射变换矩阵。
typedef Eigen::Matrix<float, 12, 12> Matrix12f; // 二阶形函数的 12x12 海森矩阵或仿射变换矩阵。
typedef Eigen::Matrix<float, 6, 1> Vector6f; // 一阶形函数求解使用的六维向量。

namespace opencorr
{
    // 以连续一维存储分配三维数组，再构造二维/三维指针视图，兼顾索引便利与释放确定性。
    template <class Real = float>
    Real*** new3D(int dimension1, int dimension2, int dimension3)
    {
        Real*** ptr = nullptr;
        Real* ptr1d = static_cast<Real*>(std::calloc(dimension1 * dimension2 * dimension3, sizeof(Real)));
        Real** ptr2d = static_cast<Real**>(std::malloc(dimension1 * dimension2 * sizeof(Real*)));
        ptr = static_cast<Real***>(std::malloc(dimension1 * sizeof(Real**)));

        for (int i = 0; i < dimension1; i++)
        {
            for (int j = 0; j < dimension2; j++)
            {
                ptr2d[i * dimension2 + j] = ptr1d + (i * dimension2 + j) * dimension3;
            }
            ptr[i] = ptr2d + i * dimension2;
        }

        return ptr;
    }

    template <class Real = float>
    // 与 new3D 配套释放所有层级，并把调用方指针置空防止悬挂引用。
    void delete3D(Real***& ptr)
    {
        if (ptr == nullptr)
            return;

        std::free(ptr[0][0]);
        std::free(ptr[0]);
        std::free(ptr);
        ptr = nullptr;
    }

    template <class Real = float>
    // 四维版本同样仅有一个连续数据负载，其他分配均是指针索引层。
    Real**** new4D(int dimension1, int dimension2, int dimension3, int dimension4)
    {
        Real**** ptr = nullptr;
        Real* ptr1d = static_cast<Real*>(std::calloc(dimension1 * dimension2 * dimension3 * dimension4, sizeof(Real)));
        Real** ptr2d = static_cast<Real**>(std::malloc(dimension1 * dimension2 * dimension3 * sizeof(Real*)));
        Real*** ptr3d = static_cast<Real***>(std::malloc(dimension1 * dimension2 * sizeof(Real**)));
        ptr = static_cast<Real****>(std::malloc(dimension1 * sizeof(Real***)));

        for (int i = 0; i < dimension1; i++)
        {
            for (int j = 0; j < dimension2; j++)
            {
                for (int k = 0; k < dimension3; k++)
                {
                    ptr2d[(i * dimension2 + j) * dimension3 + k] =
                        ptr1d + ((i * dimension2 + j) * dimension3 + k) * dimension4;
                }
                ptr3d[i * dimension2 + j] = ptr2d + (i * dimension2 + j) * dimension3;
            }
            ptr[i] = ptr3d + i * dimension2;
        }

        return ptr;
    }

    template <class Real = float>
    // 与 new4D 配套释放连续负载和三层指针表。
    void delete4D(Real****& ptr)
    {
        if (ptr == nullptr)
            return;

        std::free(ptr[0][0][0]);
        std::free(ptr[0][0]);
        std::free(ptr[0]);
        std::free(ptr);
        ptr = nullptr;
    }

    // 算法内部使用的二维浮点坐标，可表示整数 POI 或子像素采样位置。
    class Point2D
    {
    public:
        float x = 0.f; // 水平像素坐标或位移分量。
        float y = 0.f; // 垂直像素坐标或位移分量。

        Point2D() = default;
        // 以浮点像素坐标构造点；同一类型也用于保存局部位移分量。
        Point2D(float x, float y);
        // 以整数像素坐标构造点，内部转换为 float。
        Point2D(int x, int y);

        // 返回 sqrt(x*x + y*y)，用于位移或几何距离的尺度比较。
        float vectorNorm() const;
    };

    // 基于二维点的加减、数乘、点积和二维叉积运算。
    Point2D operator+(Point2D point, Point2D offset);
    Point2D operator-(Point2D point, Point2D offset);
    Point2D operator*(float factor, Point2D point);
    Point2D operator*(Point2D point, float factor);
    float operator*(Point2D point1, Point2D point2);
    Point2D operator/(Point2D point, float factor);
    float operator/(Point2D point1, Point2D point2);

    // OpenCV 与 Eigen 两种像素表示的容器；OpenCV 用于图像算子，Eigen 用于数值求解。
    class Image2D
    {
    public:
        int height = 0; // 图像行数。
        int width = 0; // 图像列数。
        unsigned int size = 0; // height * width 的像素总数。

        std::string file_path; // 从磁盘加载时的可选来源路径。
        cv::Mat cv_mat; // OpenCV 格式像素缓冲区。
        Eigen::MatrixXf eg_mat; // 必要时由 cv_mat 同步得到的 Eigen 矩阵。

        // 创建指定尺寸的灰度图，并默认同时初始化 OpenCV/Eigen 两种像素视图。
        Image2D(int width, int height);
        // 可独立关闭两种像素缓冲的初始化，供只需要元数据的适配器使用。
        Image2D(int width, int height,
                bool initialize_pixels, bool initialize_eigen);
        // 从磁盘读取灰度图；读取失败时抛出 std::runtime_error。
        explicit Image2D(std::string file_path);

        // 重新加载灰度图并同步尺寸、像素总数和 Eigen 浮点视图。
        void load(std::string file_path);
    };

    // 二阶二维形函数的 12 个系数，同时提供具名字段和连续数组访问。
    union DeformationVector2D
    {
        struct
        {
            float u, ux, uy, uxx, uxy, uyy;
            float v, vx, vy, vxx, vxy, vyy;
        };
        float p[12]; // 与 u、v 及其一/二阶导数完全相同内存布局的数组视图。
    };

    // 单个 POI 的求解输出，包括初值、质量、迭代次数和收敛指标。
    union Result2D
    {
        struct
        {
            float u0, v0, zncc, iteration, convergence, feature;
        };
        float r[6]; // 结果字段的连续数组视图，供批量重置和序列化使用。
    };

    // 一阶仿射二维形函数，包含平移和四个一阶位移梯度。
    class Deformation2D1
    {
    public:
        float u = 0.f;
        float ux = 0.f;
        float uy = 0.f;
        float v = 0.f;
        float vx = 0.f;
        float vy = 0.f;
        Eigen::Matrix3f warp_matrix; // 由形函数系数生成的齐次仿射变换矩阵。

        // 默认构造零位移/零梯度，并初始化单位齐次矩阵。
        Deformation2D1();
        // 按六个一阶参数构造，并立即刷新 warp_matrix。
        Deformation2D1(float u, float ux, float uy, float v, float vx, float vy);

        // 根据当前参数重建齐次仿射变换矩阵；修改字段后需显式调用。
        void setWarp();
    };

    // 二阶二维形函数，在一阶项基础上加入二次曲率项以描述非均匀变形。
    class Deformation2D2
    {
    public:
        float u = 0.f;
        float ux = 0.f;
        float uy = 0.f;
        float uxx = 0.f;
        float uxy = 0.f;
        float uyy = 0.f;
        float v = 0.f;
        float vx = 0.f;
        float vy = 0.f;
        float vxx = 0.f;
        float vxy = 0.f;
        float vyy = 0.f;
        Matrix6f warp_matrix; // 二阶形函数对应的六维基函数变换矩阵。

        // 默认构造零二阶变形，并初始化单位二次变换矩阵。
        Deformation2D2();
        // 按 p[12] 的固定顺序（u 六项后接 v 六项）构造。
        explicit Deformation2D2(float p[12]);

        // 从 warp_matrix 的线性项恢复 12 个形函数系数。
        void setDeformation();
        // 写入 12 个系数并重建二次变换矩阵。
        void setDeformation(float p[12]);
        // 将一阶仿射变形升阶，二阶项清零。
        void setDeformation(Deformation2D1& another_deformation);
        // 根据当前 12 参数重建二次基变换矩阵。
        void setWarp();
        // 将局部坐标映射到当前二次形函数下的位移坐标。
        Point2D warp(Point2D location);
    };

    // DIC 的兴趣点：继承参考坐标并持有待求形函数、结果和子区半径。
    class POI2D : public Point2D
    {
    public:
        DeformationVector2D deformation; // 当前估计的 12 参数位移形函数。
        Result2D result; // 当前或最近一次求解的质量与收敛信息。
        Point2D subset_radius; // 水平和垂直子区半径，可支持非方形子区。

        // 以整数、浮点或已有点坐标创建 POI，并清零结果字段。
        POI2D(int x, int y);
        POI2D(float x, float y);
        explicit POI2D(Point2D location);

        // 清除形函数、结果和子区半径，但保留 POI 的参考坐标。
        void clear();
    };

    // 从图像中提取的矩形参考/目标子区及其灰度矩阵。
    class Subset2D
    {
    public:
        Point2D center; // 子区中心在源图中的坐标。
        int radius_x = 0; // 水平方向半径。
        int radius_y = 0; // 垂直方向半径。
        int height = 0; // 2 * radius_y + 1。
        int width = 0; // 2 * radius_x + 1。
        int size = 0; // 子区像素总数。
        Eigen::MatrixXf eg_mat; // 按行列组织的子区灰度样本。

        // 按中心和水平/垂直半径创建矩形子区并分配 Eigen 灰度矩阵。
        Subset2D(Point2D center, int radius_x, int radius_y);

        // 从图像 Eigen 视图复制子区；调用方必须先保证闭区间不越界。
        void fill(Image2D* image);
        // 原地去均值并返回零均值 L2 范数；恒定纹理会返回 0。
        float zeroMeanNorm();
    };

    // 子像素采样的抽象插值器接口；具体实现负责预计算系数并查询灰度。
    class Interpolation2D
    {
    protected:
        Image2D* interp_img = nullptr; // 非拥有引用，调用方必须保证图像在插值器存活期内有效。

    public:
        int width = 0; // 插值边界检查使用的图像宽度。
        int height = 0; // 插值边界检查使用的图像高度。
        virtual ~Interpolation2D() = default;

        // 预计算实现所需系数；调用 compute 前应完成一次准备。
        virtual void prepare() = 0;
        // 在 location 处采样；越过支持域或输入无效时返回 -1。
        virtual float compute(Point2D& location) = 0;
    };

    // 带分块系数缓存的双三次 B 样条插值器，用于大量子像素查询。
    class BicubicBspline : public Interpolation2D
    {
    private:
        static constexpr int kCoefficientTileSide = 64;
        static constexpr std::size_t kCoefficientValuesPerTile =
            static_cast<std::size_t>(kCoefficientTileSide)
            * static_cast<std::size_t>(kCoefficientTileSide) * 16u;
        // 400 MiB 是驻留系数负载的上限，不是 prepare() 的分配量。
        static constexpr std::size_t kCoefficientCachePayloadBytes =
            400u * 1024u * 1024u;

        struct CoefficientCacheSlot
        {
            int tile_row = -1;
            int tile_column = -1;
            std::uint64_t last_use = 0;
            std::unique_ptr<float[]> values;
            bool valid = false;
        };

        std::unique_ptr<CoefficientCacheSlot[]> coefficient_slots; // 分块元数据与槽位有效性。
        std::unique_ptr<std::uint64_t[]> worker_clocks; // 每工作线程独立的 LRU 时间戳，避免争用。
        std::size_t coefficient_slot_count = 0; // 总缓存槽数。
        std::size_t slots_per_worker = 0; // 每线程可独占使用的槽数量。
        int worker_count = 1; // 缓存分区使用的工作线程数。

        static constexpr float BC_MATRIX[4][4] =
        {
            { -144.0f / 336.0f, 384.0f / 336.0f, -384.0f / 336.0f, 144.0f / 336.0f },
            { 342.0f / 336.0f, -702.0f / 336.0f, 450.0f / 336.0f, -90.0f / 336.0f },
            { -198.0f / 336.0f, -18.0f / 336.0f, 270.0f / 336.0f, -54.0f / 336.0f },
            { 0.0f, 1.0f, 0.0f, 0.0f}
        };

    public:
        // 返回系数负载的硬上限；不包含槽位指针和元数据。
        static constexpr std::size_t coefficientCacheBudgetBytes()
        {
            return 400u * 1024u * 1024u;
        }

        static constexpr std::size_t coefficientTilePayloadBytes()
        {
            return kCoefficientValuesPerTile * sizeof(float);
        }

        // 绑定非拥有图像引用；图像必须在插值器存活期间保持有效。
        explicit BicubicBspline(Image2D& image);
        ~BicubicBspline() override;

        // 更换图像并使已有系数瓦片失效。
        void setImage(Image2D& image);
        // 创建按工作线程分区的系数瓦片缓存。
        void prepare() override;
        // 在支持域内执行双三次 B 样条采样。
        float compute(Point2D& location) override;

        // 返回当前已分配的系数负载字节数。
        std::size_t cachedCoefficientBytes() const
        {
            if (!coefficient_slots)
                return 0;
            std::size_t tiles = 0;
            for (std::size_t i = 0; i < coefficient_slot_count; ++i) {
                if (coefficient_slots[i].values)
                    ++tiles;
            }
            return tiles * coefficientTilePayloadBytes();
        }

    private:
        void resetCoefficientCache();
        void ensureCoefficientCache();
        float* coefficientTile(int row, int column);
        void fillCoefficientTile(CoefficientCacheSlot& slot,
                                 int tile_row,
                                 int tile_column,
                                 std::uint64_t use_stamp);
        void fillCoefficientCell(float* output, int row, int column) const;
    };

    // 不持久化大系数缓存的 Catmull-Rom 双三次插值器，适用于短生命周期子像素参考上下文。
    class CatmullRomBicubic : public Interpolation2D
    {
    public:
        // 绑定非拥有图像引用；不分配持久化系数缓存。
        explicit CatmullRomBicubic(Image2D& image);

        // 更换采样图像并更新尺寸元数据。
        void setImage(Image2D& image);
        // Catmull-Rom 实现无需预计算，保留统一接口。
        void prepare() override;
        // 在 4x4 支持域内执行可分离的 Catmull-Rom 双三次插值。
        float compute(Point2D& location) override;
    };

    // 参考图的四阶差分梯度计算器，为 ICGN 的最速下降图像提供 x、y 和混合导数。
    class Gradient2D4
    {
    protected:
        Image2D* grad_img = nullptr; // 非拥有引用，指向待求梯度的参考图。

    public:
        Eigen::MatrixXf gradient_x; // x 方向灰度梯度。
        Eigen::MatrixXf gradient_y; // y 方向灰度梯度。
        Eigen::MatrixXf gradient_xy; // 混合方向梯度。

        // 绑定待求梯度的非拥有图像引用。
        explicit Gradient2D4(Image2D& image);
        ~Gradient2D4();

        // 更换输入图像；之后应重新计算三个梯度矩阵。
        void setImage(Image2D& image);
        // 使用五点四阶差分计算 x 方向梯度。
        void getGradientX();
        // 使用五点四阶差分计算 y 方向梯度。
        void getGradientY();
        // 在已计算 x 梯度的基础上计算混合梯度 xy。
        void getGradientXY();
    };

    // 二维 DIC 求解器基类，统一保存图像、子区配置并定义准备与单点/批量计算契约。
    class DIC
    {
    public:
        Image2D* ref_img = nullptr; // 非拥有的参考图像。
        Image2D* tar_img = nullptr; // 非拥有的当前目标图像。
        int subset_radius_x = 0; // 子区水平半径。
        int subset_radius_y = 0; // 子区垂直半径。
        bool self_adaptive = false; // 是否允许求解器根据局部状态调整搜索策略。

        DIC();
        virtual ~DIC() = default;

        // 设置参考图和目标图的非拥有指针。
        void setImages(Image2D& ref_img, Image2D& tar_img);
        // 设置水平/垂直子区半径，允许非方形子区。
        void setSubset(int radius_x, int radius_y);
        // 开关求解器的自适应搜索/子区策略。
        void setSelfAdaptive(bool is_self_adaptive);

        // 子类实现参考图和目标图的预处理。
        virtual void prepare() = 0;
        // 子类实现单个 POI 的匹配。
        virtual void compute(POI2D* poi) = 0;
        // 子类实现批量 POI 的匹配。
        virtual void compute(std::vector<POI2D>& poi_queue) = 0;
    };

    // 将二维 POI 结果以表格形式导出的轻量配置对象。
    class IO2D
    {
    private:
        std::string file_path;
        std::string delimiter = ",";
        int width = 0;
        int height = 0;

    public:
        IO2D() = default;

        // 设置输出文件路径、字段分隔符及表格尺寸元数据。
        void setPath(std::string file_path);
        void setDelimiter(std::string delimiter);
        void setWidth(int width);
        void setHeight(int height);
        // 将 POI 坐标、形函数结果和子区半径按固定列顺序写入文本表格。
        void saveTable2D(std::vector<POI2D>& poi_queue);
    };
}
