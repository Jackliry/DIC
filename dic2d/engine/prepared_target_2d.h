#pragma once

#include "solver2d_core.h"

#include <memory>
#include <mutex>
#include <stdexcept>

namespace opencorr {

// 一个目标图像的只读预处理缓存，可由多个条带和 POI 共享。
// create() 校验图像并准备 ICGN 使用的双三次插值器。
// 整数 ZNCC 的积分图和浮点副本由 ensureIntegerImages() 填充；
// 填充完成后这些成员只读，适合跨线程共享。
class PreparedTarget2D
{
public:
    static std::shared_ptr<PreparedTarget2D> create(
        std::shared_ptr<Image2D> target_image)
    {
        if (!target_image || !target_image->cv_mat.data)
            throw std::invalid_argument("target image must not be empty");

        auto prepared = std::shared_ptr<PreparedTarget2D>(
            new PreparedTarget2D(std::move(target_image)));
        prepared->interpolator =
            std::make_shared<BicubicBspline>(*prepared->image);
        prepared->interpolator->prepare();
        return prepared;
    }

    void ensureIntegerImages()
    {
        std::call_once(integer_images_once_, [this]() {
            image->cv_mat.convertTo(float_image, CV_32F);
            cv::integral(
                image->cv_mat,
                integral,
                squared_integral,
                CV_64F,
                CV_64F);
        });
    }

    std::shared_ptr<Image2D> image; // 目标灰度图像的共享所有权，确保缓存生命周期内像素有效。
    cv::Mat integral; // CV_64F 像素强度积分图，含一行一列零边界。
    cv::Mat squared_integral; // CV_64F 像素强度平方积分图，供目标窗口统计量查询。
    cv::Mat float_image; // 目标像素的 CV_32F 连续缓存，供整数 ZNCC 计算点积。
    std::shared_ptr<BicubicBspline> interpolator; // 目标图的双三次子像素插值器，只读共享。

private:
    std::once_flag integer_images_once_;

    explicit PreparedTarget2D(std::shared_ptr<Image2D> target_image)
        : image(std::move(target_image))
    {
    }
};

} // namespace opencorr
