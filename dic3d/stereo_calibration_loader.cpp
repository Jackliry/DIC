#include "stereo_calibration_loader.h"

#include <opencv2/core/persistence.hpp>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fstream>
#endif

namespace {

std::string readUtf8File(const std::string& path)
{
#ifdef _WIN32
    if (path.empty())
        return {};
    const int wideCount = MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS, path.data(),
        static_cast<int>(path.size()), nullptr, 0);
    if (wideCount <= 0)
        return {};
    std::wstring wide(static_cast<std::size_t>(wideCount), L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.data(),
                        static_cast<int>(path.size()), wide.data(), wideCount);
    const HANDLE file = CreateFileW(
        wide.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE)
        return {};
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(file, &size) || size.QuadPart < 0
        || static_cast<std::uint64_t>(size.QuadPart) > std::uint64_t{256} * 1024 * 1024) {
        CloseHandle(file);
        return {};
    }
    std::string bytes(static_cast<std::size_t>(size.QuadPart), '\0');
    std::size_t offset = 0;
    while (offset < bytes.size()) {
        const DWORD request = static_cast<DWORD>(std::min<std::size_t>(
            bytes.size() - offset, static_cast<std::size_t>(1) << 20));
        DWORD read = 0;
        if (!ReadFile(file, bytes.data() + offset, request, &read, nullptr) || read == 0) {
            CloseHandle(file);
            return {};
        }
        offset += read;
    }
    CloseHandle(file);
    return bytes;
#else
    std::ifstream input(path, std::ios::binary);
    if (!input)
        return {};
    return std::string(std::istreambuf_iterator<char>(input),
                       std::istreambuf_iterator<char>());
#endif
}

// 将 FileStorage 读出的任意数值深度统一到 double，避免后续矩阵运算混用 float 与 double。
cv::Mat as64F(const cv::Mat& value)
{

    cv::Mat output;
    value.convertTo(output, CV_64F);
    return output;
}

// 同时校验字段存在性和 OpenCV 标定接口所需的几何形状，并在错误中保留字段名。
void requireMatrix(const cv::Mat& value,
                   bool shapeValid,
                   const char* name)
{

    if (value.empty() || !shapeValid || !cv::checkRange(value)) {
        throw dic::sequence3d::Sequence3DException(
            dic::sequence3d::Sequence3DErrorCode::InvalidCalibration,
            std::string("invalid calibration matrix: ") + name);
    }
}

}

namespace dic::sequence3d {

// 加载项目约定的双目标定文件，并将 K、畸变、R、T 和图像尺寸整理为几何模块的稳定输入。
StereoCalibrationData loadStereoCalibrationFile(
    const std::string& path,
    const cv::Size& fallbackImageSize)
{
    // 预先检查路径可把“文件不存在”与格式或权限问题区分为不同领域错误。
    if (path.empty() || !std::filesystem::exists(std::filesystem::u8path(path))) {
        throw Sequence3DException(Sequence3DErrorCode::CalibrationFileNotFound,
                                  "calibration file does not exist");
    }

    // FileStorage 依据内容识别 XML、YAML 或 JSON；打开失败统一转换为读取错误。
    const std::string bytes = readUtf8File(path);
    if (bytes.empty()) {
        throw Sequence3DException(Sequence3DErrorCode::CalibrationReadFailed,
                                  "calibration file cannot be opened");
    }
    cv::FileStorage fs;
    try {
        fs.open(bytes, cv::FileStorage::READ | cv::FileStorage::MEMORY);
    } catch (const cv::Exception& error) {
        throw Sequence3DException(Sequence3DErrorCode::CalibrationReadFailed,
                                  error.what());
    }
    if (!fs.isOpened()) {
        throw Sequence3DException(Sequence3DErrorCode::CalibrationReadFailed,
                                  "calibration file cannot be opened");
    }

    // 左右相机的内参和畸变必须独立读取，不能假定同型号相机的参数相等。
    StereoCalibrationData output;

    fs["camera_matrix_1"] >> output.cameraMatrixLeft;
    fs["distortion_coefficients_1"] >> output.distortionLeft;
    fs["camera_matrix_2"] >> output.cameraMatrixRight;
    fs["distortion_coefficients_2"] >> output.distortionRight;
    fs["rotation_matrix"] >> output.rotation;
    fs["translation_vector"] >> output.translation;

    // 标定文件中的尺寸优先；旧文件缺失尺寸时才使用调用方提供的图像尺寸。
    int width = 0;
    int height = 0;
    fs["image_width"] >> width;
    fs["image_height"] >> height;
    if (!fs["unit"].empty())
        fs["unit"] >> output.unit;

    // K、R 为 3x3；T 允许读入为行/列向量但必须恰好含三个元素。
    requireMatrix(output.cameraMatrixLeft,
                  output.cameraMatrixLeft.rows == 3 &&
                      output.cameraMatrixLeft.cols == 3,
                  "camera_matrix_1");
    requireMatrix(output.cameraMatrixRight,
                  output.cameraMatrixRight.rows == 3 &&
                      output.cameraMatrixRight.cols == 3,
                  "camera_matrix_2");
    requireMatrix(output.distortionLeft, output.distortionLeft.total() >= 4,
                  "distortion_coefficients_1");
    requireMatrix(output.distortionRight, output.distortionRight.total() >= 4,
                  "distortion_coefficients_2");
    requireMatrix(output.rotation,
                  output.rotation.rows == 3 && output.rotation.cols == 3,
                  "rotation_matrix");
    requireMatrix(output.translation, output.translation.total() == 3,
                  "translation_vector");

    // 规范化数值深度和 T 的形状后，输出对象不再依赖 FileStorage 的临时缓冲区。
    output.cameraMatrixLeft = as64F(output.cameraMatrixLeft);
    output.cameraMatrixRight = as64F(output.cameraMatrixRight);
    output.distortionLeft = as64F(output.distortionLeft);
    output.distortionRight = as64F(output.distortionRight);
    output.rotation = as64F(output.rotation);

    output.translation = as64F(output.translation).reshape(1, 3).clone();
    if (cv::norm(output.translation, cv::NORM_INF) == 0.0) {
        throw Sequence3DException(Sequence3DErrorCode::InvalidCalibration,
                                  "stereo calibration must have a nonzero baseline");
    }

    // 该尺寸直接决定 stereoRectify 的校正映射坐标范围，不能接受非正值。
    output.imageSize = width > 0 && height > 0
        ? cv::Size(width, height)
        : fallbackImageSize;
    if (output.imageSize.width <= 0 || output.imageSize.height <= 0) {
        throw Sequence3DException(Sequence3DErrorCode::InvalidCalibration,
                                  "calibration image size is invalid");
    }

    return output;
}

}
