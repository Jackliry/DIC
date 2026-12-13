#include "dic2d_calibration.h"

#include <opencv2/core/persistence.hpp>

#include <cmath>
#include <cstdint>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fstream>
#endif

namespace dic::metric2d {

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

void requireNode(const cv::FileNode& node, const char* key)
{
    if (node.empty()) {
        throw Dic2dCalibrationError(
            std::string("Missing calibration key ") + key + ".");
    }
}

cv::Mat readMatrix(const cv::FileNode& node, const char* key)
{
    cv::Mat matrix;
    node >> matrix;
    if (matrix.empty()) {
        throw Dic2dCalibrationError(
            std::string("Illegal calibration key ") + key + ".");
    }
    cv::Mat converted;
    matrix.convertTo(converted, CV_64F);
    return converted.clone();
}

} // namespace

Dic2dCalibration loadDic2dCalibration(const std::string& path,
                                      const cv::Size& referenceImageSize)
{
    if (path.empty())
        return {};

    const std::string bytes = readUtf8File(path);
    if (bytes.empty())
        throw Dic2dCalibrationError("Cannot open calibration file.");

    cv::FileStorage storage(bytes, cv::FileStorage::READ | cv::FileStorage::MEMORY);

    const cv::FileNode kindNode = storage["calibration_kind"];
    requireNode(kindNode, "calibration_kind");
    std::string kind;
    kindNode >> kind;
    if (kind != "monocular_dic2d") {
        throw Dic2dCalibrationError(
            "Illegal calibration key calibration_kind.");
    }

    const cv::FileNode widthNode = storage["image_width"];
    requireNode(widthNode, "image_width");
    if (!widthNode.isInt() || static_cast<int>(widthNode) != referenceImageSize.width) {
        throw Dic2dCalibrationError("Illegal calibration key image_width.");
    }

    const cv::FileNode heightNode = storage["image_height"];
    requireNode(heightNode, "image_height");
    if (!heightNode.isInt() || static_cast<int>(heightNode) != referenceImageSize.height) {
        throw Dic2dCalibrationError("Illegal calibration key image_height.");
    }

    const cv::FileNode cameraNode = storage["camera_matrix"];
    requireNode(cameraNode, "camera_matrix");
    const cv::Mat camera = readMatrix(cameraNode, "camera_matrix");
    if (camera.rows != 3 || camera.cols != 3 || camera.channels() != 1) {
        throw Dic2dCalibrationError("Illegal calibration key camera_matrix.");
    }

    const cv::FileNode distortionNode = storage["distortion_coefficients"];
    requireNode(distortionNode, "distortion_coefficients");
    const cv::Mat distortion =
        readMatrix(distortionNode, "distortion_coefficients");
    if (distortion.total() != 5) {
        throw Dic2dCalibrationError(
            "Illegal calibration key distortion_coefficients.");
    }

    const cv::FileNode scaleNode = storage["mm_per_pixel"];
    requireNode(scaleNode, "mm_per_pixel");
    const double mmPerPixel = static_cast<double>(scaleNode);
    if (!std::isfinite(mmPerPixel) || mmPerPixel <= 0.0) {
        throw Dic2dCalibrationError("Illegal calibration key mm_per_pixel.");
    }

    Dic2dCalibration calibration;
    calibration.active = true;
    calibration.lengthUnit = "mm";
    calibration.mmPerPixel = mmPerPixel;
    calibration.cameraMatrix = camera;
    calibration.distortionCoefficients = distortion;
    calibration.imageSize = referenceImageSize;
    return calibration;
}

} // namespace dic::metric2d
