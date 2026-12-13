#pragma once

#include "algorithm/common/dic_cancellation.h"
#include "algorithm/common/dic_progress.h"
#include "algorithm/dic3d/result_frame_store.h"
#include "algorithm/dic2d/tracking2d_algorithm.h"

#include <opencv2/core.hpp>

#include <atomic>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

 // 三维 DIC 序列算法的数据契约。
 // 这里集中定义标定数据、算法参数、进度状态、参考结果、
 // 当前帧结果以及请求/异常类型，保证各处理阶段使用同一套索引和状态语义。
namespace dic::sequence3d {

 // 返回一个带 NaN 坐标的无效二维点。
 // NaN 可以在后续有限值检查中被统一识别，避免把无效坐标误当成图像原点。
inline cv::Point2d invalidPoint2d()
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    return {nan, nan};
}

 // 返回一个带 NaN 坐标的无效三维点。
 // 以 NaN 表示失败可使三维坐标与合法的零位移、原点坐标明确区分。
inline cv::Point3d invalidPoint3d()
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    return {nan, nan, nan};
}

 // 三维序列阶段可能报告的错误类别。
enum class Sequence3DErrorCode
{
 // 调用方提供的图像、点集、帧源或参数组合不满足接口约定。
    InvalidRequest,
 // 指定的标定文件路径为空或文件在磁盘上不存在。
    CalibrationFileNotFound,
 // 文件存在但 OpenCV 无法按支持的格式打开或读取。
    CalibrationReadFailed,
 // 标定矩阵缺失、尺寸不正确或图像尺寸无效。
    InvalidCalibration,
 // 左右待处理帧数量不一致，无法建立同步帧对。
    FrameCountMismatch,
 // 按索引读取的某一帧为空，无法参与二维跟踪。
    ImageLoadFailed,
 // 当前图像尺寸与其参考图或标定尺寸不一致。
    ImageSizeMismatch,
 // 左参考 POI 非有限或离边界过近，无法安全提取子区。
    InvalidReferencePoint,
 // 二维跟踪器返回的帧数、点数或帧索引不符合三维流程预期。
    TrackingFailed,
};

 // 单个 POI 在三维流程中失败时的具体原因。
enum class Sequence3DPointFailureReason
{
 // 当前点在所有阶段均尚未发现失败原因。
    None,
 // 左参考点没有在右参考图中获得有效的二维对应点。
    ReferenceStereoMatchFailed,
 // 参考左右像素无法经校正和三角化得到可靠三维点。
    ReferenceGeometryInvalid,
 // 左相机当前帧的二维时间跟踪失败。
    LeftTrackingFailed,
 // 右相机当前帧的二维时间跟踪失败。
    RightTrackingFailed,
 // 当前帧左右点无法校正或三角化为有效三维坐标。
    CurrentGeometryInvalid,
 // 当前三维点有效，但对应参考点没有有效三维坐标，因而无法计算位移。
    ReferenceGeometryUnavailable,
};

 // 三维算法统一异常类型。
 // code 用于程序化处理，what() 提供面向日志或界面的详细描述。
class Sequence3DException final : public std::runtime_error
{
public:
 // 保存可供调用方分支处理的错误码，并把文字说明交给 runtime_error。
    Sequence3DException(Sequence3DErrorCode code, const std::string& message)
        : std::runtime_error(message), code_(code)
    {
    }

 // 返回异常分类，不分配内存且不会抛出新异常。
    Sequence3DErrorCode code() const noexcept { return code_; }

private:
 // 与异常文本并存的机器可读错误类别。
    Sequence3DErrorCode code_;
};

 // 三维序列处理阶段，用于进度显示和取消后的状态恢复。
enum class Sequence3DPhase
{
 // 尚未开始处理，进度对象的初始状态。
    Idle,
 // 正在读取并验证双目标定参数。
    LoadingCalibration,
 // 正在将左参考 POI 匹配到右参考图。
    MatchingReference,
 // 正在追踪左相机从参考图到各当前帧的二维运动。
    TrackingLeft,
 // 正在以左参考 POI 为基准追踪右相机各当前帧的二维运动。
    TrackingRight,
 // 正在把已获得的左右当前点重建为三维点和三维位移。
    Reconstructing,
 // 全部帧已成功发布或保存在结果中。
    Finished,
 // 因可报告错误而提前停止。
    Failed,
 // 调用方取消请求已被处理流程观察到。
    Canceled,
};

 // 三维算法的原子进度计数器集合。
 // 每个阶段独立记录总任务数、已完成数量和状态，避免 UI 只能看到一个模糊总进度。
struct Sequence3DProgress
{
 // 当前全局阶段以整数原子量保存，便于跨线程的 UI 轮询。
    std::atomic<int> phase{static_cast<int>(Sequence3DPhase::Idle)};
 // 左参考到右参考的二维匹配进度。
    dic::common::DicProgress referenceStereo;
 // 左相机时间序列二维跟踪进度。
    dic::common::DicProgress leftTracking;
 // 右相机时间序列二维跟踪进度。
    dic::common::DicProgress rightTracking;
 // 参考/当前三角化候选点的汇总进度。
    dic::common::DicProgress reconstruction;
};

 // 双目标定参数。
 // translation 的单位与标定板物理尺寸相同，因此三角化点和位移也继承该单位。
struct StereoCalibrationData
{
 // 左相机内参矩阵 K1。
    cv::Mat cameraMatrixLeft;
 // 左相机镜头畸变系数 D1。
    cv::Mat distortionLeft;
 // 右相机内参矩阵 K2。
    cv::Mat cameraMatrixRight;
 // 右相机镜头畸变系数 D2。
    cv::Mat distortionRight;
 // 从左相机坐标系旋转到右相机坐标系的外参 R。
    cv::Mat rotation;
 // 与 rotation 配对的相对平移向量 T，也是重建尺度的来源。
    cv::Mat translation;
 // 标定时使用的图像像素尺寸，必须与参考图一致。
    cv::Size imageSize;
 // translation 的物理单位文本，用于解释最终点坐标和位移的单位。
    std::string unit;
};

 // 3D 位移梯度投影使用的应变测度。
enum class Sequence3DStrainType
{
    // 小应变张量（位移梯度的对称部分），适用于小转角、小变形假设。
    Cauchy,
    // Green-Lagrange 应变，保留位移梯度的二次项以描述有限变形。
    GreenLagrange,
    DisplacementOnly,
};

 // 应变后处理参数在整个序列内保持不变，并随完成的结果保存。
struct Sequence3DStrainParameters
{
    // 输出应变的定义；结果分量均为无量纲量。
    Sequence3DStrainType type = Sequence3DStrainType::GreenLagrange;
    // 参考三维坐标中的邻域半径，单位与标定平移和三维点坐标相同；有效范围为 1 到 100。
    int windowRadius = 20;
};

 // 三维算法使用的两套二维跟踪参数。
 // referenceStereo 用于左参考到右参考的匹配，temporal 用于左右相机的时间序列跟踪。
struct Sequence3DParameters
{
 // 左参考图到右参考图的跨相机匹配参数。
    dic::tracking2d::Tracking2DParameters referenceStereo;
 // 左右相机各自在时间序列中跟踪当前帧的参数。
    dic::tracking2d::Tracking2DParameters temporal;
 // 参考三维坐标中的局部应变拟合参数。
    Sequence3DStrainParameters strain;
};

 // 单个 POI 的参考状态结果。
 // referencePoint 是双目三角化后的参考三维坐标。
struct Sequence3DReferencePointResult
{
 // pointIndex 是贯穿所有阶段的稳定 POI 编号。
    std::size_t pointIndex = 0;
 // 左参考图中的原始像素坐标。
    cv::Point2d leftReferencePoint = invalidPoint2d();
 // 左参考到右参考的二维匹配结果。
    dic::tracking2d::Tracking2DPointResult stereoMatch;
 // 右参考图中的匹配像素坐标。
    cv::Point2d rightReferencePoint = invalidPoint2d();
 // 校正左相机坐标系中的参考三维点。
    cv::Point3d referencePoint = invalidPoint3d();
 // 参考左右像素是否匹配成功。
    bool referenceStereoValid = false;
 // 参考左右点经过三角化后是否得到有效三维点。
    bool reference3DValid = false;
 // 首个使该参考 POI 不可用于后续三维位移计算的原因。
    Sequence3DPointFailureReason failureReason =
        Sequence3DPointFailureReason::None;
};

 // 参考状态的汇总统计和所有 POI 结果。
struct Sequence3DReferenceResult
{
 // 按左参考点原始顺序保存的全部参考 POI 结果。
    std::vector<Sequence3DReferencePointResult> points;
 // 成功取得右参考二维匹配的 POI 数量。
    std::size_t referenceStereoValidPoints = 0;
 // 已成功重建参考三维点的 POI 数量。
    std::size_t reference3DValidPoints = 0;
};

 // 一个 POI 的已选应变测度。默认值表示没有有效应变。
struct Sequence3DStrainResult
{
    // 正向 x 方向的法向应变分量，单位为无量纲。
    double ex = 0.0;
    // 正向 y 方向的法向应变分量，单位为无量纲。
    double ey = 0.0;
    // 正向 z 方向的法向应变分量，单位为无量纲。
    double ez = 0.0;
    // xy 平面的张量剪切应变分量（工程剪切量的一半）。
    double exy = 0.0;
    // yz 平面的张量剪切应变分量（工程剪切量的一半）。
    double eyz = 0.0;
    // zx 平面的张量剪切应变分量（工程剪切量的一半）。
    double ezx = 0.0;
    // 六个分量均由足够邻点拟合且为有限值时为 true；无效时分量保持默认值。
    bool valid = false;
};

 // 单个 POI 在一个当前帧中的完整结果。
struct Sequence3DPointResult
{
 // 与参考结果一致的 POI 编号。
    std::size_t pointIndex = 0;
 // 左右相机分别跟踪得到的二维当前点。
    dic::tracking2d::Tracking2DPointResult leftTracking;
    dic::tracking2d::Tracking2DPointResult rightTracking;
 // 当前帧三角化得到的三维坐标。
    cv::Point3d currentPoint = invalidPoint3d();
 // currentPoint - referencePoint，坐标系为校正后的左相机坐标系。
    cv::Point3d displacement = invalidPoint3d();
 // 两个相机的二维跟踪是否成功。
    bool leftTrackingValid = false;
    bool rightTrackingValid = false;
 // 当前帧左右像素是否已重建为有效三维点。
    bool current3DValid = false;
 // 当前三维点与参考三维点是否足以形成有效位移。
    bool displacementValid = false;
 // 由参考空间局部位移拟合得到的应变；不影响位移有效性或失败原因。
    Sequence3DStrainResult strain;
 // 当前帧中该 POI 的失败归因，便于调用方区分跟踪和几何问题。
    Sequence3DPointFailureReason failureReason =
        Sequence3DPointFailureReason::None;
};

 // 一个当前图像帧的结果，包括所有 POI 和计数统计。
struct Sequence3DFrameResult
{
 // 二维跟踪器使用的当前帧编号，不是 results 向量的下标。
    int frameIndex = 0;
 // 该帧左图的可选源路径；内存输入时可能为空。
    std::string leftImagePath;
 // 该帧右图的可选源路径；内存输入时可能为空。
    std::string rightImagePath;
 // 按原始左参考 POI 顺序回填的当前帧点结果。
    std::vector<Sequence3DPointResult> points;
 // current3DValid 为真的点数，用于快速评估当前帧重建质量。
    std::size_t current3DValidPoints = 0;
 // displacementValid 为真的点数，用于快速评估可用位移覆盖率。
    std::size_t displacementValidPoints = 0;
};

struct Sequence3DResult;

 // 当前帧持久化后交付完整帧和已确定的参考结果，供流式显示。
using Sequence3DFrameFinishedCallback =
    std::function<void(const Sequence3DResult&, const Sequence3DFrameResult&)>;

 // 一次完整序列分析的返回值。
struct Sequence3DResult
{
 // 左参考图尺寸，供结果消费者校验像素坐标所属图像。
    cv::Size leftReferenceSize;
 // 右参考图尺寸，正常流程中应与左参考图一致。
    cv::Size rightReferenceSize;
 // 从标定文件继承的物理单位，适用于参考点和位移。
    std::string calibrationUnit;
 // 完成该次分析所使用的应变参数快照。
    Sequence3DStrainParameters strainParameters;
 // 整个序列共享的一次参考双目匹配与三维重建结果。
    Sequence3DReferenceResult reference;
 // 已选择缓存到内存中的逐帧结果；流式模式下可为空。
    std::vector<Sequence3DFrameResult> frames;
};

 // 三维序列算法的输入请求。
 // 可以使用内存中的 frame 向量，也可以使用按索引读取图像的 loader 模式，二者不能混用。
struct Sequence3DRequest
{
 // 同步采集的左相机参考图，也是左侧时间跟踪的模板图。
    cv::Mat leftReferenceImage;
 // 同步采集的右相机参考图，也是右侧时间跟踪的模板图。
    cv::Mat rightReferenceImage;
 // 内存模式下按时间顺序提供的左相机当前帧。
    std::vector<cv::Mat> leftFrames;
 // 内存模式下与 leftFrames 一一同步的右相机当前帧。
    std::vector<cv::Mat> rightFrames;
 // 左帧来源路径，仅用于回填到结果元数据。
    std::vector<std::string> leftFramePaths;
 // 右帧来源路径，仅用于回填到结果元数据。
    std::vector<std::string> rightFramePaths;
 // 加载器模式下的成对当前帧数量；内存模式中由帧向量长度决定。
    std::size_t frameCount = 0;
 // 按零基索引按需读取左当前帧的函数。
    std::function<cv::Mat(std::size_t)> leftFrameLoader;
 // 按零基索引按需读取右当前帧的函数，必须与左加载器同时提供。
    std::function<cv::Mat(std::size_t)> rightFrameLoader;
 // 左参考点；其顺序决定所有结果向量的稳定顺序。
    std::vector<cv::Point2d> leftReferencePoints;
 // OpenCV 标定文件路径，提供双目内外参和可选单位。
    std::string calibrationFilePath;
 // 跨相机参考匹配与时间跟踪使用的二维算法参数。
    Sequence3DParameters parameters;
 // 可选取消令牌，算法在阶段和大批量循环之间主动检查它。
    std::shared_ptr<dic::common::DicCancellationToken> cancellationToken;
 // 可选进度对象，调用方可从其他线程轮询各子阶段状态。
    Sequence3DProgress* progress = nullptr;
    std::shared_ptr<ResultFrameStore> resultFrameStore; // 可选三维结果帧存储，供流式持久化每个已装配完成的帧。
 // 可选逐帧回调，适合边计算边显示或写盘的流式消费方式。
    Sequence3DFrameFinishedCallback frameFinished;
 // 为真时回调后的帧还会保存在最终 result.frames 中。
    bool storeFramesInMemory = true;
    // Optional early rejection based on sparse reference features.
    bool rejectOnSparseStereoCheck = true;
};

} // namespace dic::sequence3d
