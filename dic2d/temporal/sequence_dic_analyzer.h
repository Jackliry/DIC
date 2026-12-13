#pragma once

// @file sequence_dic_analyzer.h
// @brief 序列二维 DIC 的数据模型、匹配器接口和状态分析器。
//
// 一帧处理先尝试首帧绝对匹配；绝对匹配不满足阈值且存在可信上一帧时，
// 再尝试上一帧增量补救。成功结果才会更新测点状态并参与后续传播，
// 每个测点的状态彼此独立。取消请求由匹配器协作检查，分析器将其视为整帧失败。

#include "algorithm/common/dic_cancellation.h"
#include "algorithm/dic2d/deformation_gradient_2d.h"
#include "algorithm/common/dic_progress.h"

#include <opencv2/core.hpp>

#include <cstddef>
#include <functional>
#include <vector>

namespace seqdic
{

// @brief 序列 DIC 的固定算法参数。
// 构造分析器时复制该配置；一次分析开始后不应并发修改同一配置对象。
struct SequenceConfig
{
    // 子区半径（像素）；正方形边长为 2 * subset_radius + 1，调用方应传入非负值。
    // 例如半径为 12 时，子区大小为 25 x 25 像素；过大半径可能使边界处测点不可用。
    int subset_radius = 12;

    // 零均值归一化互相关（ZNCC）阈值，通常位于 [-1, 1]。匹配结果达到该值才算成功；
    // 低于阈值的首帧结果会触发上一帧补救（前提是存在可信历史状态）。
    double zncc_threshold = 0.8;
    bool estimate_frame_translation = false;
    bool use_local_displacement_tracking = false;
    bool refine_local_displacement_tracking = false;
    int initial_search_radius = 0;
    bool reacquire_lost_points = false;
};

// @brief 单个测点在当前帧使用的匹配路径。
enum class MatchMode
{
    // 首帧绝对匹配成功，位移相对于固定首帧。
    FirstFrame,

    // 首帧匹配失败后，使用可信上一帧做增量补救。
    PreviousFrameRescue,

    // 首帧和上一帧路径均未得到可接受结果，或点被取消跳过。
    Failed
};

// @brief 一次绝对或增量匹配的结果。
// displacement 的参考帧由调用路径决定，deformationGradient 为对应的形函数，
// zncc 保留原始相关系数；success 由实现依据阈值和数值有效性设置。
struct MatchResult
{
    // 像素位移。absolute 表示首帧到当前帧的总位移，incremental 表示
    // 上一帧到当前帧的局部增量；失败结果通常保留零值或实现提供的诊断值。
    cv::Point2d displacement{0.0, 0.0};

    // 与 displacement 同一参考关系下的二维形函数梯度。
    dic::common::DeformationGradient2D deformationGradient;

    // ZNCC 相关系数，通常位于 [-1, 1]，越接近 1 表示越相似。
    double zncc = -1.0;

    // 匹配是否成功；调用方仍应同时检查位移、ZNCC 和形函数是否有限。
    bool success = false;

    // 创建首帧参考下的绝对位移结果。
    // displacement 为首帧到当前帧的总位移，zncc 为本次匹配质量。
    static MatchResult absolute(cv::Point2d displacement, double zncc);

    // 创建上一帧参考下的增量位移结果。
    // displacement 为上一帧到当前帧的局部增量，分析器负责与历史状态合成。
    static MatchResult incremental(cv::Point2d displacement, double zncc);

    // 创建失败结果；zncc 可保留底层返回的诊断值，默认 -1 表示没有有效结果。
    static MatchResult failure(double zncc = -1.0);
};

// @brief 单个测点在整个序列中的可变状态。
// initial_position 固定为首帧坐标；其余字段只在匹配成功时前进。
// 失败时保留最后可信空间状态，并将 has_successful_previous 置为 false，
// 因而下一帧不会把失败帧当作增量补救的参考。
struct PointState
{
    // 首帧中的测点坐标，也是累计位移的零点；初始化后不再改变。
    cv::Point2d initial_position{0.0, 0.0};

    // 最近一次成功匹配后的图像坐标，通常满足
    // current_position = initial_position + total_displacement。
    cv::Point2d current_position{0.0, 0.0};

    // 首帧到当前帧的累计位移；首帧路径直接覆盖，增量补救路径累加局部位移。
    cv::Point2d total_displacement{0.0, 0.0};

    // 最近一次成功帧的绝对位移，用于构造下一次首帧搜索的初值。
    cv::Point2d previous_absolute_displacement{0.0, 0.0};

    // 首帧到当前帧的累计形函数梯度；增量成功时由分析器与历史梯度复合。
    dic::common::DeformationGradient2D total_deformation_gradient;

    // 最近一次匹配的 ZNCC；初始化为 1.0 表示首帧与自身的参考关系。
    double previous_zncc = 1.0;

    // 是否存在可用于增量补救的可信上一帧；初始化为 false。
    bool has_successful_previous = false;
};




struct FramePointResult
{
    // 输出所属帧的序号；具体起始值由调用方定义。
    int frame_index = 0;
    // 测点在 initialize() 传入数组中的稳定索引。
    std::size_t point_index = 0;
    // 测点在首帧中的原始坐标。
    cv::Point2d initial_position{0.0, 0.0};
    // 本帧处理后保留的最近可信图像坐标；失败时仍是上一成功坐标。
    cv::Point2d current_position{0.0, 0.0};
    // 本帧处理后保留的首帧到当前位置的累计位移。
    cv::Point2d total_displacement{0.0, 0.0};
    // 本次匹配返回的 ZNCC；失败时可用于诊断失败原因。
    double zncc = -1.0;
    // 本次使用的路径：首帧、上一帧补救或失败。
    MatchMode mode = MatchMode::Failed;
    // 本次是否通过匹配器的成功判定。
    bool success = false;
};

// @brief 混合匹配器返回的内部结果，携带可直接写回分析器状态的信息。
struct HybridFramePointMatch
{
    // 在输入 states 中的索引；结果数组可按该索引并行写回。
    std::size_t point_index = 0;
    // 产生结果的匹配路径。
    MatchMode mode = MatchMode::Failed;
    // 底层匹配结果，失败时保留 ZNCC 等诊断字段。
    MatchResult match = MatchResult::failure();
    // 首帧到当前帧的累计位移；仅 success 为 true 时可用于更新状态。
    cv::Point2d total_displacement{0.0, 0.0};
    // 匹配后的图像坐标；失败时为输入状态中的最近可信位置。
    cv::Point2d current_position{0.0, 0.0};
    // 是否允许分析器提交本次位移和形函数。
    bool success = false;
};

// 每处理完一个点调用一次的轻量回调；回调应自行保证线程安全且不抛出异常。
using PointCompletionCallback = std::function<void()>;

// @brief 序列匹配器的抽象接口。
// 该接口隔离具体算法与状态流程；实现可以使用 OpenCorr、其他 DIC 引擎或测试替身。
// SequenceDicAnalyzer 只持有引用，匹配器对象的生命周期必须长于分析器。
class ISequenceMatcher
{
public:
    virtual ~ISequenceMatcher() = default;

    // @brief 可选的首帧预处理钩子。
    // 分析器在 initialize() 中调用一次；实现可建立参考子区、导数图或图像金字塔缓存。
    // states 只读，预处理失败应抛出异常，取消请求由具体实现自行检查。
    virtual void prepareFirstFrame(
        const cv::Mat& first_frame,
        const std::vector<PointState>& states);

    // @brief 执行所有测点相对于首帧的绝对匹配。
    // 实现应返回与 states 一一对应且顺序一致的结果；displacement 是首帧到当前帧的总位移。
    // 输入图像可由实现自行转换为灰度，但不得修改调用方的 Mat 或 PointState。

    virtual std::vector<MatchResult> matchToFirstFrame(
        const cv::Mat& first_frame,
        const cv::Mat& current_frame,
        const std::vector<PointState>& states) = 0;

    // @brief 使用上一帧对单个测点执行增量补救匹配。
    // 实现通常以 state.current_position 为搜索中心，返回上一帧到当前帧的局部位移。
    // 只有 state.has_successful_previous 为 true 时，调用方才会把结果用于状态更新。
    virtual MatchResult rescueWithPreviousFrame(
        const cv::Mat& previous_frame,
        const cv::Mat& current_frame,
        const PointState& state) = 0;

    // @brief 批量执行上一帧增量补救匹配。
    // 默认实现逐点调用单点接口；高性能实现可共享图像转换、插值器和导数缓存。
    // 返回数量应与 states 相同，顺序也应保持一致；底层异常应转换为失败结果或向上抛出。
    virtual std::vector<MatchResult> rescueWithPreviousFrameBatch(
        const cv::Mat& previous_frame,
        const cv::Mat& current_frame,
        const std::vector<PointState>& states);

    // @brief 是否实现了混合匹配入口。默认 false，分析器会拒绝不支持的匹配器。
    virtual bool supportsHybridFrameMatching() const;

    // @brief 执行一帧的混合匹配（不带进度和取消回调的兼容入口）。
    // 返回结果应覆盖 states 中的每个点；取消时实现应避免提交半帧状态。
    virtual std::vector<HybridFramePointMatch> matchFrameHybrid(
        const cv::Mat& first_frame,
        const cv::Mat& previous_frame,
        const cv::Mat& current_frame,
        const std::vector<PointState>& states);

    // @brief 混合匹配入口，额外报告每个已处理点。
    virtual std::vector<HybridFramePointMatch> matchFrameHybrid(
        const cv::Mat& first_frame,
        const cv::Mat& previous_frame,
        const cv::Mat& current_frame,
        const std::vector<PointState>& states,
        PointCompletionCallback on_point_completed);

    // @brief 混合匹配入口，支持进度通知和协作式取消。
    // 取消时通常抛出 DicCanceledException，由分析器保持上一帧状态不变。
    virtual std::vector<HybridFramePointMatch> matchFrameHybrid(
        const cv::Mat& first_frame,
        const cv::Mat& previous_frame,
        const cv::Mat& current_frame,
        const std::vector<PointState>& states,
        PointCompletionCallback on_point_completed,
        dic::common::DicCancellationToken* cancellation);
};

// @brief 序列图像 DIC 的主控制器。
// 它协调首帧锚定、上一帧失效回退、状态提交和前帧缓存；具体匹配由注入的匹配器完成。
// 每帧流程是：混合匹配 -> 校验结果数量和索引 -> 成功点更新状态 -> 按点索引排序输出 ->
// 提交当前图像为下一帧的 previous_frame。取消或异常时不推进前帧缓存。
// 使用顺序：构造分析器，调用 initialize() 一次，然后对每个变形帧调用 processFrame()。

class SequenceDicAnalyzer
{
public:
    // @brief 构造分析器并复制算法配置。
    // matcher 以引用注入，调用者必须保证其生命周期长于本对象且处理期间不被销毁。
    SequenceDicAnalyzer(SequenceConfig config, ISequenceMatcher& matcher);

    // @brief 设置首帧和测点，必须在第一次 processFrame() 前调用。
    // 首帧会被深拷贝并永久作为参考；同时初始化 PointState，并调用匹配器的首帧预处理。
    // points 的数量和顺序定义后续所有结果的索引，后续帧不能增删测点。
    // 首帧同时作为 previous_frame 保存，但 has_successful_previous 初始为 false，
    // 因而第一张变形图不会错误地走上一帧补救路径。
    void initialize(
        const cv::Mat& first_frame,
        const std::vector<cv::Point2d>& points,
        const std::vector<cv::Point2d>& initialDisplacements = {});



    // @brief 处理一张变形帧；这是分析器的主循环入口，每帧调用一次。
    // 匹配器返回后，分析器先验证结果数量和 point_index，再只提交成功点的位移、形函数和坐标。
    // 失败点保留最后可信空间状态并禁用下一帧增量补救；完成后才推进 previous_frame。
    // 若未 initialize()、输入为空或匹配器不支持混合模式，会抛出异常；取消会抛出取消异常。
    std::vector<FramePointResult> processFrame(
        const cv::Mat& current_frame,
        int frame_index,
        PointCompletionCallback on_point_completed = {},
        dic::common::DicCancellationToken* cancellation = nullptr);

    // @brief 只读访问全部测点的当前状态。
    // 返回引用在下一次 processFrame() 成功提交后会反映新状态；调用方不得修改元素或跨线程并发写入。
    const std::vector<PointState>& states() const;

private:
    // @brief 根据当前 PointState 和本次匹配信息组装不可变的帧级输出快照。
    FramePointResult makeResult(int frame_index,
                                std::size_t point_index,
                                MatchMode mode,
                                const MatchResult& match,
                                bool success) const;

    SequenceConfig config_; // 算法配置的副本，构造后固定。
    ISequenceMatcher& matcher_; // 外部拥有的匹配器引用，分析器不负责释放。
    cv::Mat first_frame_; // 首帧深拷贝，整个序列中保持不变并作为绝对匹配参考。
    cv::Mat previous_frame_; // 最近一次成功提交的帧，供下一帧增量补救使用。
    std::vector<PointState> states_; // 按 point_index 排列的测点状态。
};

} // namespace seqdic
