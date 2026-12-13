#pragma once

#include <atomic>
#include <cstdint>

namespace dic::common {

// 可由工作线程更新、UI 线程轮询的原子进度快照。
struct DicProgress
{
    // 状态机区分尚未开始、运行、正常结束、失败和取消，避免 UI 将取消显示为失败。
    enum State {
        // 尚未开始发布该阶段的工作量。
        Idle = 0,
        // 阶段正在执行，completed 可以持续增加。
        Running = 1,
        // 阶段已正常完成，completed 通常等于 total。
        Finished = 2,
        // 阶段因不可恢复错误终止，具体原因由调用方异常或日志提供。
        Failed = 3,
        // 阶段响应取消令牌而停止，不应被界面当作普通失败。
        Canceled = 4,
    };

    std::atomic<std::uint64_t> total{0}; // 当前阶段预期完成的总工作单元数。
    std::atomic<std::uint64_t> completed{0}; // 已完成的工作单元数，可由多个线程累加。
    std::atomic<int> state{Idle}; // State 枚举的原子存储值。
};

} // namespace dic::common
