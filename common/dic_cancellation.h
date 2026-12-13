#pragma once

#include <atomic>
#include <exception>

namespace dic::common {

// 由深层算法循环抛出的取消信号；调用方可将其与计算失败区分并保留已发布的部分结果。
class DicCanceledException final : public std::exception
{
public:
    // 返回固定的英文异常标识；不会访问外部状态，也不会抛出新的异常。
    const char* what() const noexcept override
    {
        return "DIC operation canceled";
    }
};

// 线程安全的协作式取消令牌，调用方请求取消，计算线程在循环边界主动轮询。
class DicCancellationToken
{
public:
    // 发布取消请求；该操作只设置标志，不会强制中断正在执行的线程。
    void requestCancel()
    {
        canceled_.store(true, std::memory_order_release);
    }

    // 清除取消标志，使同一个令牌可以在新的计算任务开始前复用。
    void reset()
    {
        canceled_.store(false, std::memory_order_release);
    }

    // 读取当前取消状态；调用方应在循环边界主动轮询，而不是依赖线程强杀。
    bool isCancellationRequested() const
    {
        return canceled_.load(std::memory_order_acquire);
    }

private:
    std::atomic_bool canceled_{false}; // 取消请求的唯一共享状态，初始为未取消。
};

// 支持可选令牌：空指针按“未取消”处理，调用点无需重复写空值判断。
inline bool isCancellationRequested(const DicCancellationToken* token)
{
    return token && token->isCancellationRequested();
}

} // namespace dic::common
