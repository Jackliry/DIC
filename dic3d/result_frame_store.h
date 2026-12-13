#pragma once

#include <cstddef>
#include <string>

namespace dic::sequence3d {

struct Sequence3DFrameResult;

// 3D 帧结果的顺序写入接口，用于长序列流式持久化而不必保留全部帧在内存中。
// 实现应把 frameOffset 作为稳定的零基帧编号保存；同一次序列中通常按递增顺序调用，
// 但是否允许覆盖或跳过编号由具体存储实现决定，调用方不能据此推断已自动补齐缺帧。
class ResultFrameStore
{
public:
    virtual ~ResultFrameStore() = default;

    // 以零基时间偏移保存一份完整 3D 帧。
    // 成功返回 true；失败返回 false，并在 errorMessage 非空时写入可读诊断文本。
    // frame 只在调用期间借用，实现在返回前必须完成复制或持久化，不能保存悬空引用。
    // 接口本身不保证线程安全，除非具体实现另有声明。
    virtual bool append(std::size_t frameOffset,
                        const Sequence3DFrameResult& frame,
                        std::string* errorMessage) = 0;
};

} // namespace dic::sequence3d
