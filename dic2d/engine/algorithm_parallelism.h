#pragma once

#include <algorithm>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace opencorr::internal
{
// 返回算法实例使用的工作线程数。
// 启用 OpenMP 时依据进程可见的逻辑处理器数量计算，并至少保留一个工作线程；
// 当前策略预留一个逻辑核心给 UI/调度。未启用 OpenMP 时固定返回 1，调用方无需
// 在条件编译分支中单独处理线程池大小。
inline int algorithmPartitionCount() noexcept
{
#ifdef _OPENMP
    return std::max(1, omp_get_num_procs() - 1);
#else
    return 1;
#endif
}

inline int algorithmWorkerCount() noexcept
{
#ifdef _OPENMP
    return std::min(omp_get_max_threads(), algorithmPartitionCount());
#else
    return 1;
#endif
}
} // namespace opencorr::internal
