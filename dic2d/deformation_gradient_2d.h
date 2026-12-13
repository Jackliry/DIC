#pragma once

#include <cmath>

namespace dic::common {

struct DeformationGradient2D
{
    double xx = 1.0;
    double xy = 0.0;
    double yx = 0.0;
    double yy = 1.0;

    static DeformationGradient2D identity()
    {
        return {};
    }

    bool isFinite() const
    {
        return std::isfinite(xx) && std::isfinite(xy)
            && std::isfinite(yx) && std::isfinite(yy);
    }
};

inline DeformationGradient2D compose(const DeformationGradient2D& left,
                                     const DeformationGradient2D& right)
{
    DeformationGradient2D output;
    output.xx = left.xx * right.xx + left.xy * right.yx;
    output.xy = left.xx * right.xy + left.xy * right.yy;
    output.yx = left.yx * right.xx + left.yy * right.yx;
    output.yy = left.yx * right.xy + left.yy * right.yy;
    return output;
}

} // namespace dic::common
