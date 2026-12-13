#pragma once

#include "algorithm/third_party/eigen/Eigen/QR"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace dic::common {

// Refit only when a small minority of observations disagree with a local
// affine field. An outlying target itself remains invalid for strain.
template<typename Design, typename Observations, typename Coefficients>
bool fitLocalDisplacement(Design& design, Observations& observations,
                          Eigen::Index targetRow, Eigen::Index minimumNeighbors,
                          std::vector<double>& scratch, Coefficients& coefficients)
{
    using Scalar = typename Design::Scalar;
    using Index = Eigen::Index;
    Eigen::ColPivHouseholderQR<Design> qr(design);
    if (qr.rank() != design.cols())
        return false;
    coefficients = qr.solve(observations);
    if (!coefficients.allFinite())
        return false;

    const Index count = design.rows();
    if (count <= minimumNeighbors)
        return true;

    const auto squaredResidual = [&](Index row) {
        return (observations.row(row) - design.row(row) * coefficients).squaredNorm();
    };
    double squaredSum = 0.0;
    double squaredMax = 0.0;
    for (Index row = 0; row < count; ++row) {
        const double squared = squaredResidual(row);
        squaredSum += squared;
        squaredMax = std::max(squaredMax, squared);
    }

    const double scale = observations.cwiseAbs().maxCoeff();
    const double resolution = 32.0 * std::numeric_limits<Scalar>::epsilon()
        * std::max(1.0, scale);
    if (squaredMax <= resolution * resolution
        || squaredMax <= 6.25 * squaredSum / count) {
        return true;
    }

    scratch.resize(static_cast<std::size_t>(count));
    for (Index row = 0; row < count; ++row)
        scratch[static_cast<std::size_t>(row)] = std::sqrt(squaredResidual(row));
    const auto middle = scratch.begin() + count / 2;
    std::nth_element(scratch.begin(), middle, scratch.end());
    const double median = *middle;
    for (double& residual : scratch)
        residual = std::abs(residual - median);
    std::nth_element(scratch.begin(), middle, scratch.end());
    const double cutoff = median + 5.0 * std::max(resolution, 1.4826 * *middle);
    if (targetRow < 0 || squaredResidual(targetRow) > cutoff * cutoff)
        return false;

    Index retained = 0;
    for (Index row = 0; row < count; ++row) {
        if (squaredResidual(row) > cutoff * cutoff)
            continue;
        if (retained != row) {
            design.row(retained) = design.row(row);
            observations.row(retained) = observations.row(row);
        }
        ++retained;
    }
    if (retained == count)
        return true;
    if (retained < minimumNeighbors || count - retained > count / 4)
        return false;

    const Index columns = design.cols();
    design.conservativeResize(retained, columns);
    observations.conservativeResize(retained, observations.cols());
    qr.compute(design);
    if (qr.rank() != columns)
        return false;
    coefficients = qr.solve(observations);
    return coefficients.allFinite();
}

} // namespace dic::common
