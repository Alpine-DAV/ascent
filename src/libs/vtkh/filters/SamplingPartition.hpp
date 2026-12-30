#ifndef VTK_H_SAMPLING_PARTITION_HPP
#define VTK_H_SAMPLING_PARTITION_HPP

#include <vtkh/vtkh_exports.h>

#include <viskores/Types.h>

#include <array>
#include <vector>

namespace vtkh
{
namespace detail
{

using SamplingPoint = viskores::Vec<viskores::Float64, 3>;

struct SamplingRectilinearGrid
{
  std::vector<double> x;
  std::vector<double> y;
  std::vector<double> z;
};

// Spatial partition adapted from VisIt's avtPosCMFEAlgorithm::SpatialPartition.
// The VTK/avt inputs and interval tree are replaced by Viskores point
// arrays and explicit leaf bounds. The split selection itself remains in the
// copied SPBoundary implementation in SamplingPartition.cpp.
class VTKH_API SpatialPartition
{
public:
  SpatialPartition();
  ~SpatialPartition();

  void CreatePartition(const std::vector<SamplingPoint> &desiredPoints,
                       const std::vector<SamplingRectilinearGrid> &desiredRGrids,
                       const std::vector<SamplingPoint> &cellCenters,
                       double *bounds);

  int GetProcessor(const double *pt) const;
  int GetProcessorForBounds(const double *bounds) const;
  void GetProcessorList(const double *bounds, std::vector<int> &list) const;
  void GetProcessorBoundaries(const double *bounds,
                              std::vector<int> &list,
                              std::vector<double> &db) const;
  const std::vector<std::array<double, 6>> &GetBoundaries() const;

private:
  std::vector<std::array<double, 6>> m_boundaries;
};

}
}

#endif
