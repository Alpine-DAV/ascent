#ifndef VTKH_VISKORES_MATRIX_UTILS_HPP
#define VTKH_VISKORES_MATRIX_UTILS_HPP

#include <viskores/Matrix.h>
#include <viskores/Types.h>

namespace vtkh {

// Convert a Float64 transformation matrix to viskores::FloatDefault, which is
// float32 if Viskores was built without Viskores_USE_DOUBLE_PRECISION.
// Viskores APIs such as
// viskores::filter::field_transform::PointTransform::SetTransform take such
// matrices, and viskores::Matrix has no converting constructor.
inline viskores::Matrix<viskores::FloatDefault, 4, 4>
ToFloatDefault(const viskores::Matrix<viskores::Float64, 4, 4> &matrix)
{
  viskores::Matrix<viskores::FloatDefault, 4, 4> result;
  for(viskores::IdComponent row = 0; row < 4; ++row)
  {
    for(viskores::IdComponent col = 0; col < 4; ++col)
    {
      result(row, col) = static_cast<viskores::FloatDefault>(matrix(row, col));
    }
  }
  return result;
}

}//namespace vtkh
#endif
