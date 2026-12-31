#ifndef VTK_H_LIGHT_HPP
#define VTK_H_LIGHT_HPP

#include <viskores/rendering/Camera.h>

namespace vtkh {

// Position of the point light for surface shading: slightly above the camera.
//
// Viskores 1.2 and earlier always placed the light here. Newer versions place
// it at the camera unless we set a position, which changes the shading of all
// surfaces and the camera that the shading based AutoCamera metrics select.
inline viskores::Vec3f_32
DefaultLightPosition(const viskores::rendering::Camera &camera)
{
  return camera.GetPosition() + 2.f * camera.GetViewUp();
}

} // namespace vtkh
#endif
