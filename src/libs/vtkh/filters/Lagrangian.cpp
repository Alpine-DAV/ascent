#include <iostream>
#include <vtkh/viskores_filters/viskoresLagrangian.hpp>
#include <vtkh/filters/Lagrangian.hpp>
#include <vtkh/vtkh.hpp>
#include <vtkh/Error.hpp>
#include <viskores/cont/ArrayCopy.h>
#include <viskores/filter/flow/Lagrangian.h>
#include <viskores/Particle.h>

namespace vtkh
{

Lagrangian::Lagrangian()
{
}

Lagrangian::~Lagrangian()
{

}

void
Lagrangian::SetField(const std::string &field_name)
{
  m_field_name = field_name;
}

void
Lagrangian::SetStepSize(const double &step_size)
{
  m_step_size = step_size;
}

void
Lagrangian::SetWriteFrequency(const int &write_frequency)
{
  m_write_frequency = write_frequency;
}

void
Lagrangian::SetCustomSeedResolution(const int &cust_res)
{
	m_cust_res = cust_res;
}

void
Lagrangian::SetSeedResolutionInX(const int &x_res)
{
	m_x_res = x_res;
}

void
Lagrangian::SetSeedResolutionInY(const int &y_res)
{
	m_y_res = y_res;
}
void
Lagrangian::SetSeedResolutionInZ(const int &z_res)
{
	m_z_res = z_res;
}

void 
Lagrangian::SetCycle(const int &cycle)
{
	m_cycle = cycle;
}

void
Lagrangian::SetBasisParticles(const viskores::cont::ArrayHandle<viskores::Particle> &basisParticles)
{
	m_basis_particles = basisParticles;
}

void
Lagrangian::SetBasisParticlesOriginal(const viskores::cont::ArrayHandle<viskores::Particle> &basisParticlesOriginal)
{
	m_basis_particles_original = basisParticlesOriginal;
}

void
Lagrangian::SetBasisParticleValidity(const viskores::cont::ArrayHandle<viskores::Id> &basisParticleValidity)
{
	m_basis_particle_validity = basisParticleValidity;
}

viskores::cont::ArrayHandle<viskores::Particle>
Lagrangian::GetBasisParticles()
{
	return m_basis_particles;
}

viskores::cont::ArrayHandle<viskores::Particle>
Lagrangian::GetBasisParticlesOriginal()
{
	return m_basis_particles_original;
}

viskores::cont::ArrayHandle<viskores::Id>
Lagrangian::GetBasisParticleValidity()
{
	return m_basis_particle_validity;
}




void Lagrangian::PreExecute()
{
  Filter::PreExecute();
  Filter::CheckForRequiredField(m_field_name);
}

void Lagrangian::PostExecute()
{
  Filter::PostExecute();
}

void Lagrangian::DoExecute()
{
  viskoresLagrangian lagrangianFilter;

  this->m_output = new DataSet();
  int cycle = this->m_input->GetCycle();

  const int num_domains = this->m_input->GetNumberOfDomains();
  for(int i = 0; i < num_domains; ++i)
  {
    viskores::Id domain_id;
    viskores::cont::DataSet dom;
    this->m_input->GetDomain(i, dom, domain_id);
    if(dom.HasField(m_field_name))
    {
      // any 3-component float32 or float64 vector field, in any storage
      // (e.g., interleaved, SOA or runtime Vec), is converted below
      auto field = dom.GetField(m_field_name).GetData();
      if(field.GetNumberOfComponentsFlat() != 3 ||
         (!field.IsBaseComponentType<viskores::Float32>() &&
          !field.IsBaseComponentType<viskores::Float64>()))
      {
        throw Error("Vector field for Lagrangian analysis must have 3 float32 or float64 components");
      }

      // Viskores' Lagrangian filter requires the vector field as
      // ArrayHandle<viskores::Vec3f>, with viskores::FloatDefault components
      // (float32 if Viskores was built without
      // Viskores_USE_DOUBLE_PRECISION): convert it if needed.
      viskores::cont::ArrayHandle<viskores::Vec3f> field_float_default;
      viskores::cont::ArrayCopyShallowIfPossible(field, field_float_default);
      dom.AddField(viskores::cont::Field(m_field_name,
                                         dom.GetField(m_field_name).GetAssociation(),
                                         field_float_default));
    }
    else
    {
      throw Error("Domain does not contain specified vector field for Lagrangian analysis.");
    }

    viskores::cont::DataSet extractedBasis = lagrangianFilter.Run(dom,
                                                              m_field_name,
                                                              m_step_size,
                                                              m_write_frequency,
                                                              m_cycle,
                                                              m_cust_res,
                                                              m_x_res,
                                                              m_y_res,
                                                              m_z_res,
							      m_basis_particles,
							      m_basis_particles_original,
							      m_basis_particle_validity);

    m_output->AddDomain(extractedBasis, domain_id);
  }
}

std::string
Lagrangian::GetName() const
{
  return "vtkh::Lagrangian";
}

} //  namespace vtkh
