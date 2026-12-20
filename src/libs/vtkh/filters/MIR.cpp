#include "MIR.hpp"

#include <viskores/cont/ArrayCopy.h>
#include <viskores/filter/contour/MIRFilter.h>

namespace vtkh
{

namespace detail
{

bool
isMaterial(std::string matset_name, std::string field_name)
{

  // Create the substring to search for
  std::string searchString = matset_name + "_";

  // Check if the fieldName contains the searchString
  if (field_name.find(searchString) != std::string::npos) {
      return true;
  }
  return false;
}

}//end detail

MIR::MIR()
{

}

MIR::~MIR()
{

}

void
MIR::SetMatSetFields(const std::string &lengths_name,
                     const std::string &offsets_name,
                     const std::string &ids_name,
                     const std::string &vfs_name)
{
  m_lengths_name = lengths_name;
  m_offsets_name = offsets_name;
  m_ids_name = ids_name;
  m_vfs_name = vfs_name;
}

void
MIR::SetOutputName(const std::string output_name)
{
  m_output_name = output_name;
}

void 
MIR::SetErrorScaling(const double error_scaling)
{
  m_error_scaling = error_scaling;
}

void 
MIR::SetScalingDecay(const double scaling_decay)
{
  m_scaling_decay = scaling_decay;
}

void 
MIR::SetIterations(const int iterations)
{
  m_iterations = iterations;
}

void 
MIR::SetMaxError(const double max_error)
{
  m_max_error = max_error;
}

void
MIR::PreExecute()
{
  Filter::PreExecute();
  Filter::CheckForRequiredField(m_lengths_name);
  Filter::CheckForRequiredField(m_offsets_name);
  Filter::CheckForRequiredField(m_ids_name);
  Filter::CheckForRequiredField(m_vfs_name);
}

void
MIR::PostExecute()
{
  Filter::PostExecute();
}

void MIR::DoExecute()
{
  this->m_output = new DataSet();
  const int num_domains = this->m_input->GetNumberOfDomains();
  //set fake discret color table
  viskores::Range ids_range = this->m_input->GetGlobalRange(m_ids_name).ReadPortal().Get(0);

  for(int i = 0; i < num_domains; ++i)
  {
    viskores::Id domain_id;
    viskores::cont::DataSet dom;
    this->m_input->GetDomain(i, dom, domain_id);

    // PreExecute only checks that the matset fields exist in some domain:
    // skip domains without a matset, like other filters skip domains
    // without their field
    if(!dom.HasField(m_lengths_name) ||
       !dom.HasField(m_offsets_name) ||
       !dom.HasField(m_ids_name) ||
       !dom.HasField(m_vfs_name))
    {
      continue;
    }

    // Viskores' MIRFilter requires the volume fractions as
    // ArrayHandle<viskores::FloatDefault>, which is float32 if Viskores was
    // built without Viskores_USE_DOUBLE_PRECISION: convert them if needed.
    const viskores::cont::Field vfs_field = dom.GetField(m_vfs_name);
    viskores::cont::ArrayHandle<viskores::FloatDefault> vfs_float_default;
    viskores::cont::ArrayCopyShallowIfPossible(vfs_field.GetData(), vfs_float_default);
    dom.AddField(viskores::cont::Field(m_vfs_name, vfs_field.GetAssociation(), vfs_float_default));

    viskores::filter::contour::MIRFilter mir;
    mir.SetLengthCellSetName(m_lengths_name);
    mir.SetPositionCellSetName(m_offsets_name);
    mir.SetIDWholeSetName(m_ids_name);
    mir.SetVFWholeSetName(m_vfs_name);
    mir.SetErrorScaling(viskores::Float64(m_error_scaling));
    mir.SetScalingDecay(viskores::Float64(m_scaling_decay));
    mir.SetMaxIterations(viskores::IdComponent(m_iterations));
    mir.SetMaxPercentError(viskores::Float64(m_max_error));

    viskores::cont::DataSet output = mir.Execute(dom);

    //cast and call error if cellMat stays as ints
    viskores::cont::UnknownArrayHandle float_field = output.GetField("cellMat").GetDataAsDefaultFloat();
    viskores::cont::Field::Association field_assoc = output.GetField("cellMat").GetAssociation();
    viskores::cont::Field matset_field(m_output_name, field_assoc, float_field);
    output.AddField(matset_field);
    this->m_output->AddDomain(output, i);
//    this->m_output->AddDomain(dom, i); //original data
  }
}

std::string
MIR::GetName() const
{
  return "vtkh::MIR";
}

} //  namespace vtkh
