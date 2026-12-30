
#include <vtkh/filters/Sample.hpp>
#include <vtkh/filters/SamplingPartition.hpp>
#include <vtkh/Error.hpp>
#include <vtkh/viskores_filters/viskoresProbe.hpp>
#include <vtkh/utils/viskores_array_utils.hpp>

#include <limits>

#ifdef VTKH_PARALLEL
#include <viskores/thirdparty/diy/diy.h>
#include <viskores/thirdparty/diy/mpi-cast.h>
#include <viskores/cont/EnvironmentTracker.h>
#include <viskores/cont/DataSetBuilderUniform.h>

#include <mpi.h>
#endif

#include <viskores/cont/Algorithm.h>
#include <viskores/cont/ArrayHandleSOA.h>
#include <viskores/cont/CellSetSingleType.h>
#include <viskores/filter/FieldSelection.h>
#include <viskores/filter/clean_grid/CleanGrid.h>
#include <viskores/filter/entity_extraction/Threshold.h>
#include <viskores/worklet/WorkletMapField.h>
#include <viskores/worklet/WorkletMapTopology.h>
#include <viskores/worklet/DispatcherMapField.h>
#include <viskores/worklet/DispatcherMapTopology.h>

#include <cmath>
#include <algorithm>

/*
reminder:
using Scalar_i32_hnd = viskores::cont::ArrayHandle<viskores::Int32>;
using Scalar_f32_hnd = viskores::cont::ArrayHandle<viskores::Float32>;
using Scalar_f64_hnd = viskores::cont::ArrayHandle<viskores::Float64>;

using Vec2_f32_hnd  = viskores::cont::ArrayHandle<viskores::Vec<viskores::Float32,2>>;
using Vec2_f64_hnd  = viskores::cont::ArrayHandle<viskores::Vec<viskores::Float64,2>>;

using Vec3_f32_hnd  = viskores::cont::ArrayHandle<viskores::Vec<viskores::Float32,3>>;
using Vec3_f64_hnd  = viskores::cont::ArrayHandle<viskores::Vec<viskores::Float64,3>>;

using Vec2_f32    = viskores::Vec<viskores::Float32, 2>;
using Vec3_f32    = viskores::Vec<viskores::Float32, 3>;

using Vec2_f64    = viskores::Vec<viskores::Float64, 2>;
using Vec3_f64    = viskores::Vec<viskores::Float64, 3>;
*/

#define _DEBUG 0

//---------------------------------------------------------------------------//
namespace vtkh
{

//---------------------------------------------------------------------------//
namespace detail
{
class CellBoundsCenter : public viskores::worklet::WorkletVisitCellsWithPoints
{
public:
  using ControlSignature = void(CellSetIn, FieldInPoint, FieldOut);
  using ExecutionSignature = void(_2, _3);

  template <typename InputPointField>
  VISKORES_EXEC void operator()(const InputPointField &points,
                                SamplingPoint &center) const
  {
    SamplingPoint mins(points[0]);
    SamplingPoint maxs(points[0]);
    for(viskores::IdComponent i = 1; i < points.GetNumberOfComponents(); ++i)
    {
      for(viskores::IdComponent axis = 0; axis < 3; ++axis)
      {
        const viskores::Float64 value = points[i][axis];
        mins[axis] = viskores::Min(mins[axis], value);
        maxs[axis] = viskores::Max(maxs[axis], value);
      }
    }
    center = (mins + maxs) / 2.;
  }
};

using SamplingBounds = viskores::Vec<viskores::Float64, 6>;

class CellBounds : public viskores::worklet::WorkletVisitCellsWithPoints
{
public:
  using ControlSignature = void(CellSetIn, FieldInPoint, FieldOut);
  using ExecutionSignature = void(_2, _3);

  template <typename InputPointField>
  VISKORES_EXEC void operator()(const InputPointField &points,
                                SamplingBounds &bounds) const
  {
    for(viskores::IdComponent axis = 0; axis < 3; ++axis)
    {
      bounds[2 * axis] = points[0][axis];
      bounds[2 * axis + 1] = points[0][axis];
    }
    for(viskores::IdComponent i = 1; i < points.GetNumberOfComponents(); ++i)
    {
      for(viskores::IdComponent axis = 0; axis < 3; ++axis)
      {
        bounds[2 * axis] = viskores::Min(bounds[2 * axis], points[i][axis]);
        bounds[2 * axis + 1] = viskores::Max(bounds[2 * axis + 1], points[i][axis]);
      }
    }
  }
};

std::vector<SamplingPoint>
CellCenters(DataSet &data_set)
{
  std::vector<SamplingPoint> result;
  const int num_domains = data_set.GetNumberOfDomains();
  for(int i = 0; i < num_domains; ++i)
  {
    viskores::Id domain_id;
    viskores::cont::DataSet domain;
    data_set.GetDomain(i, domain, domain_id);

    viskores::cont::ArrayHandle<SamplingPoint> centers;
    auto coordinates = domain.GetCoordinateSystem().GetDataAsMultiplexer();
    viskores::worklet::DispatcherMapTopology<CellBoundsCenter>().Invoke(domain.GetCellSet(), coordinates, centers);
 

    auto portal = centers.ReadPortal();
    for(viskores::Id j = 0; j < centers.GetNumberOfValues(); ++j)
      result.push_back(portal.Get(j));
  }
  return result;
}

bool
ListsIntersect(const std::vector<int> &left, const std::vector<int> &right)
{
  for(const int left_value : left)
    if(std::find(right.begin(), right.end(), left_value) != right.end())
      return true;
  return false;
}

#ifdef VTKH_PARALLEL
struct SamplingExchangeBlock
{
};

struct RelocatedTarget
{
  viskores::cont::DataSet Data;
  int SourceRank;
  viskores::Id SourceDomain;
  int Partition;
};

std::vector<RelocatedTarget>
ExchangeTargets(const std::vector<std::vector<RelocatedTarget>> &outgoing,
                MPI_Comm mpi_comm)
{
  int par_rank;
  int par_size;
  MPI_Comm_rank(mpi_comm, &par_rank);
  MPI_Comm_size(mpi_comm, &par_size);

  viskoresdiy::mpi::communicator diy_comm(
    viskoresdiy::mpi::make_DIY_MPI_Comm(mpi_comm));
  viskoresdiy::Master master(
    diy_comm,
    1,
    -1,
    nullptr,
    [](void *block) { delete static_cast<SamplingExchangeBlock *>(block); });
  master.add(par_rank,
             new SamplingExchangeBlock,
             new viskoresdiy::Link);
  master.foreach([&](void *, const viskoresdiy::Master::ProxyWithLink &proxy)
  {
    for(int destination = 0; destination < par_size; ++destination)
    {
      const viskoresdiy::BlockID target{ destination, destination };
      const auto &records = outgoing[static_cast<size_t>(destination)];
      proxy.enqueue(target, static_cast<viskores::Id>(records.size()));
      for(const auto &record : records)
      {
        proxy.enqueue(target, record.SourceRank);
        proxy.enqueue(target, record.SourceDomain);
        proxy.enqueue(target, record.Partition);
        proxy.enqueue(target, record.Data);
      }
    }
  });
  master.exchange(true);

  std::vector<RelocatedTarget> received;
  master.foreach([&](void *, const viskoresdiy::Master::ProxyWithLink &proxy)
  {
    for(int source = 0; source < par_size; ++source)
    {
      viskores::Id number_of_records = 0;
      proxy.dequeue({ source, source }, number_of_records);
      for(viskores::Id record_index = 0;
          record_index < number_of_records;
          ++record_index)
      {
        RelocatedTarget record;
        proxy.dequeue({ source, source }, record.SourceRank);
        proxy.dequeue({ source, source }, record.SourceDomain);
        proxy.dequeue({ source, source }, record.Partition);
        proxy.dequeue({ source, source }, record.Data);
        received.push_back(std::move(record));
      }
    }
  });
  return received;
}

std::vector<RelocatedTarget>
RelocateTargets(const std::vector<viskores::cont::DataSet> &domains,
                const std::vector<viskores::Id> &domain_ids,
                const SpatialPartition &partition,
                MPI_Comm mpi_comm)
{
  int par_rank;
  int par_size;
  MPI_Comm_rank(mpi_comm, &par_rank);
  MPI_Comm_size(mpi_comm, &par_size);

  std::vector<std::vector<RelocatedTarget>> outgoing(
    static_cast<size_t>(par_size));
  const std::string routing_field = "__vtkh_sampling_destination";
  for(size_t domain_index = 0; domain_index < domains.size(); ++domain_index)
  {
    const auto &domain = domains[domain_index];
    const viskores::Id number_of_cells = domain.GetNumberOfCells();
    if(number_of_cells == 0)
      continue;

    viskores::cont::ArrayHandle<SamplingPoint> centers;
    auto coordinates = domain.GetCoordinateSystem().GetDataAsMultiplexer();
    viskores::worklet::DispatcherMapTopology<CellBoundsCenter>().Invoke(
      domain.GetCellSet(), coordinates, centers);

    std::vector<std::vector<viskores::UInt8>> selected(
      static_cast<size_t>(par_size),
      std::vector<viskores::UInt8>(static_cast<size_t>(number_of_cells), 0));
    std::vector<bool> has_cells(static_cast<size_t>(par_size), false);
    auto centers_portal = centers.ReadPortal();
    for(viskores::Id cell = 0; cell < number_of_cells; ++cell)
    {
      const int destination = partition.GetProcessor(
        centers_portal.Get(cell).GetPointer());
      selected[static_cast<size_t>(destination)][static_cast<size_t>(cell)] = 1;
      has_cells[static_cast<size_t>(destination)] = true;
    }

    for(int destination = 0; destination < par_size; ++destination)
    {
      if(!has_cells[static_cast<size_t>(destination)])
        continue;

      viskores::cont::DataSet marked_domain = domain;
      auto routing_values = viskores::cont::make_ArrayHandle(
        selected[static_cast<size_t>(destination)], viskores::CopyFlag::On);
      marked_domain.AddCellField(routing_field, routing_values);

      viskores::filter::entity_extraction::Threshold extractor;
      extractor.SetActiveField(routing_field);
      extractor.SetLowerThreshold(1.);
      extractor.SetUpperThreshold(1.);
      extractor.SetFieldsToPass(viskores::filter::FieldSelection(
        viskores::filter::FieldSelection::Mode::None));

      RelocatedTarget record;
      viskores::cont::DataSet extracted = extractor.Execute(marked_domain);
      viskores::filter::clean_grid::CleanGrid cleaner;
      cleaner.SetCompactPointFields(true);
      cleaner.SetMergePoints(false);
      cleaner.SetRemoveDegenerateCells(false);
      cleaner.SetFieldsToPass(viskores::filter::FieldSelection(
        viskores::filter::FieldSelection::Mode::None));
      record.Data = cleaner.Execute(extracted);
      record.SourceRank = par_rank;
      record.SourceDomain = domain_ids[domain_index];
      record.Partition = destination;
      outgoing[static_cast<size_t>(destination)].push_back(std::move(record));
    }
  }
  return ExchangeTargets(outgoing, mpi_comm);
}

std::vector<RelocatedTarget>
ReturnTargets(const std::vector<RelocatedTarget> &local_results,
              MPI_Comm mpi_comm)
{
  int par_size;
  MPI_Comm_size(mpi_comm, &par_size);
  std::vector<std::vector<RelocatedTarget>> outgoing(
    static_cast<size_t>(par_size));
  for(const auto &result : local_results)
    outgoing[static_cast<size_t>(result.SourceRank)].push_back(result);
  return ExchangeTargets(outgoing, mpi_comm);
}

std::vector<SamplingBounds>
TargetPartitionBounds(const std::vector<viskores::cont::DataSet> &domains,
                      const SpatialPartition &partition,
                      MPI_Comm mpi_comm)
{
  int par_size;
  MPI_Comm_size(mpi_comm, &par_size);
  const double high = std::numeric_limits<double>::max();
  const double low = std::numeric_limits<double>::lowest();
  std::vector<double> local_mins(static_cast<size_t>(3 * par_size), high);
  std::vector<double> local_maxs(static_cast<size_t>(3 * par_size), low);

  for(const auto &domain : domains)
  {
    viskores::cont::ArrayHandle<SamplingPoint> centers;
    viskores::cont::ArrayHandle<SamplingBounds> cell_bounds;
    auto coordinates = domain.GetCoordinateSystem().GetDataAsMultiplexer();
    viskores::worklet::DispatcherMapTopology<CellBoundsCenter>().Invoke(
      domain.GetCellSet(), coordinates, centers);
    viskores::worklet::DispatcherMapTopology<CellBounds>().Invoke(
      domain.GetCellSet(), coordinates, cell_bounds);
    auto centers_portal = centers.ReadPortal();
    auto bounds_portal = cell_bounds.ReadPortal();
    for(viskores::Id cell = 0; cell < domain.GetNumberOfCells(); ++cell)
    {
      const int destination = partition.GetProcessor(
        centers_portal.Get(cell).GetPointer());
      const SamplingBounds bounds = bounds_portal.Get(cell);
      for(int axis = 0; axis < 3; ++axis)
      {
        const size_t index = static_cast<size_t>(3 * destination + axis);
        local_mins[index] = std::min(local_mins[index], bounds[2 * axis]);
        local_maxs[index] = std::max(local_maxs[index], bounds[2 * axis + 1]);
      }
    }
  }

  std::vector<double> global_mins(local_mins.size());
  std::vector<double> global_maxs(local_maxs.size());
  MPI_Allreduce(local_mins.data(), global_mins.data(),
                static_cast<int>(local_mins.size()), MPI_DOUBLE, MPI_MIN, mpi_comm);
  MPI_Allreduce(local_maxs.data(), global_maxs.data(),
                static_cast<int>(local_maxs.size()), MPI_DOUBLE, MPI_MAX, mpi_comm);

  std::vector<SamplingBounds> result(static_cast<size_t>(par_size));
  for(int destination = 0; destination < par_size; ++destination)
  {
    for(int axis = 0; axis < 3; ++axis)
    {
      const size_t index = static_cast<size_t>(3 * destination + axis);
      result[static_cast<size_t>(destination)][2 * axis] = global_mins[index];
      result[static_cast<size_t>(destination)][2 * axis + 1] = global_maxs[index];
    }
  }
  return result;
}

DataSet
RelocateDonors(DataSet &input,
               const SpatialPartition &partition,
               const std::vector<std::string> &field_names,
               MPI_Comm mpi_comm,
               const std::vector<SamplingBounds> *target_partition_bounds = nullptr)
{
  int par_rank;
  int par_size;
  MPI_Comm_rank(mpi_comm, &par_rank);
  MPI_Comm_size(mpi_comm, &par_size);

  std::vector<std::vector<viskores::cont::DataSet>> outgoing(
    static_cast<size_t>(par_size));
  const std::string routing_field = "__vtkh_sampling_destination";
  const std::vector<viskores::Id> domain_ids = input.GetDomainIds();
  for(const viskores::Id domain_id : domain_ids)
  {
    viskores::cont::DataSet domain = input.GetDomainById(domain_id);
    const viskores::Id number_of_cells = domain.GetNumberOfCells();
    if(number_of_cells == 0)
      continue;

    viskores::cont::ArrayHandle<SamplingBounds> cell_bounds;
    auto coordinates = domain.GetCoordinateSystem().GetDataAsMultiplexer();
    viskores::worklet::DispatcherMapTopology<CellBounds>().Invoke(
      domain.GetCellSet(), coordinates, cell_bounds);

    std::vector<std::vector<viskores::UInt8>> selected(
      static_cast<size_t>(par_size),
      std::vector<viskores::UInt8>(static_cast<size_t>(number_of_cells), 0));
    std::vector<bool> has_cells(static_cast<size_t>(par_size), false);
    auto bounds_portal = cell_bounds.ReadPortal();
    std::vector<int> destinations;
    for(viskores::Id cell = 0; cell < number_of_cells; ++cell)
    {
      const SamplingBounds bounds = bounds_portal.Get(cell);
      destinations.clear();
      if(target_partition_bounds == nullptr)
      {
        partition.GetProcessorList(bounds.GetPointer(), destinations);
      }
      else
      {
        for(int destination = 0; destination < par_size; ++destination)
        {
          const SamplingBounds &target_bounds =
            (*target_partition_bounds)[static_cast<size_t>(destination)];
          bool intersects = target_bounds[0] <= target_bounds[1];
          for(int axis = 0; axis < 3 && intersects; ++axis)
          {
            intersects = bounds[2 * axis] <= target_bounds[2 * axis + 1] &&
                         bounds[2 * axis + 1] >= target_bounds[2 * axis];
          }
          if(intersects)
            destinations.push_back(destination);
        }
      }
      for(const int destination : destinations)
      {
        selected[static_cast<size_t>(destination)][static_cast<size_t>(cell)] = 1;
        has_cells[static_cast<size_t>(destination)] = true;
      }
    }

    viskores::filter::FieldSelection fields_to_pass;
    for(const std::string &field_name : field_names)
      fields_to_pass.AddField(field_name);

    for(int destination = 0; destination < par_size; ++destination)
    {
      if(!has_cells[static_cast<size_t>(destination)])
        continue;

      viskores::cont::DataSet marked_domain = domain;
      auto routing_values = viskores::cont::make_ArrayHandle(
        selected[static_cast<size_t>(destination)], viskores::CopyFlag::On);
      marked_domain.AddCellField(routing_field, routing_values);

      viskores::filter::entity_extraction::Threshold extractor;
      extractor.SetActiveField(routing_field);
      extractor.SetLowerThreshold(1.);
      extractor.SetUpperThreshold(1.);
      extractor.SetFieldsToPass(fields_to_pass);
      outgoing[static_cast<size_t>(destination)].push_back(
        extractor.Execute(marked_domain));
    }
  }

  viskoresdiy::mpi::communicator diy_comm(
    viskoresdiy::mpi::make_DIY_MPI_Comm(mpi_comm));
  viskoresdiy::Master master(
    diy_comm,
    1,
    -1,
    nullptr,
    [](void *block) { delete static_cast<SamplingExchangeBlock *>(block); });
  master.add(par_rank,
             new SamplingExchangeBlock,
             new viskoresdiy::Link);
  master.foreach([&](void *, const viskoresdiy::Master::ProxyWithLink &proxy)
  {
    for(int destination = 0; destination < par_size; ++destination)
    {
      const viskoresdiy::BlockID target{ destination, destination };
      const auto &datasets = outgoing[static_cast<size_t>(destination)];
      proxy.enqueue(target, static_cast<viskores::Id>(datasets.size()));
      for(const auto &dataset : datasets)
        proxy.enqueue(target, dataset);
    }
  });
  master.exchange(true);

  DataSet relocated;
  viskores::Id next_domain_id = 0;
  master.foreach([&](void *, const viskoresdiy::Master::ProxyWithLink &proxy)
  {
    for(int source = 0; source < par_size; ++source)
    {
      viskores::Id number_of_datasets = 0;
      proxy.dequeue({ source, source }, number_of_datasets);
      for(viskores::Id dataset_index = 0;
          dataset_index < number_of_datasets;
          ++dataset_index)
      {
        viskores::cont::DataSet dataset;
        proxy.dequeue({ source, source }, dataset);
        relocated.AddDomain(dataset, next_domain_id++);
      }
    }
  });
  return relocated;
}

bool
UniformGridFragment(const SpatialPartition &partition,
                    int partition_id,
                    const Vec3_f64 &global_dims,
                    const Vec3_f64 &global_origin,
                    const Vec3_f64 &spacing,
                    Vec3_f64 &local_dims,
                    Vec3_f64 &local_origin)
{
  viskores::Id3 min_index(std::numeric_limits<viskores::Id>::max());
  viskores::Id3 max_index(-1);
  viskores::Id owned_points = 0;
  const viskores::Id3 dims(
    std::max<viskores::Id>(1, static_cast<viskores::Id>(global_dims[0])),
    std::max<viskores::Id>(1, static_cast<viskores::Id>(global_dims[1])),
    std::max<viskores::Id>(1, static_cast<viskores::Id>(global_dims[2])));

  for(viskores::Id k = 0; k < dims[2]; ++k)
  {
    for(viskores::Id j = 0; j < dims[1]; ++j)
    {
      for(viskores::Id i = 0; i < dims[0]; ++i)
      {
        const double point[3] = {
          global_origin[0] + static_cast<double>(i) * spacing[0],
          global_origin[1] + static_cast<double>(j) * spacing[1],
          global_origin[2] + static_cast<double>(k) * spacing[2]
        };
        if(partition.GetProcessor(point) == partition_id)
        {
          const viskores::Id3 index(i, j, k);
          min_index = viskores::Min(min_index, index);
          max_index = viskores::Max(max_index, index);
          ++owned_points;
        }
      }
    }
  }

  if(owned_points == 0)
    return false;

  const viskores::Id3 fragment_dims = max_index - min_index + viskores::Id3(1);
  const viskores::Id box_points =
    fragment_dims[0] * fragment_dims[1] * fragment_dims[2];
  if(box_points != owned_points)
    throw Error("Spatial partition produced a non-rectangular uniform-grid fragment");

  local_dims = Vec3_f64(static_cast<double>(fragment_dims[0]),
                        static_cast<double>(fragment_dims[1]),
                        static_cast<double>(fragment_dims[2]));
  local_origin = Vec3_f64(
    global_origin[0] + static_cast<double>(min_index[0]) * spacing[0],
    global_origin[1] + static_cast<double>(min_index[1]) * spacing[1],
    global_origin[2] + static_cast<double>(min_index[2]) * spacing[2]);
  return true;
}
#endif

viskores::cont::Field 
MakeEmptyField(std::string field_name,
               viskores::Id field_id,
               int num_values,
               viskores::cont::Field::Association assoc,
               viskores::Float64 val)
{
  if(field_id == 0)
  {
    std::vector<int> v_empty(num_values, (int) val);
    Scalar_i32_hnd ah_empty = viskores::cont::make_ArrayHandle(v_empty.data(),num_values,viskores::CopyFlag::On);
    viskores::cont::Field f_empty(field_name,
                              assoc,
                              ah_empty);
    return f_empty;
  }
  else if(field_id == 1)
  {
    std::vector<float> v_empty(num_values, (float) val);
    Scalar_f32_hnd ah_empty = viskores::cont::make_ArrayHandle(v_empty.data(),num_values,viskores::CopyFlag::On);
    viskores::cont::Field f_empty(field_name,
                                  assoc,
                                  ah_empty);
    return f_empty;
  }
  else if(field_id == 2)
  {
    std::vector<double> v_empty(num_values, (double) val);
    Scalar_f64_hnd ah_empty = viskores::cont::make_ArrayHandle(v_empty.data(),num_values,viskores::CopyFlag::On);
    viskores::cont::Field f_empty(field_name,
                                  assoc,
                                  ah_empty);
    return f_empty;
  }
  else if(field_id == 3)
  {
    Vec2_f32_hnd ah_empty = viskores::cont::ArrayHandle<viskores::Vec<viskores::Float32,2>>();
    ah_empty.Allocate(num_values);
    // note Vec2f was declared as float64 in the viskoresProbe filter ...
    viskores::Vec<viskores::Float32,2> empty_vec = viskores::make_Vec((float) val, (float) val);
    for(int i = 0; i < num_values; ++i)
    {

      ah_empty.WritePortal().Set(i,empty_vec);
    }
    viskores::cont::Field f_empty(field_name,
                                  assoc,
                                  ah_empty);
    return f_empty;
  }
  else if(field_id == 4)
  {
    Vec2_f64_hnd ah_empty = viskores::cont::ArrayHandle<viskores::Vec<viskores::Float64,2>>();
    ah_empty.Allocate(num_values);
    viskores::Vec<viskores::Float64,2> empty_vec = viskores::make_Vec(val, val);
    for(int i = 0; i < num_values; ++i)
    {
      ah_empty.WritePortal().Set(i,empty_vec);
    }
    viskores::cont::Field f_empty(field_name,
                                  assoc,
                                  ah_empty);
    return f_empty;
  }
  else if(field_id == 5)
  {
    Vec3_f32_hnd ah_empty = viskores::cont::ArrayHandle<viskores::Vec<viskores::Float32,3>>();
    ah_empty.Allocate(num_values);
    viskores::Vec<viskores::Float32,3> empty_vec = viskores::make_Vec((float) val, (float) val, (float) val);
    for(int i = 0; i < num_values; ++i)
    {
      ah_empty.WritePortal().Set(i,empty_vec);
    }
    viskores::cont::Field f_empty(field_name,
                                  assoc,
                                  ah_empty);
    return f_empty;
  }
  else if(field_id == 6)
  {
    Vec3_f64_hnd  ah_empty = viskores::cont::ArrayHandle<viskores::Vec<viskores::Float64,3>>();
    ah_empty.Allocate(num_values);
    for(int i = 0; i < num_values; ++i)
    {
      Vec3_f64 empty_vec = viskores::make_Vec(val, val, val);
      ah_empty.WritePortal().Set(i,empty_vec);
    }
    viskores::cont::Field f_empty(field_name,
                                  assoc,
                                  ah_empty);
    return f_empty;
  }
  viskores::cont::Field field;
  return field;
}

//---------------------------------------------------------------------------//
#ifdef VTKH_PARALLEL
class GlobalReduceField
{
  const viskores::cont::DataSet &m_dataset;
  std::string                   m_field;
  viskores::Float64             m_invalid_value;
  const int                     m_num_points;
  const viskores::Id            m_field_id;
  viskores::cont::DataSet       &m_result;
  MPI_Comm                      m_mpi_comm;

public:
  //-------------------------------------------------------------------------//
  GlobalReduceField(const viskores::cont::DataSet &dataset,
                    const std::string field,
                    const viskores::Float64 invalid_value,
                    const int num_points,
                    const viskores::Id field_id,
                    viskores::cont::DataSet &result,
                    MPI_Comm mpi_comm)
    : m_dataset(dataset),
      m_field(field),
      m_num_points(num_points),
      m_field_id(field_id),
      m_invalid_value(invalid_value),
      m_result(result),
      m_mpi_comm(mpi_comm)
  {}

  //-------------------------------------------------------------------------//
  ~GlobalReduceField()
  {}

  //-------------------------------------------------------------------------//
  void
  Reduce()
  {
    m_result.CopyStructure(m_dataset);
    ReduceField r_field(m_field, m_dataset, m_invalid_value, m_num_points, m_field_id, m_result, m_mpi_comm);
    r_field.reduce();
    return;
  }

  //-------------------------------------------------------------------------//
  struct ReduceField
  {
    const viskores::cont::DataSet &m_data_set;
    const std::string m_field_name;
    const viskores::Float64 m_invalid_value;
    const int m_num_points;
    const viskores::Id m_field_id;
    viskores::cont::DataSet &m_result;
    MPI_Comm m_mpi_comm;
  
    //-----------------------------------------------------------------------//
    ReduceField(const std::string field_name,
                const viskores::cont::DataSet &data_set,
                const viskores::Float64 invalid_value,
                const int num_points, 
                const viskores::Id field_id, 
                viskores::cont::DataSet &result,
                MPI_Comm mpi_comm)
      : m_field_name(field_name),
        m_data_set(data_set),
        m_invalid_value(invalid_value),
        m_num_points(num_points),
        m_field_id(field_id),
        m_result(result),
        m_mpi_comm(mpi_comm)
    {}

    //-----------------------------------------------------------------------//
    void
    reduce()
    {
      MPI_Comm mpi_comm = m_mpi_comm;
      int par_rank;
      int par_size;
      MPI_Comm_rank(mpi_comm, &par_rank);
      MPI_Comm_size(mpi_comm, &par_size);

      viskores::cont::Field res;
      viskores::cont::Field field;

      bool is_empty = false;
      if(m_data_set.HasField(m_field_name))
      {

        is_empty = false;
        field = m_data_set.GetField(m_field_name);
      }
      else
      {
        is_empty = true;
        field = detail::MakeEmptyField(m_field_name,  m_field_id, m_num_points, viskores::cont::Field::Association::Points, m_invalid_value); 
      }

      if(m_field_name == "valid_mask")
      {
        m_result.AddField(field);
        return;
      }

      viskores::cont::UnknownArrayHandle uah_field;
      viskores::cont::ArrayHandle<unsigned char> ah_mask;
      if (!is_empty)
      {
        uah_field = field.GetData();
        m_data_set.GetPointField("valid_mask").GetData().AsArrayHandle(ah_mask);
      }
      else
      {
        ah_mask.AllocateAndFill(m_num_points, 2);
      }

      auto mask_portal = ah_mask.ReadPortal();
      

#if _DEBUG 
      std::cerr << "NUM_POINTS: " << m_num_points << std::endl;
#endif
      //Todo: NUM POINTS needs to be based on num_points
      //Todo: determine if field point or cell
      //Todo: check if all ranks have field? 

      //local and global point ownership by rank
      std::vector<int> l_rank_mask(m_num_points,-1);
      std::vector<int> g_rank_mask(m_num_points,-1);

      //if a valid/owned point, declare your rank
      for(int j = 0; j < m_num_points; ++j)
      {
        if(mask_portal.Get(j) == 0)
        {
          l_rank_mask[j] = par_rank;
        }
      }

      //take Max to figure out which ranks own which points
      MPI_Allreduce(l_rank_mask.data(), g_rank_mask.data(), m_num_points, MPI_INT, MPI_MAX, mpi_comm);

      //combine fields
      ////send to root process
      if(m_field_id == 0)
      {
#if _DEBUG 
        std::cerr << "In scalar int global reduce for field: " << field.GetName() << std::endl;
#endif
        //loop through field, zero out invalid and unowned values
        Scalar_i32_hnd ah_field = field.GetData().AsArrayHandle<Scalar_i32_hnd>();
        int *local_field = GetVISKORESPointer(ah_field);
        std::vector<int> global_field(m_num_points,0);

        for(int i = 0; i < m_num_points; ++i)
        {
          //if we do not own the point, set it to zero
          if(g_rank_mask[i] != par_rank)
          {
            ah_field.WritePortal().Set(i,0);
          }
        }

        MPI_Reduce(local_field, global_field.data(), m_num_points, MPI_INT, MPI_SUM, 0, mpi_comm);

        if(par_rank == 0)
        {
          for(int i = 0; i < m_num_points; ++i)
          {
            if(g_rank_mask[i] == -1)
            {
              global_field[i] = (int) m_invalid_value;
            }
          }
          
          Scalar_i32_hnd ah_out = viskores::cont::make_ArrayHandle(global_field.data(), 
                                                                   m_num_points,
                                                                   viskores::CopyFlag::On);
          viskores::cont::Field out_field(m_field_name,
                                          viskores::cont::Field::Association::Points,
                                          ah_out);
          res = out_field;
        }
        else
        {
          res = field;
        }
      }//end scalarI
      else if(m_field_id == 1)
      {
#if _DEBUG 
        std::cerr << "In scalar float global reduce for field: " << field.GetName() << std::endl;
#endif
        //loop through field, zero out invalid value
        Scalar_f32_hnd ah_field = field.GetData().AsArrayHandle<Scalar_f32_hnd>();
        float * local_field = GetVISKORESPointer(ah_field);
        std::vector<float> global_field(m_num_points,0);

        for(int i = 0; i < m_num_points; ++i)
        {
          //if we do not own the point, set it to zero
          if(g_rank_mask[i] != par_rank)
          {
            ah_field.WritePortal().Set(i,(float)0.0);
          }
        }

        MPI_Reduce(local_field, global_field.data(), m_num_points, MPI_FLOAT, MPI_SUM, 0, mpi_comm);

        if(par_rank == 0)
        {
          for(int i = 0; i < m_num_points; ++i)
          {
            if(g_rank_mask[i] == -1)
            {
              global_field[i] = (float) m_invalid_value;
            }
          }
          Scalar_f32_hnd ah_out = viskores::cont::make_ArrayHandle(global_field.data(),m_num_points,viskores::CopyFlag::On);
          viskores::cont::Field out_field(m_field_name,
                                          viskores::cont::Field::Association::Points,
                                          ah_out);

          res = out_field;
        }
        else
        {
          res = field;
        }
      }//end scalarF
      else if(m_field_id == 2)
      {
#if _DEBUG 
        std::cerr << "In scalar double global reduce for field: " << field.GetName() << std::endl;
#endif
        Scalar_f64_hnd ah_field = field.GetData().AsArrayHandle<Scalar_f64_hnd>();
        //loop through field, zero out invalid value
        for(int i = 0; i < m_num_points; ++i)
        {
          //if we do not own the point, set it to zero
          if(g_rank_mask[i] != par_rank)
          {
            ah_field.WritePortal().Set(i,(double)0.0);
          }
        }

        double * local_field = GetVISKORESPointer(ah_field);
        std::vector<double> global_field(m_num_points,0.0);
        MPI_Reduce(local_field, global_field.data(), m_num_points, MPI_DOUBLE, MPI_SUM, 0, mpi_comm);

        if(par_rank == 0)
        {
          for(int i = 0; i < m_num_points; ++i)
          {
            if(g_rank_mask[i] == -1)
            {
              global_field[i] = (double)m_invalid_value;
            }
          }
          
          Scalar_f64_hnd ah_out = viskores::cont::make_ArrayHandle(global_field.data(),m_num_points,viskores::CopyFlag::On);

          viskores::cont::Field out_field(m_field_name,
                                          viskores::cont::Field::Association::Points,
                                          ah_out);
          res = out_field;
        }
        else
        {
          res = field;
        }
      } //end scalarD
      else if(m_field_id == 3)
      {
        //loop through field, zero out invalid value
        Vec2_f32_hnd ah_field = field.GetData().AsArrayHandle<Vec2_f32_hnd>();
        std::vector<float> local_x_points(m_num_points,(float)0.0);
        std::vector<float> local_y_points(m_num_points,(float)0.0);
        std::vector<float> global_x_points(m_num_points,(float)0.0);
        std::vector<float> global_y_points(m_num_points,(float)0.0);

        for(int i = 0; i < m_num_points; ++i)
        {
          //if we do not own the point, set it to zero
          if(g_rank_mask[i] != par_rank)
          {
            ah_field.WritePortal().Set(i,0);
          }
          local_x_points[i] = ah_field.ReadPortal().Get(i)[0];
          local_y_points[i] = ah_field.ReadPortal().Get(i)[1];
        }

        MPI_Reduce(local_x_points.data(), global_x_points.data(), m_num_points, MPI_FLOAT, MPI_SUM, 0, mpi_comm);
        MPI_Reduce(local_y_points.data(), global_y_points.data(), m_num_points, MPI_FLOAT, MPI_SUM, 0, mpi_comm);

        if(par_rank == 0)
        {
            Vec2_f32_hnd ah_out = viskores::cont::ArrayHandle<viskores::Vec<viskores::Float32,2>>();
            ah_out.Allocate(m_num_points);
            for(int i = 0; i < m_num_points; ++i)
            {
              if(g_rank_mask[i] == 1)
              {
                global_x_points[i] = (float)m_invalid_value;
                global_y_points[i] = (float)m_invalid_value;
              }

              viskores::Vec<viskores::Float32,2> points_vec = viskores::make_Vec(global_x_points[i],global_y_points[i]);
              ah_out.WritePortal().Set(i,points_vec);
            }

            viskores::cont::Field out_field(m_field_name,
                                            viskores::cont::Field::Association::Points,
                                            ah_out);
            res = out_field;
        }
        else
        {
          res = field;
        }
      }//end vec2_32
      else if(m_field_id == 4)
      {
        //loop through field, zero out invalid value
        Vec2_f64_hnd ah_field = field.GetData().AsArrayHandle<Vec2_f64_hnd>();
        std::vector<double> local_x_points(m_num_points,(double)0.0);
        std::vector<double> local_y_points(m_num_points,(double)0.0);
        std::vector<double> global_x_points(m_num_points,(double)0.0);
        std::vector<double> global_y_points(m_num_points,(double)0.0);

        for(int i = 0; i < m_num_points; ++i)
        {
          //if we do not own the point, set it to zero
          if(g_rank_mask[i] != par_rank)
          {
            ah_field.WritePortal().Set(i,0);
          }
          local_x_points[i] = ah_field.ReadPortal().Get(i)[0];
          local_y_points[i] = ah_field.ReadPortal().Get(i)[1];
        }

        MPI_Reduce(local_x_points.data(), global_x_points.data(), m_num_points, MPI_DOUBLE, MPI_SUM, 0, mpi_comm);
        MPI_Reduce(local_y_points.data(), global_y_points.data(), m_num_points, MPI_DOUBLE, MPI_SUM, 0, mpi_comm);

        if(par_rank == 0)
        {
          Vec2_f64_hnd ah_out = viskores::cont::ArrayHandle<viskores::Vec<viskores::Float64,2>>();
          ah_out.Allocate(m_num_points);
          for(int i = 0; i < m_num_points; ++i)
          {
            if(g_rank_mask[i] == 1)
            {
              global_x_points[i] = m_invalid_value;
              global_y_points[i] = m_invalid_value;
            }
            viskores::Vec<viskores::Float64,2> points_vec = viskores::make_Vec(global_x_points[i],global_y_points[i]);
            ah_out.WritePortal().Set(i,points_vec);
          }
          viskores::cont::Field out_field(m_field_name,
                                          viskores::cont::Field::Association::Points,
                                          ah_out);
			      
          res = out_field;
        }
        else
          res = field;
      }//end vec2_64
      else if(m_field_id == 5)
      {
        //loop through field, zero out invalid value
        Vec3_f32_hnd ah_field = field.GetData().AsArrayHandle<Vec3_f32_hnd>();
        std::vector<float> local_x_points(m_num_points,0);
        std::vector<float> local_y_points(m_num_points,0);
        std::vector<float> local_z_points(m_num_points,0);
        std::vector<float> global_x_points(m_num_points,0);
        std::vector<float> global_y_points(m_num_points,0);
        std::vector<float> global_z_points(m_num_points,0);

        for(int i = 0; i < m_num_points; ++i)
        {
          //if we do not own the point, set it to zero
          if(g_rank_mask[i] != par_rank)
          {
            ah_field.WritePortal().Set(i,0);
          }
          local_x_points[i] = ah_field.ReadPortal().Get(i)[0];
          local_y_points[i] = ah_field.ReadPortal().Get(i)[1];
          local_z_points[i] = ah_field.ReadPortal().Get(i)[2];
        }

        MPI_Reduce(local_x_points.data(), global_x_points.data(), m_num_points, MPI_FLOAT, MPI_SUM, 0, mpi_comm);
        MPI_Reduce(local_y_points.data(), global_y_points.data(), m_num_points, MPI_FLOAT, MPI_SUM, 0, mpi_comm);
        MPI_Reduce(local_z_points.data(), global_z_points.data(), m_num_points, MPI_FLOAT, MPI_SUM, 0, mpi_comm);

        if(par_rank == 0)
        {
          Vec3_f32_hnd ah_out = viskores::cont::ArrayHandle<viskores::Vec<viskores::Float32,3>>();
          ah_out.Allocate(m_num_points);
          for(int i = 0; i < m_num_points; ++i)
          {
            if(g_rank_mask[i] == 1)
            {
              global_x_points[i] = m_invalid_value;
              global_y_points[i] = m_invalid_value;
              global_z_points[i] = m_invalid_value;
            }

            viskores::Vec<viskores::Float32,3> points_vec = viskores::make_Vec(global_x_points[i],
                                                                   global_y_points[i],
                                                                   global_z_points[i]);
            ah_out.WritePortal().Set(i,points_vec);
          }
        
          viskores::cont::Field out_field(m_field_name,
                                          viskores::cont::Field::Association::Points,
                                          ah_out);

          res = out_field;
        }
        else
        {
          res = field;
        }
      }//end vec3_32
      else if(m_field_id == 6)
      {
        //loop through field, zero out invalid value
        Vec3_f64_hnd ah_field = field.GetData().AsArrayHandle<Vec3_f64_hnd>();
        std::vector<double> local_x_points(m_num_points,0);
        std::vector<double> local_y_points(m_num_points,0);
        std::vector<double> local_z_points(m_num_points,0);
        std::vector<double> global_x_points(m_num_points,0);
        std::vector<double> global_y_points(m_num_points,0);
        std::vector<double> global_z_points(m_num_points,0);

        for(int i = 0; i < m_num_points; ++i)
        {
          //if we do not own the point, set it to zero
          if(g_rank_mask[i] != par_rank)
          {
            ah_field.WritePortal().Set(i,0);
          }
          local_x_points[i] = ah_field.ReadPortal().Get(i)[0];
          local_y_points[i] = ah_field.ReadPortal().Get(i)[1];
          local_z_points[i] = ah_field.ReadPortal().Get(i)[2];
        }

        MPI_Reduce(local_x_points.data(), global_x_points.data(), m_num_points, MPI_DOUBLE, MPI_SUM, 0, mpi_comm);
        MPI_Reduce(local_y_points.data(), global_y_points.data(), m_num_points, MPI_DOUBLE, MPI_SUM, 0, mpi_comm);
        MPI_Reduce(local_z_points.data(), global_z_points.data(), m_num_points, MPI_DOUBLE, MPI_SUM, 0, mpi_comm);

        if(par_rank == 0)
        {
          Vec3_f64_hnd ah_out = viskores::cont::ArrayHandle<viskores::Vec<viskores::Float64,3>>();
          ah_out.Allocate(m_num_points);
          for(int i = 0; i < m_num_points; ++i)
          {
            if(g_rank_mask[i] == 1)
            {
              global_x_points[i] = m_invalid_value;
              global_y_points[i] = m_invalid_value;
              global_z_points[i] = m_invalid_value;
            }
            
            viskores::Vec<viskores::Float64,3> points_vec = viskores::make_Vec(global_x_points[i],
                                                                   global_y_points[i],
                                                                   global_z_points[i]);
            ah_out.WritePortal().Set(i,points_vec);
          }
          viskores::cont::Field out_field(m_field_name,
                                          viskores::cont::Field::Association::Points,
                                          ah_out);

          res = out_field;
        }
        else
        {
          res = field;
        }
      }//end vec3_64
      else
      {
          m_result.AddField(field);
          return;
      }

      m_result.AddField(res);
      return;
    }
  }; //struct reduceFields

};//class globalReduceField
#endif
//---------------------------------------------------------------------------//
class LocalReduceField
{
  viskores::cont::DataSet &m_dataset;
  viskores::cont::Field   &m_field;
  viskores::cont::Field   &m_mask;
  const std::string   m_field_name;
  viskores::Float64       m_invalid_value;

public:
  //-------------------------------------------------------------------------//
  LocalReduceField(viskores::cont::DataSet &dataset,
                   viskores::cont::Field &field,
                   viskores::cont::Field &mask,
                   const std::string &field_name,
                   viskores::Float64 invalid_value)
    : m_dataset(dataset),
      m_field(field),
      m_mask(mask),
      m_field_name(field_name),
      m_invalid_value(invalid_value)
  {}
  
  //-------------------------------------------------------------------------//
  ~LocalReduceField()
  {}
  
  //-------------------------------------------------------------------------//
  void
  LocalReduce()
  {
    viskores::cont::UnknownArrayHandle uah_field = m_field.GetData();
    viskores::cont::UnknownArrayHandle uah_local_field = m_dataset.GetField(m_field_name).GetData();

    //mask where 0 is valid adn 2 is invalid
    //holds individual domain
    viskores::cont::ArrayHandle<unsigned char> tmp_mask;
    m_mask.GetData().AsArrayHandle(tmp_mask);

    //mask where 0 is valid adn 2 is invalid
    //holds all domains combined
    viskores::cont::ArrayHandle<unsigned char> local_mask;
    if(m_field.IsPointField())
    {
      m_dataset.GetPointField("valid_mask").GetData().AsArrayHandle(local_mask);
    }
    else
    {
      m_dataset.GetCellField("valid_mask").GetData().AsArrayHandle(local_mask);
    }

    auto tmp_mask_portal = tmp_mask.ReadPortal();
    auto r_local_mask_portal = local_mask.ReadPortal();
    auto w_local_mask_portal = local_mask.WritePortal();
    
    int num_points = tmp_mask_portal.GetNumberOfValues();

    if(uah_field.CanConvert<Scalar_i32_hnd>())
    {
      //loop through field, zero out invalid values
      Scalar_i32_hnd tmp_data = m_field.GetData().AsArrayHandle<Scalar_i32_hnd>();
      Scalar_i32_hnd local_data = m_dataset.GetField(m_field_name).GetData().AsArrayHandle<Scalar_i32_hnd>();
      int *tmp_field = GetVISKORESPointer(tmp_data);
      int *local_field = GetVISKORESPointer(local_data);

      for(int i = 0; i < num_points; ++i)
      {
        //tie breaker will be higher domain number 
	      //which we loop through as we ViskoresProbe/sample
        if((tmp_mask_portal.Get(i) == 0)) //incoming domain
        {
          local_field[i] = tmp_field[i];
          local_data.WritePortal().Set(i,tmp_field[i]);
          w_local_mask_portal.Set(i,0);
        }
      }
    }//end Scalar_i32_hnd
    else if(uah_field.CanConvert<Scalar_f32_hnd>())
    {
      //loop through field, zero out invalid values
      Scalar_f32_hnd tmp_data = m_field.GetData().AsArrayHandle<Scalar_f32_hnd>();
      Scalar_f32_hnd local_data = m_dataset.GetField(m_field_name).GetData().AsArrayHandle<Scalar_f32_hnd>();
      float *tmp_field = GetVISKORESPointer(tmp_data);
      float *local_field = GetVISKORESPointer(local_data);

      for(int i = 0; i < num_points; ++i)
      {
        //tie breaker will be higher domain number 
	      //which we loop through as we ViskoresProbe/sample
        if((tmp_mask_portal.Get(i) == 0)) //incoming domain
        {
          local_field[i] = tmp_field[i];
          local_data.WritePortal().Set(i,tmp_field[i]);
          w_local_mask_portal.Set(i,0);
        }
      }
    }//end Scalar_f32_hnd
    else if(uah_field.CanConvert<Scalar_f64_hnd>())
    {
      //loop through field, zero out invalid values
      Scalar_f64_hnd tmp_data = m_field.GetData().AsArrayHandle<Scalar_f64_hnd>();
      Scalar_f64_hnd local_data = m_dataset.GetField(m_field_name).GetData().AsArrayHandle<Scalar_f64_hnd>();
      double *tmp_field = GetVISKORESPointer(tmp_data);
      double *local_field = GetVISKORESPointer(local_data);

      for(int i = 0; i < num_points; ++i)
      {
        //tie breaker will be higher domain number 
	      //which we loop through as we ViskoresProbe/sample
        if((tmp_mask_portal.Get(i) == 0)) //incoming domain
        {
          local_field[i] = tmp_field[i];
          local_data.WritePortal().Set(i,tmp_field[i]);
          w_local_mask_portal.Set(i,0);
        }
      }
    } //end Scalar_f64_hnd
    else if(uah_field.CanConvert<Vec2_f32_hnd>())
    {
      //loop through field, zero out invalid values
      Vec2_f32_hnd tmp_data = m_field.GetData().AsArrayHandle<Vec2_f32_hnd>();
      Vec2_f32_hnd local_data = m_dataset.GetField(m_field_name).GetData().AsArrayHandle<Vec2_f32_hnd>();

      for(int i = 0; i < num_points; ++i)
      {
        float tmp_x = tmp_data.ReadPortal().Get(i)[0];
        float tmp_y = tmp_data.ReadPortal().Get(i)[1];
        float local_x = local_data.ReadPortal().Get(i)[0];
        float local_y = local_data.ReadPortal().Get(i)[1];
        //tie breaker will be higher domain number 
	      //which we loop through as we ViskoresProbe/sample
        if((tmp_mask_portal.Get(i) == 0)) //incoming domain
        {
          w_local_mask_portal.Set(i,0);
          local_x = tmp_x;
          local_y = tmp_y;
          viskores::Vec<viskores::Float32,2> vec = viskores::make_Vec(local_x,local_y);
          local_data.WritePortal().Set(i,vec);
        }
      }
    }//end Vec2_f32_hnd
    else if(uah_field.CanConvert<Vec2_f64_hnd>())
    {
      //loop through field, zero out invalid values
      Vec2_f64_hnd tmp_data = m_field.GetData().AsArrayHandle<Vec2_f64_hnd>();
      Vec2_f64_hnd local_data = m_dataset.GetField(m_field_name).GetData().AsArrayHandle<Vec2_f64_hnd>();

      for(int i = 0; i < num_points; ++i)
      {
        double tmp_x = tmp_data.ReadPortal().Get(i)[0];
        double tmp_y = tmp_data.ReadPortal().Get(i)[1];
        double local_x = local_data.ReadPortal().Get(i)[0];
        double local_y = local_data.ReadPortal().Get(i)[1];
        //tie breaker will be higher domain number 
	      //which we loop through as we ViskoresProbe/sample
        if((tmp_mask_portal.Get(i) == 0)) //incoming domain
        {
          w_local_mask_portal.Set(i,0);
          local_x = tmp_x;
          local_y = tmp_y;
          viskores::Vec<viskores::Float64,2> vec = viskores::make_Vec(local_x,local_y);
          local_data.WritePortal().Set(i,vec);
        }
      }
    }//end Vec2_f64_hnd
    else if(uah_field.CanConvert<Vec3_f32_hnd>())
    {
      //loop through field, zero out invalid values
      Vec3_f32_hnd tmp_data   = m_field.GetData().AsArrayHandle<Vec3_f32_hnd>();
      Vec3_f32_hnd local_data = m_dataset.GetField(m_field_name).GetData().AsArrayHandle<Vec3_f32_hnd>();

      for(int i = 0; i < num_points; ++i)
      {
        float tmp_x = tmp_data.ReadPortal().Get(i)[0];
        float tmp_y = tmp_data.ReadPortal().Get(i)[1];
        float tmp_z = tmp_data.ReadPortal().Get(i)[2];
        float local_x = local_data.ReadPortal().Get(i)[0];
        float local_y = local_data.ReadPortal().Get(i)[1];
        float local_z = local_data.ReadPortal().Get(i)[2];
        //tie breaker will be higher domain number 
	      //which we loop through as we ViskoresProbe/sample
        if((tmp_mask_portal.Get(i) == 0)) //incoming domain
        {
          w_local_mask_portal.Set(i,0);
          local_x = tmp_x;
          local_y = tmp_y;
          local_z = tmp_z;
          viskores::Vec<viskores::Float32,3> vec = viskores::make_Vec(local_x,local_y,local_z);
          local_data.WritePortal().Set(i,vec);
        }
      }
    }//end Vec3_f32_hnd
    else if(uah_field.CanConvert<Vec3_f64_hnd>())
    {
      //loop through field, zero out invalid values
      Vec3_f64_hnd tmp_data = m_field.GetData().AsArrayHandle<Vec3_f64_hnd>();
      Vec3_f64_hnd local_data = m_dataset.GetField(m_field_name).GetData().AsArrayHandle<Vec3_f64_hnd>();

      for(int i = 0; i < num_points; ++i)
      {
        double tmp_x = tmp_data.ReadPortal().Get(i)[0];
        double tmp_y = tmp_data.ReadPortal().Get(i)[1];
        double tmp_z = tmp_data.ReadPortal().Get(i)[2];
        double local_x = local_data.ReadPortal().Get(i)[0];
        double local_y = local_data.ReadPortal().Get(i)[1];
        double local_z = local_data.ReadPortal().Get(i)[2];
        //tie breaker will be higher domain number 
	      //which we loop through as we ViskoresProbe/sample
        if((tmp_mask_portal.Get(i) == 0)) //incoming domain
        {
          w_local_mask_portal.Set(i,0);
          local_x = tmp_x;
          local_y = tmp_y;
          local_z = tmp_z;
          viskores::Vec<viskores::Float64,3> vec = viskores::make_Vec(local_x,local_y,local_z);
          local_data.WritePortal().Set(i,vec);
        }
      }
    }//end Vec3_f64_hnd
    else
    {
        return;
    }
  }; //struct reduceField
};//class localReduceField

} //namespace detail

//---------------------------------------------------------------------------//
Sample::Sample()
	: m_invalid_value(std::numeric_limits<double>::min()),
    m_is_points(false),
    m_is_topology(false),
    m_output_distribution(OutputDistribution::Root)
{

}

//---------------------------------------------------------------------------//
Sample::~Sample()
{

}

//---------------------------------------------------------------------------//
void
Sample::PreExecute()
{
  Filter::PreExecute();
}

//---------------------------------------------------------------------------//
void
Sample::DoExecute()
{
#ifdef VTKH_PARALLEL
  // Setup VTK-h and Viskores comm.
  MPI_Comm mpi_comm = MPI_Comm_f2c(vtkh::GetMPICommHandle());
  viskores::cont::EnvironmentTracker::SetCommunicator(viskoresdiy::mpi::communicator(viskoresdiy::mpi::make_DIY_MPI_Comm(mpi_comm)));
  int par_rank;
  int par_size;
  MPI_Comm_rank(mpi_comm, &par_rank);
  MPI_Comm_size(mpi_comm, &par_size);
#endif

  this->m_output = new DataSet();


#ifdef VTKH_PARALLEL
#if _DEBUG 
  std::cerr << "INPUT START" << std::endl;
  this->m_input->PrintSummary(std::cerr); 
  std::cerr << "INPUT END---------------------" << std::endl;
  viskores::Bounds bounds = m_input->GetGlobalBounds();
  std::cerr << "GlobalBounds: " << std::endl;
  std::cerr << bounds.X.Min << " " << bounds.X.Max << " " << bounds.Y.Min << " " << bounds.Y.Max << " " << bounds.Z.Min << " " << bounds.Z.Max << std::endl; 
#endif
#endif

  std::vector<viskores::Id> domain_ids = this->m_input->GetDomainIds(); 
  const int num_domains = domain_ids.size();
  DataSet *sampling_input = this->m_input;
  Vec3_f64 sampling_dims = m_dims;
  Vec3_f64 sampling_origin = m_origin;
  viskores::cont::ArrayHandle<viskores::Float64> sampling_points_xs = m_points_xs;
  viskores::cont::ArrayHandle<viskores::Float64> sampling_points_ys = m_points_ys;
  viskores::cont::ArrayHandle<viskores::Float64> sampling_points_zs = m_points_zs;
  int sampling_num_samples = m_num_samples;
  bool distributed_topology = false;

#ifdef VTKH_PARALLEL
  bool participates = true;
  MPI_Comm sample_comm = mpi_comm;
  int sample_rank = par_rank;
  DataSet relocated_donors;
  const bool distributed_uniform =
    !m_is_topology && !m_is_points && par_size > 1 &&
    m_output_distribution == OutputDistribution::Distributed;
  const bool distributed_points =
    !m_is_topology && m_is_points && par_size > 1 &&
    m_output_distribution == OutputDistribution::Distributed;
  distributed_topology =
    m_is_topology && par_size > 1 &&
    m_output_distribution == OutputDistribution::Distributed;
  std::vector<detail::RelocatedTarget> relocated_targets;

  if(distributed_points)
  {
    std::vector<detail::SamplingPoint> desired_points;
    if(par_rank == 0)
    {
      auto xs = m_points_xs.ReadPortal();
      auto ys = m_points_ys.ReadPortal();
      auto zs = m_points_zs.ReadPortal();
      desired_points.reserve(static_cast<size_t>(m_num_samples));
      for(int point = 0; point < m_num_samples; ++point)
      {
        desired_points.emplace_back(xs.Get(point),
                                    ys.Get(point),
                                    m_points_zs.GetNumberOfValues() > 0
                                      ? zs.Get(point) : 0.);
      }
    }

    const std::vector<detail::SamplingPoint> donor_centers =
      detail::CellCenters(*m_input);
    viskores::Bounds donor_bounds = m_input->GetGlobalBounds();
    double target_bounds[6] = {
      std::numeric_limits<double>::max(),
      std::numeric_limits<double>::lowest(),
      std::numeric_limits<double>::max(),
      std::numeric_limits<double>::lowest(),
      std::numeric_limits<double>::max(),
      std::numeric_limits<double>::lowest()
    };
    auto xs = m_points_xs.ReadPortal();
    auto ys = m_points_ys.ReadPortal();
    auto zs = m_points_zs.ReadPortal();
    for(int point = 0; point < m_num_samples; ++point)
    {
      const double values[3] = {
        xs.Get(point),
        ys.Get(point),
        m_points_zs.GetNumberOfValues() > 0 ? zs.Get(point) : 0.
      };
      for(int axis = 0; axis < 3; ++axis)
      {
        target_bounds[2 * axis] = std::min(target_bounds[2 * axis], values[axis]);
        target_bounds[2 * axis + 1] = std::max(target_bounds[2 * axis + 1], values[axis]);
      }
    }
    double partition_bounds[6] = {
      std::min(donor_bounds.X.Min, target_bounds[0]),
      std::max(donor_bounds.X.Max, target_bounds[1]),
      std::min(donor_bounds.Y.Min, target_bounds[2]),
      std::max(donor_bounds.Y.Max, target_bounds[3]),
      std::min(donor_bounds.Z.Min, target_bounds[4]),
      std::max(donor_bounds.Z.Max, target_bounds[5])
    };

    detail::SpatialPartition point_partition;
    point_partition.CreatePartition(desired_points,
                                    {},
                                    donor_centers,
                                    partition_bounds);
    relocated_donors = detail::RelocateDonors(*m_input,
                                              point_partition,
                                              m_fields,
                                              mpi_comm);
    sampling_input = &relocated_donors;

    std::vector<double> local_xs;
    std::vector<double> local_ys;
    std::vector<double> local_zs;
    for(int point = 0; point < m_num_samples; ++point)
    {
      const double coordinates[3] = {
        xs.Get(point),
        ys.Get(point),
        m_points_zs.GetNumberOfValues() > 0 ? zs.Get(point) : 0.
      };
      if(point_partition.GetProcessor(coordinates) == par_rank)
      {
        local_xs.push_back(coordinates[0]);
        local_ys.push_back(coordinates[1]);
        if(m_points_zs.GetNumberOfValues() > 0)
          local_zs.push_back(coordinates[2]);
      }
    }
    sampling_points_xs = viskores::cont::make_ArrayHandle(
      local_xs, viskores::CopyFlag::On);
    sampling_points_ys = viskores::cont::make_ArrayHandle(
      local_ys, viskores::CopyFlag::On);
    sampling_points_zs = viskores::cont::make_ArrayHandle(
      local_zs, viskores::CopyFlag::On);
    sampling_num_samples = static_cast<int>(local_xs.size());
    participates = sampling_num_samples > 0;
  }

  if(distributed_topology)
  {
    DataSet target_data;
    for(size_t i = 0; i < m_topology_domains.size(); ++i)
      target_data.AddDomain(m_topology_domains[i], m_topology_domain_ids[i]);

    const std::vector<detail::SamplingPoint> target_centers =
      detail::CellCenters(target_data);
    const std::vector<detail::SamplingPoint> donor_centers =
      detail::CellCenters(*m_input);

    double local_mins[3] = {
      std::numeric_limits<double>::max(),
      std::numeric_limits<double>::max(),
      std::numeric_limits<double>::max()
    };
    double local_maxs[3] = {
      std::numeric_limits<double>::lowest(),
      std::numeric_limits<double>::lowest(),
      std::numeric_limits<double>::lowest()
    };
    auto include_bounds = [&](const viskores::Bounds &bounds)
    {
      const viskores::Range ranges[3] = { bounds.X, bounds.Y, bounds.Z };
      for(int axis = 0; axis < 3; ++axis)
      {
        local_mins[axis] = std::min(local_mins[axis], ranges[axis].Min);
        local_maxs[axis] = std::max(local_maxs[axis], ranges[axis].Max);
      }
    };
    for(const auto &domain : m_topology_domains)
      include_bounds(domain.GetCoordinateSystem().GetBounds());
    for(const viskores::Id domain_id : domain_ids)
      include_bounds(m_input->GetDomainById(domain_id)
                       .GetCoordinateSystem().GetBounds());

    double global_mins[3];
    double global_maxs[3];
    MPI_Allreduce(local_mins, global_mins, 3, MPI_DOUBLE, MPI_MIN, mpi_comm);
    MPI_Allreduce(local_maxs, global_maxs, 3, MPI_DOUBLE, MPI_MAX, mpi_comm);
    double partition_bounds[6];
    for(int axis = 0; axis < 3; ++axis)
    {
      partition_bounds[2 * axis] = global_mins[axis];
      partition_bounds[2 * axis + 1] = global_maxs[axis];
    }

    detail::SpatialPartition topology_partition;
    topology_partition.CreatePartition(target_centers,
                                       {},
                                       donor_centers,
                                       partition_bounds);
    relocated_targets = detail::RelocateTargets(m_topology_domains,
                                                 m_topology_domain_ids,
                                                 topology_partition,
                                                 mpi_comm);
    const std::vector<detail::SamplingBounds> target_partition_bounds =
      detail::TargetPartitionBounds(m_topology_domains,
                                    topology_partition,
                                    mpi_comm);
    relocated_donors = detail::RelocateDonors(*m_input,
                                              topology_partition,
                                              m_fields,
                                              mpi_comm,
                                              &target_partition_bounds);
    sampling_input = &relocated_donors;
  }

  // A uniform target is known on every rank. Build the same VisIt CMFE
  // spatial partition everywhere. Distributed output relocates intersecting
  // donor cells and constructs one uniquely owned target fragment per rank.
  // Root output retains the compatibility path that reduces on the smaller
  // communicator selected by the partition.
  if(!m_is_topology && !m_is_points && par_size > 1)
  {
    std::vector<detail::SamplingPoint> desired_points;
    std::vector<detail::SamplingRectilinearGrid> desired_rgrids;
    if(par_rank == 0)
    {
      detail::SamplingRectilinearGrid grid;
      const int nx = std::max(1, static_cast<int>(m_dims[0]));
      const int ny = std::max(1, static_cast<int>(m_dims[1]));
      const int nz = std::max(1, static_cast<int>(m_dims[2]));
      grid.x.resize(nx);
      grid.y.resize(ny);
      grid.z.resize(nz);
      for(int i = 0; i < nx; ++i)
        grid.x[i] = m_origin[0] + i * m_spacing[0];
      for(int i = 0; i < ny; ++i)
        grid.y[i] = m_origin[1] + i * m_spacing[1];
      for(int i = 0; i < nz; ++i)
        grid.z[i] = m_origin[2] + i * m_spacing[2];
      desired_rgrids.push_back(grid);
    }

    std::vector<detail::SamplingPoint> cell_centers = detail::CellCenters(*m_input);
    viskores::Bounds donor_bounds = m_input->GetGlobalBounds();

    double target_bounds[6];
    for(int axis = 0; axis < 3; ++axis)
    {
      const int count = std::max(1, static_cast<int>(m_dims[axis]));
      const double end = m_origin[axis] + (count - 1) * m_spacing[axis];
      target_bounds[2 * axis] = std::min(m_origin[axis], end);
      target_bounds[2 * axis + 1] = std::max(m_origin[axis], end);
    }

    double partition_bounds[6] = {
      std::min(donor_bounds.X.Min, target_bounds[0]),
      std::max(donor_bounds.X.Max, target_bounds[1]),
      std::min(donor_bounds.Y.Min, target_bounds[2]),
      std::max(donor_bounds.Y.Max, target_bounds[3]),
      std::min(donor_bounds.Z.Min, target_bounds[4]),
      std::max(donor_bounds.Z.Max, target_bounds[5])
    };

    detail::SpatialPartition uniform_grid_partition;
    uniform_grid_partition.CreatePartition(desired_points,
                                           desired_rgrids,
                                           cell_centers,
                                           partition_bounds);

    if(distributed_uniform)
    {
      relocated_donors = detail::RelocateDonors(*m_input,
                                                uniform_grid_partition,
                                                m_fields,
                                                mpi_comm);
      sampling_input = &relocated_donors;
      participates = detail::UniformGridFragment(uniform_grid_partition,
                                                 par_rank,
                                                 m_dims,
                                                 m_origin,
                                                 m_spacing,
                                                 sampling_dims,
                                                 sampling_origin);
    }
    else
    {
      std::vector<int> target_partitions;
      uniform_grid_partition.GetProcessorList(target_bounds, target_partitions);
      std::vector<int> donor_partitions;
      if(num_domains > 0)
      {
        viskores::Bounds local_bounds = m_input->GetBounds();
        double local_bounds_array[6] = { local_bounds.X.Min, local_bounds.X.Max,
                                         local_bounds.Y.Min, local_bounds.Y.Max,
                                         local_bounds.Z.Min, local_bounds.Z.Max };
        uniform_grid_partition.GetProcessorList(local_bounds_array, donor_partitions);
      }
      participates = detail::ListsIntersect(target_partitions, donor_partitions);

      int local_participates = participates ? 1 : 0;
      int global_participates = 0;
      MPI_Allreduce(&local_participates,
                    &global_participates,
                    1,
                    MPI_INT,
                    MPI_SUM,
                    mpi_comm);

      // Preserve the existing invalid-valued result when the target does not
      // intersect any donor partition by selecting one rank that has a domain.
      if(global_participates == 0)
      {
        int candidate = num_domains > 0 ? par_rank : par_size;
        int first_candidate = par_size;
        MPI_Allreduce(&candidate,
                      &first_candidate,
                      1,
                      MPI_INT,
                      MPI_MIN,
                      mpi_comm);
        participates = (par_rank == first_candidate);
      }

      MPI_Comm_split(mpi_comm,
                     participates ? 1 : MPI_UNDEFINED,
                     par_rank,
                     &sample_comm);
      if(participates)
        MPI_Comm_rank(sample_comm, &sample_rank);
    }
  }

#endif

  std::vector<viskores::Id> field_ids;
  for(const auto &field_name : m_fields)
  {
    bool valid_field;
    field_ids.push_back(this->m_input->GetFieldType(field_name, valid_field));
  }

#if _DEBUG 
#ifdef VTKH_PARALLEL
  std::cerr << "par rank " << par_rank << " num domains: " << num_domains << std::endl;
#endif
#endif

  auto sample_domain = [&](DataSet &donor_data,
                           const viskores::cont::DataSet *sample_geometry)
  {
    viskores::cont::DataSet local_res;
    const std::vector<viskores::Id> donor_domain_ids = donor_data.GetDomainIds();
    if(donor_domain_ids.empty())
    {
      if(sample_geometry != nullptr)
      {
        local_res.CopyStructure(*sample_geometry);
      }
      else if(m_is_points)
      {
        viskores::cont::ArrayHandle<viskores::Float64> zs = sampling_points_zs;
        if(zs.GetNumberOfValues() == 0)
          zs.AllocateAndFill(sampling_points_xs.GetNumberOfValues(), 0.);
        local_res.AddCoordinateSystem(viskores::cont::CoordinateSystem(
          "coords",
          viskores::cont::make_ArrayHandleSOA(sampling_points_xs,
                                               sampling_points_ys,
                                               zs)));
        viskores::cont::ArrayHandle<viskores::Id> connectivity;
        connectivity.Allocate(sampling_num_samples);
        auto connectivity_portal = connectivity.WritePortal();
        for(int point = 0; point < sampling_num_samples; ++point)
          connectivity_portal.Set(point, point);
        viskores::cont::CellSetSingleType<> cell_set;
        cell_set.Fill(sampling_num_samples, 1, 1, connectivity);
        local_res.SetCellSet(cell_set);
      }
      else if(sampling_dims[2] <= 1.)
      {
        local_res = viskores::cont::DataSetBuilderUniform::Create(
          Vec2_f64(sampling_dims[0], sampling_dims[1]),
          Vec2_f64(sampling_origin[0], sampling_origin[1]),
          Vec2_f64(m_spacing[0], m_spacing[1]));
      }
      else
      {
        local_res = viskores::cont::DataSetBuilderUniform::Create(
          sampling_dims, sampling_origin, m_spacing);
      }

      const viskores::Id number_of_points =
        local_res.GetCoordinateSystem().GetNumberOfPoints();
      viskores::cont::ArrayHandle<viskores::UInt8> invalid_mask;
      invalid_mask.AllocateAndFill(number_of_points, 2);
      local_res.AddPointField("valid_mask", invalid_mask);
      for(size_t field_index = 0; field_index < m_fields.size(); ++field_index)
      {
        local_res.AddField(detail::MakeEmptyField(
          m_fields[field_index],
          field_ids[field_index],
          static_cast<int>(number_of_points),
          viskores::cont::Field::Association::Points,
          m_invalid_value));
      }
      return local_res;
    }
    for(const viskores::Id donor_domain_id : donor_domain_ids)
    {
      if(donor_data.HasDomainId(donor_domain_id))
      {
        viskores::cont::DataSet dom = donor_data.GetDomainById(donor_domain_id);
        for(const auto &field_name : m_fields)
        {
          vtkh::viskoresProbe probe;
          if(sample_geometry != nullptr)
          {
            probe.setGeometry(*sample_geometry);
          }
          else if(m_is_points)
          {
            probe.setPoints(sampling_points_xs,
                            sampling_points_ys,
                            sampling_points_zs);
          }
          else
          {
            probe.setBoxDims(sampling_dims);
            probe.setBoxOrigin(sampling_origin);
            probe.setBoxSpacing(m_spacing);
          }
          probe.setInvalidValue(m_invalid_value);
          auto dataset = probe.Run(dom);
          viskores::cont::Field tmp_field = dataset.GetField(field_name);

#if _DEBUG 
          std::cerr <<"UNIFORM GRID OUTPUT START: " << std::endl;
          dataset.PrintSummary(std::cerr);
          std::cerr <<"UNIFORM GRID OUTPUT END" << std::endl;
#endif
          viskores::cont::Field valid_field;
          if(tmp_field.IsPointField())
          {
            viskores::cont::Field point_field = dataset.GetPointField("HIDDEN");
            valid_field = point_field;
          }
          else
          {
            viskores::cont::Field cell_field = dataset.GetCellField("HIDDEN");
            valid_field = cell_field;
          }

          std::string cs_name = dataset.GetCoordinateSystemName();
          if(!local_res.HasCoordinateSystem(cs_name))
          {
            local_res.CopyStructure(dataset);
            local_res.AddField("valid_mask", valid_field.GetAssociation(), valid_field.GetData());
          }

          if(!local_res.HasField(field_name))
          {
            local_res.AddField(tmp_field);
          }
          else
          {
            vtkh::detail::LocalReduceField localreducefield(local_res,
                                                            tmp_field,
                                                            valid_field,
                                                            field_name,
                                                            m_invalid_value);
            localreducefield.LocalReduce();
          }
        }
      }
    }
    return local_res;
  };

  std::vector<viskores::cont::DataSet> local_results;
  std::vector<viskores::Id> local_result_domain_ids;
#ifdef VTKH_PARALLEL
  std::vector<detail::RelocatedTarget> local_topology_results;
#endif
#ifdef VTKH_PARALLEL
  if(participates)
  {
#endif
  if(m_is_topology)
  {
#ifdef VTKH_PARALLEL
    if(distributed_topology)
    {
      for(const auto &target : relocated_targets)
      {
        detail::RelocatedTarget result = target;
        result.Data = sample_domain(*sampling_input, &target.Data);
        local_topology_results.push_back(std::move(result));
      }
    }
    else
#endif
    {
      const int num_topology_domains = static_cast<int>(m_topology_domains.size());
      for(int i = 0; i < num_topology_domains; ++i)
      {
        local_results.push_back(sample_domain(*this->m_input,
                                              &m_topology_domains[i]));
        local_result_domain_ids.push_back(m_topology_domain_ids[i]);
      }
    }
  }
  else
  {
    local_results.push_back(sample_domain(*sampling_input, nullptr));
    local_result_domain_ids.push_back(0);
  }
#ifdef VTKH_PARALLEL
  }
#endif

#if _DEBUG 
  for(size_t i = 0; i < local_results.size(); ++i)
  {
    std::cerr <<" LOCAL RES START" << std::endl;
    local_results[i].PrintSummary(std::cerr);
    std::cerr <<" LOCAL RES END" << std::endl;
  }
#endif


#ifdef VTKH_PARALLEL
  if(participates && distributed_topology)
  {
    const std::vector<detail::RelocatedTarget> returned_targets =
      detail::ReturnTargets(local_topology_results, mpi_comm);
    for(const auto &target : returned_targets)
    {
      const viskores::Id output_domain_id =
        target.SourceDomain * static_cast<viskores::Id>(par_size) +
        static_cast<viskores::Id>(target.Partition);
      this->m_output->AddDomain(target.Data, output_domain_id);
    }
  }
  else if(participates && m_is_topology)
  {
    for(size_t i = 0; i < local_results.size(); ++i)
    {
      viskores::cont::DataSet reduced_output;
      reduced_output.CopyStructure(local_results[i]);

      for(size_t field_index = 0; field_index < m_fields.size(); ++field_index)
      {
        const auto &field_name = m_fields[field_index];
        viskores::cont::DataSet reduced;
        viskores::Id field_id = field_ids[field_index];
        const int num_values = static_cast<int>(local_results[i].GetField(field_name).GetData().GetNumberOfValues());
        vtkh::detail::GlobalReduceField g_reducefield(local_results[i],
                                                       field_name,
                                                       m_invalid_value,
                                                       num_values,
                                                       field_id,
                                                       reduced,
                                                       sample_comm);
        g_reducefield.Reduce();
        viskores::cont::Field reduced_field = reduced.GetField(field_name);
        reduced_output.AddField(reduced_field);
      }

      if(sample_rank == 0)
      {
        this->m_output->AddDomain(reduced_output, local_result_domain_ids[i]);
      }
    }
  }
  else if(participates && (distributed_uniform || distributed_points))
  {
    this->m_output->AddDomain(local_results[0], par_rank);
  }
  else if(participates)
  {
    //take uniform sampled grid and reduce to root process
    viskores::cont::DataSet reduced_output;
    reduced_output.CopyStructure(local_results[0]);
  
    for(size_t field_index = 0; field_index < m_fields.size(); ++field_index)
    {
      const auto &field_name = m_fields[field_index];
      viskores::cont::DataSet reduced;
      viskores::Id field_id = field_ids[field_index];
      vtkh::detail::GlobalReduceField g_reducefield(local_results[0], field_name, m_invalid_value, sampling_num_samples, field_id, reduced, sample_comm);
      g_reducefield.Reduce();
      viskores::cont::Field reduced_field = reduced.GetField(field_name);
      reduced_output.AddField(reduced_field);
    }
  
    if(sample_rank == 0)
    {
      this->m_output->AddDomain(reduced_output, 0);
    }
  }

#if _DEBUG 
  //change to desired rank for output 
    if(par_rank == 0)
    {
      //this->m_output->AddDomain(output,0);
      //this->m_output->AddDomain(local_res,0);
      std::cerr << "FINAL OUTPUT START" << std::endl;
      this->m_output->PrintSummary(std::cerr); 
      std::cerr << "FINAL OUTPUT END---------------------" << std::endl;
    }
    std::cerr <<" PAR RANK " << par_rank << " at the very end" << std::endl;
#endif //end _DEBUG
  if(sample_comm != mpi_comm && sample_comm != MPI_COMM_NULL)
    MPI_Comm_free(&sample_comm);
#else //serial
  for(size_t i = 0; i < local_results.size(); ++i)
  {
    this->m_output->AddDomain(local_results[i], local_result_domain_ids[i]);
  }
#endif
}

//---------------------------------------------------------------------------//
void
Sample::PostExecute()
{
  Filter::PostExecute();
}

//---------------------------------------------------------------------------//
std::string
Sample::GetName() const
{
  return "vtkh::Sample";
}
//---------------------------------------------------------------------------//
void
Sample::Line(int num_samples,
             double x_start,
             double y_start,
             double z_start,
             double x_end,
             double y_end,
             double z_end)

{
    m_is_points = true;
    m_is_topology = false;
    m_num_samples = num_samples;

    int line_spatial_num_points = 3;
    // check for 2d case
    if(z_start == z_end)
    {
        line_spatial_num_points = 2;
    }

    // alloc array handles to hold num_samples
    // alloc xs, ys
    m_points_xs.Allocate(num_samples);
    m_points_ys.Allocate(num_samples);
    if(line_spatial_num_points ==3)
    {
      // alloc z
      m_points_zs.Allocate(num_samples);
    }
    else
    {
      m_points_zs.Allocate(0);
    }

    double line_dpos   = 1.0 / double(num_samples);

    for(int i=0;i<num_samples;i++)
    {
        double line_pos = i * line_dpos;
        double x = (x_end - x_start) * line_pos + x_start;
        double y = (y_end - y_start) * line_pos + y_start;
        m_points_xs.WritePortal().Set(i,x);
        m_points_ys.WritePortal().Set(i,y);

        if(line_spatial_num_points ==3)
        {
            double z = (z_end - z_start) * line_pos + z_start;
            m_points_zs.WritePortal().Set(i,z);
        }
    }
}

//---------------------------------------------------------------------------//
void
Sample::Box(int *num_points,
            double x_start,
            double y_start,
            double z_start,
            double x_end,
            double y_end,
            double z_end)

{
  m_is_points = true;
  m_is_topology = false;
  m_num_samples = num_points[0]*num_points[1]*num_points[2];

  // alloc array handles to hold num_samples
  // alloc xs, ys, zs
  m_points_xs.Allocate(m_num_samples);
  m_points_ys.Allocate(m_num_samples);
  m_points_zs.Allocate(m_num_samples);
  
  auto x_portal = m_points_xs.WritePortal();
  auto y_portal = m_points_ys.WritePortal();
  auto z_portal = m_points_zs.WritePortal();
  
  const int Nx = num_points[0];
  const int Ny = num_points[1];
  const int Nz = num_points[2];
  //unset *_start&*_end are both set to (max-min)/2
  const double dx = (Nx > 1) ? (x_end - x_start) / double(Nx - 1) : 0.0;
  const double dy = (Ny > 1) ? (y_end - y_start) / double(Ny - 1) : 0.0;
  const double dz = (Nz > 1) ? (z_end - z_start) / double(Nz - 1) : 0.0;

#if _DEBUG 
  std::cerr << "Nx: " << Nx << " Ny: " << Ny << " Nz: " << Nz << std::endl;
  
  std::cerr << "x_start: " << x_start << " x_end: " << x_end << std::endl;
  std::cerr << "y_start: " << y_start << " y_end: " << y_end << std::endl;
  std::cerr << "z_start: " << z_start << " z_end: " << z_end << std::endl;
  std::cerr << "dx: " << dx << " dy: " << dy << " dz: " << dz << std::endl;
#endif
  
  int idx = 0;
  for (int i = 0; i < Nx; ++i)
  {
    double x = (Nx > 1) ? (x_start + i * dx) : x_start;
    for (int j = 0; j < Ny; ++j)
    {
      double y = (Ny > 1) ? (y_start + j * dy) : y_start;
      for (int k = 0; k < Nz; ++k)
      {
        double z = (Nz > 1) ? (z_start + k * dz) : z_start;
        x_portal.Set(idx, x);
        y_portal.Set(idx, y);
        z_portal.Set(idx, z);
#if _DEBUG 
        std::cerr << "i: " << i << " j: " << j << " k: " << k << " x: " << x << " y: " << y << " z: " << z << std::endl;
        std::cerr << "idx: " << idx << std::endl;
#endif
        idx++;
      }
    }
  }
}

//---------------------------------------------------------------------------//
void
Sample::Plane(const Vec3_f64 point,
              const Vec3_f64 normal,
              const Vec2_f64 dims,
              const Vec2_f64 spacing,
              const int axes[2])
{
  m_is_points = true;
  m_is_topology = false;

  const int dim_1 = dims[0] > 0 ? static_cast<int>(dims[0]) : 1;
  const int dim_2 = dims[1] > 0 ? static_cast<int>(dims[1]) : 1;
  m_num_samples = dim_1 * dim_2;

  Vec3_f64 n = normal;
  const viskores::Float64 n_mag =
    std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
  if(n_mag == 0.0)
  {
    throw Error("Sample::Plane normal must not be the zero vector");
  }
  n[0] /= n_mag;
  n[1] /= n_mag;
  n[2] /= n_mag;

  Vec3_f64 dirs[2];
  for(int i = 0; i < 2; ++i)
  {
    Vec3_f64 axis_dir = {0.0, 0.0, 0.0};
    axis_dir[axes[i]] = 1.0;

    const viskores::Float64 projection =
      axis_dir[0] * n[0] + axis_dir[1] * n[1] + axis_dir[2] * n[2];
    Vec3_f64 dir = {
      axis_dir[0] - projection * n[0],
      axis_dir[1] - projection * n[1],
      axis_dir[2] - projection * n[2]
    };

    const viskores::Float64 dir_mag =
      std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
    if(dir_mag == 0.0)
    {
      throw Error("Sample::Plane axis direction is parallel to the plane normal");
    }

    dirs[i][0] = dir[0] / dir_mag;
    dirs[i][1] = dir[1] / dir_mag;
    dirs[i][2] = dir[2] / dir_mag;
  }

  m_points_xs.Allocate(m_num_samples);
  m_points_ys.Allocate(m_num_samples);
  m_points_zs.Allocate(m_num_samples);

  auto x_portal = m_points_xs.WritePortal();
  auto y_portal = m_points_ys.WritePortal();
  auto z_portal = m_points_zs.WritePortal();

  const viskores::Float64 center_1 = 0.5 * static_cast<viskores::Float64>(dim_1 - 1);
  const viskores::Float64 center_2 = 0.5 * static_cast<viskores::Float64>(dim_2 - 1);

  int idx = 0;
  for(int i = 0; i < dim_1; ++i)
  {
    const viskores::Float64 i_offset =
      (static_cast<viskores::Float64>(i) - center_1) * spacing[0];
    for(int j = 0; j < dim_2; ++j)
    {
      const viskores::Float64 j_offset =
        (static_cast<viskores::Float64>(j) - center_2) * spacing[1];
      const Vec3_f64 p = {
        point[0] + i_offset * dirs[0][0] + j_offset * dirs[1][0],
        point[1] + i_offset * dirs[0][1] + j_offset * dirs[1][1],
        point[2] + i_offset * dirs[0][2] + j_offset * dirs[1][2]
      };
      x_portal.Set(idx, p[0]);
      y_portal.Set(idx, p[1]);
      z_portal.Set(idx, p[2]);
      ++idx;
    }
  }
}
//---------------------------------------------------------------------------//
void
Sample::Points(viskores::cont::ArrayHandle<viskores::Float64> xs,
               viskores::cont::ArrayHandle<viskores::Float64> ys,
               viskores::cont::ArrayHandle<viskores::Float64> zs)
{
  m_is_points = true;
  m_is_topology = false;
  m_num_samples = xs.GetNumberOfValues();
  m_points_xs = xs;
  m_points_ys = ys;
  m_points_zs = zs;
}

//---------------------------------------------------------------------------//
void
Sample::UniformGrid(const Vec3_f64 dims,
                    const Vec3_f64 origin,
                    const Vec3_f64 spacing)
{
  m_is_points = false; 
  m_is_topology = false;
  m_dims = dims;
  m_origin = origin;
  m_spacing = spacing;
  m_num_samples = (m_dims[0] > 0) ? m_dims[0] : 1; 
  m_num_samples = (m_dims[1] > 0) ? m_num_samples*m_dims[1] : m_num_samples; 
  m_num_samples = (m_dims[2] > 0) ? m_num_samples*m_dims[2] : m_num_samples; 

}

//---------------------------------------------------------------------------//
void
Sample::Topology(const std::vector<viskores::cont::DataSet> &domains,
                 const std::vector<viskores::Id> &domain_ids)
{
  if(domains.size() != domain_ids.size())
  {
    throw Error("Sample::Topology requires matching domain and domain id counts");
  }

  m_is_topology = true;
  m_is_points = false;
  m_topology_domains = domains;
  m_topology_domain_ids = domain_ids;
}

//---------------------------------------------------------------------------//
void
Sample::Fields(const std::vector<std::string> fields)
{
  m_fields = fields;
}

//---------------------------------------------------------------------------//
void
Sample::InvalidValue(const viskores::Float64 invalid_value)
{
  m_invalid_value = invalid_value;
}

//---------------------------------------------------------------------------//
void
Sample::SetOutputDistribution(OutputDistribution distribution)
{
  m_output_distribution = distribution;
}

//---------------------------------------------------------------------------//
Sample::OutputDistribution
Sample::GetOutputDistribution() const
{
  return m_output_distribution;
}

} // namespace vtkh
