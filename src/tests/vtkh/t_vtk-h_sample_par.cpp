//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other Ascent
// Project developers. See top-level LICENSE AND COPYRIGHT files for dates and
// other details. No copyright assignment is required to contribute to Ascent.
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

#include "gtest/gtest.h"

#include <vtkh/DataSet.hpp>
#include <vtkh/filters/Sample.hpp>
#include <vtkh/filters/SamplingPartition.hpp>
#include <vtkh/vtkh.hpp>

#include <viskores/cont/ArrayHandle.h>
#include <viskores/cont/DataSetBuilderUniform.h>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <vector>

TEST(vtkh_sample_par, spatial_partition_is_identical_and_complete)
{
  int rank;
  int size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  vtkh::SetMPICommHandle(MPI_Comm_c2f(MPI_COMM_WORLD));

  std::vector<vtkh::detail::SamplingPoint> desired_points;
  if(rank == 0)
  {
    for(int i = 0; i < size * 4; ++i)
      desired_points.emplace_back(static_cast<double>(i), 0., 0.);
  }

  const double upper = static_cast<double>(std::max(1, size * 4 - 1));
  double bounds[6] = { 0., upper, 0., 0., 0., 0. };
  vtkh::detail::SpatialPartition partition;
  partition.CreatePartition(desired_points, {}, {}, bounds);

  const auto &leaves = partition.GetBoundaries();
  ASSERT_EQ(leaves.size(), static_cast<size_t>(size));

  std::vector<double> local_bounds;
  local_bounds.reserve(leaves.size() * 6);
  for(const auto &leaf : leaves)
    local_bounds.insert(local_bounds.end(), leaf.begin(), leaf.end());

  std::vector<double> rank_zero_bounds(local_bounds.size());
  if(rank == 0)
    rank_zero_bounds = local_bounds;
  MPI_Bcast(rank_zero_bounds.data(),
            static_cast<int>(rank_zero_bounds.size()),
            MPI_DOUBLE,
            0,
            MPI_COMM_WORLD);
  EXPECT_EQ(local_bounds, rank_zero_bounds);

  if(size > 1)
  {
    bool tested_split = false;
    for(size_t low = 0; low < leaves.size() && !tested_split; ++low)
    {
      for(size_t high = low + 1; high < leaves.size() && !tested_split; ++high)
      {
        for(int axis = 0; axis < 3 && !tested_split; ++axis)
        {
          if(leaves[low][2 * axis + 1] != leaves[high][2 * axis])
            continue;

          double point[3];
          bool overlaps = true;
          for(int other = 0; other < 3; ++other)
          {
            const double lo = std::max(leaves[low][2 * other],
                                       leaves[high][2 * other]);
            const double hi = std::min(leaves[low][2 * other + 1],
                                       leaves[high][2 * other + 1]);
            overlaps = overlaps && lo <= hi;
            point[other] = (lo + hi) / 2.;
          }
          if(overlaps)
          {
            point[axis] = leaves[high][2 * axis];
            int expected_owner = -1;
            for(size_t candidate = 0; candidate < leaves.size(); ++candidate)
            {
              bool contains = true;
              for(int candidate_axis = 0; candidate_axis < 3; ++candidate_axis)
              {
                contains = contains &&
                  point[candidate_axis] >= leaves[candidate][2 * candidate_axis] &&
                  point[candidate_axis] <= leaves[candidate][2 * candidate_axis + 1];
              }
              if(contains)
                expected_owner = static_cast<int>(candidate);
            }
            EXPECT_EQ(partition.GetProcessor(point), expected_owner);
            tested_split = true;
          }
        }
      }
    }
    EXPECT_TRUE(tested_split);
  }
}

TEST(vtkh_sample_par, uniform_grid_reduced_participants)
{
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  vtkh::SetMPICommHandle(MPI_Comm_c2f(MPI_COMM_WORLD));

  const viskores::Id3 dimensions(4, 4, 4);
  const viskores::Vec3f_64 origin(100. * rank, 0., 0.);
  const viskores::Vec3f_64 spacing(1., 1., 1.);
  viskores::cont::DataSet domain =
    viskores::cont::DataSetBuilderUniform::Create(dimensions, origin, spacing);

  const viskores::Id num_points = domain.GetCoordinateSystem().GetNumberOfPoints();
  viskores::cont::ArrayHandle<viskores::Float64> values;
  values.AllocateAndFill(num_points, static_cast<viskores::Float64>(rank + 1));
  domain.AddPointField("value", values);

  vtkh::DataSet input;
  input.AddDomain(domain, rank);

  vtkh::Sample sample;
  EXPECT_EQ(sample.GetOutputDistribution(),
            vtkh::Sample::OutputDistribution::Root);
  sample.UniformGrid(viskores::Vec3f_64(3., 3., 3.),
                     viskores::Vec3f_64(0., 0., 0.),
                     viskores::Vec3f_64(1., 1., 1.));
  sample.Fields({ "value" });
  sample.InvalidValue(-1.);
  sample.SetInput(&input);
  sample.Update();

  vtkh::DataSet *output = sample.GetOutput();
  EXPECT_EQ(output->GetNumberOfDomains(), rank == 0 ? 1 : 0);

  if(rank == 0)
  {
    viskores::cont::DataSet result = output->GetDomain(0);
    viskores::cont::ArrayHandle<viskores::Float64> sampled_values;
    result.GetPointField("value").GetData().AsArrayHandle(sampled_values);
    auto portal = sampled_values.ReadPortal();
    ASSERT_EQ(sampled_values.GetNumberOfValues(), 27);
    for(viskores::Id i = 0; i < sampled_values.GetNumberOfValues(); ++i)
      EXPECT_DOUBLE_EQ(portal.Get(i), 1.);
  }

  delete output;
}

TEST(vtkh_sample_par, uniform_grid_distributed_output)
{
  int rank;
  int size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  vtkh::SetMPICommHandle(MPI_Comm_c2f(MPI_COMM_WORLD));

  const viskores::Id3 dimensions(4, 4, 4);
  const viskores::Vec3f_64 origin(3. * rank, 0., 0.);
  const viskores::Vec3f_64 spacing(1., 1., 1.);
  viskores::cont::DataSet domain = viskores::cont::DataSetBuilderUniform::Create(dimensions, origin, spacing);


  const viskores::Id number_of_points = domain.GetCoordinateSystem().GetNumberOfPoints();
  viskores::cont::ArrayHandle<viskores::Float64> values;
  viskores::cont::ArrayHandle<viskores::Float64> second_values;
  values.Allocate(number_of_points);
  second_values.Allocate(number_of_points);
  auto values_portal = values.WritePortal();
  auto second_values_portal = second_values.WritePortal();
  auto coordinates = domain.GetCoordinateSystem().GetDataAsMultiplexer();
  auto coordinates_portal = coordinates.ReadPortal();
  for(viskores::Id point = 0; point < number_of_points; ++point)
  {
    values_portal.Set(point, coordinates_portal.Get(point)[0]);
    second_values_portal.Set(point, 2. * coordinates_portal.Get(point)[0] + 1.);
  }
  domain.AddPointField("x_value", values);
  domain.AddPointField("second_value", second_values);

  vtkh::DataSet input;
  input.AddDomain(domain, rank);

  vtkh::Sample sample;
  sample.UniformGrid(viskores::Vec3f_64(3 * size + 1, 4., 4.),
                     viskores::Vec3f_64(0., 0., 0.),
                     viskores::Vec3f_64(1., 1., 1.));
  sample.Fields({ "x_value", "second_value" });
  sample.InvalidValue(-1.);
  sample.SetOutputDistribution(vtkh::Sample::OutputDistribution::Distributed);
  sample.SetInput(&input);
  sample.Update();

  vtkh::DataSet *output = sample.GetOutput();
  ASSERT_LE(output->GetNumberOfDomains(), 1);

  viskores::Id local_points = 0;
  if(output->GetNumberOfDomains() == 1)
  {
    viskores::cont::DataSet result = output->GetDomainById(rank);
    auto result_coordinates = result.GetCoordinateSystem().GetDataAsMultiplexer();

    viskores::cont::ArrayHandle<viskores::Float64> sampled_values;
    viskores::cont::ArrayHandle<viskores::Float64> sampled_second_values;
    result.GetPointField("x_value").GetData().AsArrayHandle(sampled_values);
    result.GetPointField("second_value").GetData().AsArrayHandle(sampled_second_values);

    ASSERT_EQ(sampled_values.GetNumberOfValues(),
              result_coordinates.GetNumberOfValues());
    ASSERT_EQ(sampled_second_values.GetNumberOfValues(),
              result_coordinates.GetNumberOfValues());

    auto result_coordinates_portal = result_coordinates.ReadPortal();
    auto sampled_values_portal = sampled_values.ReadPortal();
    auto sampled_second_values_portal = sampled_second_values.ReadPortal();
    for(viskores::Id point = 0; point < sampled_values.GetNumberOfValues(); ++point)
    {
      EXPECT_DOUBLE_EQ(sampled_values_portal.Get(point),
                       result_coordinates_portal.Get(point)[0]);
      EXPECT_DOUBLE_EQ(sampled_second_values_portal.Get(point),
                       2. * result_coordinates_portal.Get(point)[0] + 1.);
    }
    local_points = sampled_values.GetNumberOfValues();
  }

  viskores::Id global_points = 0;
  MPI_Allreduce(&local_points,
                &global_points,
                1,
                MPI_LONG_LONG,
                MPI_SUM,
                MPI_COMM_WORLD);
  EXPECT_EQ(global_points, static_cast<viskores::Id>((3 * size + 1) * 4 * 4));

  int local_domains = output->GetNumberOfDomains();
  int global_domains = 0;
  MPI_Allreduce(&local_domains,
                &global_domains,
                1,
                MPI_INT,
                MPI_SUM,
                MPI_COMM_WORLD);
  EXPECT_GT(global_domains, 1);

  delete output;
}

TEST(vtkh_sample_par, topology_distributed_returns_to_source_rank)
{
  int rank;
  int size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  vtkh::SetMPICommHandle(MPI_Comm_c2f(MPI_COMM_WORLD));

  const viskores::Vec3f_64 spacing(1., 1., 1.);
  viskores::cont::DataSet donor = viskores::cont::DataSetBuilderUniform::Create(
                                    viskores::Id3(4, 4, 4),
                                    viskores::Vec3f_64(3. * rank, 0., 0.),
                                    spacing);
  const viskores::Id donor_points = donor.GetCoordinateSystem().GetNumberOfPoints();
  viskores::cont::ArrayHandle<viskores::Float64> values;
  values.Allocate(donor_points);
  auto values_portal = values.WritePortal();
  auto donor_coordinates = donor.GetCoordinateSystem().GetDataAsMultiplexer();
  auto donor_coordinates_portal = donor_coordinates.ReadPortal();
  for(viskores::Id point = 0; point < donor_points; ++point)
    values_portal.Set(point, donor_coordinates_portal.Get(point)[0]);
  donor.AddPointField("x_value", values);

  vtkh::DataSet input;
  input.AddDomain(donor, rank);

  const int spatial_owner = size - rank - 1;
  viskores::cont::DataSet target = viskores::cont::DataSetBuilderUniform::Create(
                                     viskores::Id3(3, 3, 3),
                                     viskores::Vec3f_64(3. * spatial_owner + 0.5, 0.5, 0.5),
                                     spacing);

  vtkh::Sample sample;
  sample.Topology({ target }, { rank });
  sample.Fields({ "x_value" });
  sample.InvalidValue(-1.);
  sample.SetOutputDistribution(vtkh::Sample::OutputDistribution::Distributed);
  sample.SetInput(&input);
  sample.Update();

  vtkh::DataSet *output = sample.GetOutput();
  ASSERT_GT(output->GetNumberOfDomains(), 0);
  viskores::Id local_cells = 0;
  for(const viskores::Id domain_id : output->GetDomainIds())
  {
    const viskores::cont::DataSet result = output->GetDomainById(domain_id);
    local_cells += result.GetNumberOfCells();
    auto result_coordinates = result.GetCoordinateSystem().GetDataAsMultiplexer();
    viskores::cont::ArrayHandle<viskores::Float64> sampled_values;
    result.GetPointField("x_value").GetData().AsArrayHandle(sampled_values);
    ASSERT_EQ(sampled_values.GetNumberOfValues(),
              result_coordinates.GetNumberOfValues());
    auto result_coordinates_portal = result_coordinates.ReadPortal();
    auto sampled_values_portal = sampled_values.ReadPortal();
    for(viskores::Id point = 0; point < sampled_values.GetNumberOfValues(); ++point)
    {
      EXPECT_DOUBLE_EQ(sampled_values_portal.Get(point),
                       result_coordinates_portal.Get(point)[0]);
    }
  }
  EXPECT_EQ(local_cells, 8);
  delete output;
}

TEST(vtkh_sample_par, topology_distributed_duplicates_crossing_donor_cells)
{
  int rank;
  int size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  vtkh::SetMPICommHandle(MPI_Comm_c2f(MPI_COMM_WORLD));

  vtkh::DataSet input;
  if(rank == 0)
  {
    viskores::cont::DataSet donor = viskores::cont::DataSetBuilderUniform::Create(
                                      viskores::Id3(2, 2, 2),
                                      viskores::Vec3f_64(0., 0., 0.),
                                      viskores::Vec3f_64(2. * size, 1., 1.));
    auto coordinates = donor.GetCoordinateSystem().GetDataAsMultiplexer();
    viskores::cont::ArrayHandle<viskores::Float64> values;
    values.Allocate(coordinates.GetNumberOfValues());
    auto coordinates_portal = coordinates.ReadPortal();
    auto values_portal = values.WritePortal();
    for(viskores::Id point = 0; point < coordinates.GetNumberOfValues(); ++point)
      values_portal.Set(point, coordinates_portal.Get(point)[0]);
    donor.AddPointField("x_value", values);
    input.AddDomain(donor, 0);
  }

  const int spatial_owner = size - rank - 1;
  viskores::cont::DataSet target = viskores::cont::DataSetBuilderUniform::Create(
                                     viskores::Id3(2, 2, 2),
                                     viskores::Vec3f_64(2. * spatial_owner + 0.25, 0.25, 0.25),
                                     viskores::Vec3f_64(0.5, 0.5, 0.5));

  vtkh::Sample sample;
  sample.Topology({ target }, { rank });
  sample.Fields({ "x_value" });
  sample.InvalidValue(-1.);
  sample.SetOutputDistribution(vtkh::Sample::OutputDistribution::Distributed);
  sample.SetInput(&input);
  sample.Update();

  vtkh::DataSet *output = sample.GetOutput();
  ASSERT_EQ(output->GetNumberOfDomains(), 1);
  const auto result = output->GetDomain(0);
  EXPECT_EQ(result.GetNumberOfCells(), 1);
  auto result_coordinates = result.GetCoordinateSystem().GetDataAsMultiplexer();
  viskores::cont::ArrayHandle<viskores::Float64> sampled_values;
  result.GetPointField("x_value").GetData().AsArrayHandle(sampled_values);
  ASSERT_EQ(sampled_values.GetNumberOfValues(),
            result_coordinates.GetNumberOfValues());
  auto result_coordinates_portal = result_coordinates.ReadPortal();
  auto sampled_values_portal = sampled_values.ReadPortal();
  for(viskores::Id point = 0; point < sampled_values.GetNumberOfValues(); ++point)
    EXPECT_NEAR(sampled_values_portal.Get(point),
                result_coordinates_portal.Get(point)[0],
                1.e-12);
  delete output;
}

TEST(vtkh_sample_par, points_distributed_output)
{
  int rank;
  int size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  vtkh::SetMPICommHandle(MPI_Comm_c2f(MPI_COMM_WORLD));

  viskores::cont::DataSet donor = viskores::cont::DataSetBuilderUniform::Create(

                                    viskores::Id3(4, 4, 4),
                                    viskores::Vec3f_64(3. * rank, 0., 0.),
                                    viskores::Vec3f_64(1., 1., 1.));
  auto coordinates = donor.GetCoordinateSystem().GetDataAsMultiplexer();
  viskores::cont::ArrayHandle<viskores::Float64> values;
  values.Allocate(coordinates.GetNumberOfValues());
  auto coordinates_portal = coordinates.ReadPortal();
  auto values_portal = values.WritePortal();
  for(viskores::Id point = 0; point < coordinates.GetNumberOfValues(); ++point)
    values_portal.Set(point, coordinates_portal.Get(point)[0]);
  donor.AddPointField("x_value", values);
  vtkh::DataSet input;
  input.AddDomain(donor, rank);

  std::vector<double> point_xs(static_cast<size_t>(size));
  std::vector<double> point_ys(static_cast<size_t>(size), 1.5);
  std::vector<double> point_zs(static_cast<size_t>(size), 1.5);
  for(int point = 0; point < size; ++point)
    point_xs[static_cast<size_t>(point)] = 3. * point + 1.5;

  vtkh::Sample sample;
  sample.Points(viskores::cont::make_ArrayHandle(point_xs, viskores::CopyFlag::On),
                viskores::cont::make_ArrayHandle(point_ys, viskores::CopyFlag::On),
                viskores::cont::make_ArrayHandle(point_zs, viskores::CopyFlag::On));
  sample.Fields({ "x_value" });
  sample.InvalidValue(-1.);
  sample.SetOutputDistribution(vtkh::Sample::OutputDistribution::Distributed);
  sample.SetInput(&input);
  sample.Update();

  vtkh::DataSet *output = sample.GetOutput();
  ASSERT_LE(output->GetNumberOfDomains(), 1);
  viskores::Id local_points = 0;
  if(output->GetNumberOfDomains() == 1)
  {
    const viskores::cont::DataSet result = output->GetDomain(0);
    auto result_coordinates = result.GetCoordinateSystem().GetDataAsMultiplexer();
    viskores::cont::ArrayHandle<viskores::Float64> sampled_values;
    result.GetPointField("x_value").GetData().AsArrayHandle(sampled_values);
    auto result_coordinates_portal = result_coordinates.ReadPortal();
    auto sampled_values_portal = sampled_values.ReadPortal();
    for(viskores::Id point = 0; point < sampled_values.GetNumberOfValues(); ++point)
      EXPECT_DOUBLE_EQ(sampled_values_portal.Get(point),
                       result_coordinates_portal.Get(point)[0]);
    local_points = sampled_values.GetNumberOfValues();
  }
  viskores::Id global_points = 0;
  MPI_Allreduce(&local_points, &global_points, 1, MPI_LONG_LONG, MPI_SUM,
                MPI_COMM_WORLD);
  EXPECT_EQ(global_points, size);
  delete output;
}

TEST(vtkh_sample_par, distributed_no_overlap_with_empty_donor_ranks)
{
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  vtkh::SetMPICommHandle(MPI_Comm_c2f(MPI_COMM_WORLD));

  vtkh::DataSet input;
  if(rank == 0)
  {
    viskores::cont::DataSet donor = viskores::cont::DataSetBuilderUniform::Create(
                                      viskores::Id3(4, 4, 4),
                                      viskores::Vec3f_64(0., 0., 0.),
                                      viskores::Vec3f_64(1., 1., 1.));
    viskores::cont::ArrayHandle<viskores::Float64> values;
    values.AllocateAndFill(donor.GetCoordinateSystem().GetNumberOfPoints(), 1.);
    donor.AddPointField("value", values);
    input.AddDomain(donor, 0);
  }

  vtkh::Sample sample;
  sample.UniformGrid(viskores::Vec3f_64(5., 2., 2.),
                     viskores::Vec3f_64(100., 0., 0.),
                     viskores::Vec3f_64(1., 1., 1.));
  sample.Fields({ "value" });
  sample.InvalidValue(-7.);
  sample.SetOutputDistribution(vtkh::Sample::OutputDistribution::Distributed);
  sample.SetInput(&input);
  sample.Update();

  vtkh::DataSet *output = sample.GetOutput();
  viskores::Id local_points = 0;
  for(const viskores::Id domain_id : output->GetDomainIds())
  {
    const auto result = output->GetDomainById(domain_id);
    viskores::cont::ArrayHandle<viskores::Float64> sampled_values;
    result.GetPointField("value").GetData().AsArrayHandle(sampled_values);
    auto portal = sampled_values.ReadPortal();
    for(viskores::Id point = 0; point < sampled_values.GetNumberOfValues(); ++point)
      EXPECT_DOUBLE_EQ(portal.Get(point), -7.);
    local_points += sampled_values.GetNumberOfValues();
  }
  viskores::Id global_points = 0;
  MPI_Allreduce(&local_points, &global_points, 1, MPI_LONG_LONG, MPI_SUM,
                MPI_COMM_WORLD);
  EXPECT_EQ(global_points, 20);
  delete output;
}

int main(int argc, char **argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  MPI_Init(&argc, &argv);
  const int result = RUN_ALL_TESTS();
  MPI_Finalize();
  return result;
}
