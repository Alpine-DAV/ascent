//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other Ascent
// Project developers. See top-level LICENSE AND COPYRIGHT files for dates and
// other details. No copyright assignment is required to contribute to Ascent.
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

//-----------------------------------------------------------------------------
///
/// file: t_ascent_vtkh_data_adapter.cpp
///
//-----------------------------------------------------------------------------


#include "gtest/gtest.h"
#include "t_viskores_test_utils.hpp"

#include <ascent.hpp>
#include <runtimes/ascent_vtkh_data_adapter.hpp>
#include <vtkh/utils/viskores_dataset_info.hpp>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <math.h>
#include <string>
#include <type_traits>
#include <vector>

#include <viskores/cont/ArrayCopy.h>
#include <viskores/cont/ArrayHandleRecombineVec.h>
#include <viskores/cont/ArrayHandleRuntimeVec.h>

#include <conduit_blueprint.hpp>
#include <conduit_relay.hpp>

#include "t_config.hpp"
#include "t_utils.hpp"


using namespace std;
using namespace conduit;
using namespace ascent;


index_t EXAMPLE_MESH_SIDE_DIM = 20;


//-----------------------------------------------------------------------------
TEST(ascent_data_adapter, viskores_uniform_2d_to_blueprint)
{
    Node n;
    ascent::about(n);
    // only run this test if ascent was built with viskores support
    if(n["runtimes/ascent/viskores/status"].as_string() == "disabled")
    {
        ASCENT_INFO("Ascent viskores support disabled, skipping test");
        return;
    }

    viskores::cont::DataSet ds = Make2DUniformDataSet0();
    conduit::Node blueprint;
    bool zero_copy = false;
    std::string topo_name = "topo";
    VTKHDataAdapter::ViskoresToBlueprintDataSet(&ds, blueprint,topo_name, false);
    conduit::Node info;
    bool success = conduit::blueprint::verify("mesh",blueprint,info);
    if(!success) info.print();
    EXPECT_TRUE(success);
}


//-----------------------------------------------------------------------------
TEST(ascent_data_adapter, viskores_uniform_3d_to_blueprint)
{
    Node n;
    ascent::about(n);
    // only run this test if ascent was built with viskores support
    if(n["runtimes/ascent/viskores/status"].as_string() == "disabled")
    {
        ASCENT_INFO("Ascent viskores support disabled, skipping test");
        return;
    }

    viskores::cont::DataSet ds = Make3DUniformDataSet0();
    conduit::Node blueprint;
    bool zero_copy = false;
    std::string topo_name = "topo";
    VTKHDataAdapter::ViskoresToBlueprintDataSet(&ds, blueprint,topo_name, false);
    conduit::Node info;
    bool success = conduit::blueprint::verify("mesh",blueprint,info);
    if(!success) info.print();
    EXPECT_TRUE(success);
}

//-----------------------------------------------------------------------------
TEST(ascent_data_adapter, viskores_runtime_vec_scalar_to_blueprint)
{
    Node n;
    ascent::about(n);
    if(n["runtimes/ascent/viskores/status"].as_string() == "disabled")
    {
        ASCENT_INFO("Ascent viskores support disabled, skipping test");
        return;
    }

    viskores::cont::DataSet ds = Make2DUniformDataSet0();
    // Reproduce the one-component RuntimeVec returned by MIR.
    const std::vector<viskores::Float64> expected = {10.0, 20.0, 30.0, 40.0, 50.0, 60.0};
    auto components = viskores::cont::make_ArrayHandle(expected, viskores::CopyFlag::On);
    auto runtime_values = viskores::cont::make_ArrayHandleRuntimeVec(1, components);
    ds.AddField(viskores::cont::Field("runtime_scalar", viskores::cont::Field::Association::Points, runtime_values));

    conduit::Node blueprint;
    VTKHDataAdapter::ViskoresToBlueprintDataSet(&ds, blueprint, "topo", false);

    conduit::Node info;
    EXPECT_TRUE(conduit::blueprint::verify("mesh", blueprint, info)) << info.to_yaml();
    ASSERT_TRUE(blueprint.has_path("fields/runtime_scalar/values"));
    const conduit::float64_array actual = blueprint["fields/runtime_scalar/values"].as_float64_array();
    ASSERT_EQ(actual.number_of_elements(), static_cast<conduit::index_t>(expected.size()));
    for(conduit::index_t i = 0; i < actual.number_of_elements(); ++i)
    {
      EXPECT_DOUBLE_EQ(actual[i], expected[static_cast<size_t>(i)]);
    }
}


//-----------------------------------------------------------------------------
TEST(ascent_data_adapter, viskores_rectilinear_3d_to_blueprint)
{
#ifdef VISKORES_ENABLE_KOKKOS
    vtkh::InitializeKokkos();
#endif
    Node n;
    ascent::about(n);
    // only run this test if ascent was built with viskores support
    if(n["runtimes/ascent/viskores/status"].as_string() == "disabled")
    {
        ASCENT_INFO("Ascent viskores support disabled, skipping test");
        return;
    }

    viskores::cont::DataSet ds = Make3DRectilinearDataSet0();
    conduit::Node blueprint;
    bool zero_copy = false;
    std::string topo_name = "topo";
    VTKHDataAdapter::ViskoresToBlueprintDataSet(&ds, blueprint,topo_name, false);
    conduit::Node info;
    bool success = conduit::blueprint::verify("mesh",blueprint,info);
    if(!success) info.print();
    EXPECT_TRUE(success);
}


//-----------------------------------------------------------------------------
TEST(ascent_data_adapter, viskores_rectilinear_2d_to_blueprint)
{
    Node n;
    ascent::about(n);
    // only run this test if ascent was built with viskores support
    if(n["runtimes/ascent/viskores/status"].as_string() == "disabled")
    {
        ASCENT_INFO("Ascent viskores support disabled, skipping test");
        return;
    }

    viskores::cont::DataSet ds = Make2DRectilinearDataSet0();
    conduit::Node blueprint;
    bool zero_copy = false;
    std::string topo_name = "topo";
    VTKHDataAdapter::ViskoresToBlueprintDataSet(&ds, blueprint,topo_name, false);
    conduit::Node info;
    bool success = conduit::blueprint::verify("mesh",blueprint,info);
    if(!success) info.print();
    EXPECT_TRUE(success);
}

//-----------------------------------------------------------------------------
TEST(ascent_data_adapter, viskores_rectilinear_non_float64)
{
    Node n;
    ascent::about(n);
    // only run this test if ascent was built with viskores support
    if(n["runtimes/ascent/viskores/status"].as_string() == "disabled")
    {
        ASCENT_INFO("Ascent viskores support disabled, skipping test");
        return;
    }

    Node test_data;
    const std::string data_filename = "rectilinear_mesh_int_values.root";
    const std::string data_path = conduit::utils::join_file_path(std::string(ASCENT_T_DATA_DIR), data_filename);
    conduit::relay::io::blueprint::load_mesh(data_path, test_data);

    Node verify_info;
    EXPECT_TRUE(conduit::blueprint::mesh::verify(test_data, verify_info));

    string output_path = prepare_output_dir();
    string output_file = conduit::utils::join_file_path(output_path,
                                    "tout_viskores_rectilinear");

    std::string topo_name = "image_topo";
    VTKHDataAdapter::BlueprintToViskoresDataSet(test_data["domain_000000"], false, topo_name);
}

//-----------------------------------------------------------------------------
TEST(ascent_data_adapter, viskores_explicit_single_type_to_blueprint)
{
    Node n;
    ascent::about(n);
    // only run this test if ascent was built with viskores support
    if(n["runtimes/ascent/viskores/status"].as_string() == "disabled")
    {
        ASCENT_INFO("Ascent viskores support disabled, skipping test");
        return;
    }

    viskores::cont::DataSet ds = Make3DExplicitDataSetCowNose();
    conduit::Node blueprint;
    bool zero_copy = false;
    std::string topo_name = "topo";
    VTKHDataAdapter::ViskoresToBlueprintDataSet(&ds, blueprint,topo_name, false);
    conduit::Node info;
    bool success = conduit::blueprint::verify("mesh",blueprint,info);
    if(!success) info.print();
    EXPECT_TRUE(success);


    // Write out the data set for debugging
    blueprint["state/cycle"] = 1;
    blueprint["state/domain_id"] = 0;
    string output_path = "";
    output_path = prepare_output_dir();

    string output_file = conduit::utils::join_file_path(output_path,"tout_explicit_viskores_converions");

    conduit::Node extracts;
    extracts["e1/type"]  = "relay";
    extracts["e1/params/path"] = output_file;
    extracts["e1/params/protocol"] = "blueprint/mesh/hdf5";

    conduit::Node actions;
    // add the extracts
    conduit::Node &add_extracts = actions.append();
    add_extracts["action"] = "add_extracts";
    add_extracts["extracts"] = extracts;

    Node ascent_opts;
    Ascent ascent;
    ascent.open(ascent_opts);
    ascent_opts["runtime"] = "ascent";
    ascent.publish(blueprint);
    ascent.execute(actions);
    ascent.close();

}
//-----------------------------------------------------------------------------
TEST(ascent_data_adapter, zero_copy_test)
{
    Node n;
    ascent::about(n);
    // only run this test if ascent was built with viskores support
    if(n["runtimes/ascent/viskores/status"].as_string() == "disabled")
    {
        ASCENT_INFO("Ascent viskores support disabled, skipping test");
        return;
    }

    //
    // Create an example mesh.
    //
    Node data, verify_info;
    conduit::blueprint::mesh::examples::braid("hexs",
                                              EXAMPLE_MESH_SIDE_DIM,
                                              EXAMPLE_MESH_SIDE_DIM,
                                              EXAMPLE_MESH_SIDE_DIM,
                                              data);

    EXPECT_TRUE(conduit::blueprint::mesh::verify(data,verify_info));

    ASCENT_INFO("testing zero copy bp -> viskores -> bp");


    string output_path = prepare_output_dir();
    string output_file = conduit::utils::join_file_path(output_path,"tout_contour_extract");

    //
    // Create the actions.
    //

    conduit::Node pipelines;
    // pipeline 1
    pipelines["pl1/f1/type"] = "contour";
    // filter knobs
    conduit::Node &contour_params = pipelines["pl1/f1/params"];
    contour_params["field"] = "braid";
    contour_params["iso_values"] = 0.;

    conduit::Node extracts;
    extracts["e1/type"]  = "relay";
    extracts["e1/pipeline"]  = "pl1";
    extracts["e1/params/path"] = output_file;
    extracts["e1/params/protocol"] = "blueprint/mesh/hdf5";

    conduit::Node actions;
    // add the pipeline
    conduit::Node &add_pipelines = actions.append();
    add_pipelines["action"] = "add_pipelines";
    add_pipelines["pipelines"] = pipelines;

    conduit::Node &add_extracts = actions.append();
    add_extracts["action"] = "add_extracts";
    add_extracts["extracts"] = extracts;

    //
    // Run Ascent
    //

    Ascent ascent;

    Node ascent_opts;
    ascent_opts["runtime/type"] = "ascent";
    ascent.open(ascent_opts);
    ascent.publish(data);
    ascent.execute(actions);
    ascent.close();
}

//-----------------------------------------------------------------------------
TEST(ascent_data_adapter, interleaved_vector_field_round_trip)
{
    Node n;
    ascent::about(n);
    if(n["runtimes/ascent/viskores/status"].as_string() == "disabled")
    {
        ASCENT_INFO("Ascent viskores support disabled, skipping test");
        return;
    }

    Node data, verify_info;
    conduit::blueprint::mesh::examples::braid("hexs",
                                              EXAMPLE_MESH_SIDE_DIM,
                                              EXAMPLE_MESH_SIDE_DIM,
                                              EXAMPLE_MESH_SIDE_DIM,
                                              data);
    add_interleaved_vector(data);
    EXPECT_TRUE(conduit::blueprint::mesh::verify(data, verify_info));

    const std::string topo_name = data["fields/vel_interleaved/topology"].as_string();
    viskores::cont::DataSet *ds =
        VTKHDataAdapter::BlueprintToViskoresDataSet(data, true, topo_name);

    ASSERT_NE(ds, nullptr);
    EXPECT_TRUE(ds->HasField("vel_interleaved"));

    Node round_trip, round_trip_info;
    VTKHDataAdapter::ViskoresToBlueprintDataSet(ds, round_trip, topo_name, true);
    EXPECT_TRUE(conduit::blueprint::mesh::verify(round_trip, round_trip_info));

    const index_t expected_num_vals =
        data["fields/vel/values/u"].dtype().number_of_elements();
    const float64_array in_u = data["fields/vel/values/u"].value();
    const float64_array in_v = data["fields/vel/values/v"].value();
    const float64_array in_w = data["fields/vel/values/w"].value();
    const float64_array out_u = round_trip["fields/vel_interleaved/values/u"].value();
    const float64_array out_v = round_trip["fields/vel_interleaved/values/v"].value();
    const float64_array out_w = round_trip["fields/vel_interleaved/values/w"].value();

    EXPECT_EQ(round_trip["fields/vel_interleaved/values/u"].data_ptr(),
              data["fields/vel_interleaved/values/u"].data_ptr());
    EXPECT_EQ(round_trip["fields/vel_interleaved/values/v"].data_ptr(),
              data["fields/vel_interleaved/values/v"].data_ptr());
    EXPECT_EQ(round_trip["fields/vel_interleaved/values/w"].data_ptr(),
              data["fields/vel_interleaved/values/w"].data_ptr());

    EXPECT_EQ(round_trip["fields/vel_interleaved/values"].number_of_children(), 3);
    EXPECT_EQ(out_u.number_of_elements(), expected_num_vals);
    EXPECT_EQ(out_v.number_of_elements(), expected_num_vals);
    EXPECT_EQ(out_w.number_of_elements(), expected_num_vals);

    const index_t sample_ids[3] = {0, expected_num_vals / 2, expected_num_vals - 1};
    for(index_t sample_id : sample_ids)
    {
        EXPECT_EQ(out_u[sample_id], in_u[sample_id]);
        EXPECT_EQ(out_v[sample_id], in_v[sample_id]);
        EXPECT_EQ(out_w[sample_id], in_w[sample_id]);
    }

    delete ds;
}

//-----------------------------------------------------------------------------
TEST(ascent_data_adapter, non_interleaved_vector_field_zero_copy_round_trip)
{
    Node n;
    ascent::about(n);
    if(n["runtimes/ascent/viskores/status"].as_string() == "disabled")
    {
        ASCENT_INFO("Ascent viskores support disabled, skipping test");
        return;
    }

    Node data, verify_info;
    conduit::blueprint::mesh::examples::braid("uniform",
                                              EXAMPLE_MESH_SIDE_DIM,
                                              EXAMPLE_MESH_SIDE_DIM,
                                              EXAMPLE_MESH_SIDE_DIM,
                                              data);
    EXPECT_TRUE(conduit::blueprint::mesh::verify(data, verify_info));

    const std::string topo_name = data["fields/vel/topology"].as_string();
    viskores::cont::DataSet *ds =
        VTKHDataAdapter::BlueprintToViskoresDataSet(data, true, topo_name);

    ASSERT_NE(ds, nullptr);
    EXPECT_TRUE(ds->HasField("vel"));

    Node round_trip, round_trip_info;
    VTKHDataAdapter::ViskoresToBlueprintDataSet(ds, round_trip, topo_name, true);
    EXPECT_TRUE(conduit::blueprint::mesh::verify(round_trip, round_trip_info));

    const float64_array in_u = data["fields/vel/values/u"].value();
    const float64_array in_v = data["fields/vel/values/v"].value();
    const float64_array in_w = data["fields/vel/values/w"].value();

    EXPECT_EQ(round_trip["fields/vel/values/u"].data_ptr(),
              data["fields/vel/values/u"].data_ptr());
    EXPECT_EQ(round_trip["fields/vel/values/v"].data_ptr(),
              data["fields/vel/values/v"].data_ptr());
    EXPECT_EQ(round_trip["fields/vel/values/w"].data_ptr(),
              data["fields/vel/values/w"].data_ptr());

    const float64_array out_u = round_trip["fields/vel/values/u"].value();
    const float64_array out_v = round_trip["fields/vel/values/v"].value();
    const float64_array out_w = round_trip["fields/vel/values/w"].value();

    const index_t expected_num_vals = in_u.number_of_elements();
    EXPECT_EQ(out_u.number_of_elements(), expected_num_vals);
    EXPECT_EQ(out_v.number_of_elements(), expected_num_vals);
    EXPECT_EQ(out_w.number_of_elements(), expected_num_vals);

    const index_t sample_ids[3] = {0, expected_num_vals / 2, expected_num_vals - 1};
    for(index_t sample_id : sample_ids)
    {
        EXPECT_EQ(out_u[sample_id], in_u[sample_id]);
        EXPECT_EQ(out_v[sample_id], in_v[sample_id]);
        EXPECT_EQ(out_w[sample_id], in_w[sample_id]);
    }

    delete ds;
}

//-----------------------------------------------------------------------------
TEST(ascent_data_adapter, multi_component_vector_field_rejects_short_component)
{
    Node n;
    ascent::about(n);
    if(n["runtimes/ascent/viskores/status"].as_string() == "disabled")
    {
        ASCENT_INFO("Ascent viskores support disabled, skipping test");
        return;
    }

    Node data;
    data.parse(R"yaml(
coordsets:
  coords:
    type: explicit
    values:
      x: [0.0, 0.0, 0.0, 10.0, 10.0, 10.0]
      y: [0.0, 1.0, 2.0, 0.0, 1.0, 2.0]
topologies:
  mesh:
    type: structured
    coordset: coords
    elements:
      dims:
        i: 1
        j: 2
fields:
  bad_vector:
    association: element
    topology: mesh
    values:
      u: [0.0, 1.0]
      v: [10.0, 11.0]
      w: [20.0]
)yaml", "yaml");

    viskores::cont::DataSet *ds =
        VTKHDataAdapter::BlueprintToViskoresDataSet(data, true, "mesh");
    ASSERT_NE(ds, nullptr);
    EXPECT_FALSE(ds->HasField("bad_vector"));

    delete ds;
}

//-----------------------------------------------------------------------------
TEST(ascent_data_adapter, multiple_named_matsets_round_trip)
{
    Node about;
    ascent::about(about);
    if(about["runtimes/ascent/viskores/status"].as_string() == "disabled")
    {
        ASCENT_INFO("Ascent viskores support disabled, skipping test");
        return;
    }

    Node data, verify_info;
    conduit::blueprint::mesh::examples::venn("sparse_by_element", 20, 20, 0.25, data);
    ASSERT_TRUE(conduit::blueprint::mesh::verify(data, verify_info)) << verify_info.to_yaml();

    data["matsets/second_matset"].set(data["matsets/matset"]);
    Node &second_map = data["matsets/second_matset/material_map"];
    const std::vector<std::string> original_names = {"background", "circle_a", "circle_b", "circle_c"};
    for(const std::string &name : original_names)
    {
        second_map.rename_child(name, "second_" + name);
    }
    ASSERT_TRUE(conduit::blueprint::mesh::verify(data, verify_info)) << verify_info.to_yaml();

    viskores::cont::DataSet *ds =
        VTKHDataAdapter::BlueprintToViskoresDataSet(data, false, "topo");
    ASSERT_NE(ds, nullptr);
    Node round_trip, round_trip_info;
    VTKHDataAdapter::ViskoresToBlueprintDataSet(ds, round_trip, "topo", false);
    EXPECT_TRUE(conduit::blueprint::mesh::verify(round_trip, round_trip_info))
        << round_trip_info.to_yaml();
    ASSERT_TRUE(round_trip.has_path("matsets/matset/material_map"));
    ASSERT_TRUE(round_trip.has_path("matsets/second_matset/material_map"));

    for(const std::string &name : original_names)
    {
        ASSERT_TRUE(round_trip.has_path("matsets/matset/material_map/" + name));
        ASSERT_TRUE(round_trip.has_path("matsets/second_matset/material_map/second_" + name));
        // The adapter already renumbers non-positive IDs for Viskores MIR, but
        // the two independent name-to-ID maps must remain consistent.
        EXPECT_EQ(round_trip["matsets/matset/material_map/" + name].to_index_t(),
                  round_trip["matsets/second_matset/material_map/second_" + name].to_index_t());
    }

    delete ds;
}

//-----------------------------------------------------------------------------
TEST(ascent_data_adapter, strided_structured_to_viskores)
{
    Node n;
    ascent::about(n);
    if(n["runtimes/ascent/viskores/status"].as_string() == "disabled")
    {
        ASCENT_INFO("Ascent viskores support disabled, skipping test");
        return;
    }

    Node data, desc, verify_info;
    conduit::blueprint::mesh::examples::strided_structured(desc, 4, 3, 0, data);
    EXPECT_TRUE(conduit::blueprint::mesh::verify(data, verify_info));

    const std::string topo_name = "mesh";
    viskores::cont::DataSet *ds = VTKHDataAdapter::BlueprintToViskoresDataSet(data, true, topo_name);

    ASSERT_NE(ds, nullptr);
    EXPECT_EQ(ds->GetCoordinateSystem().GetData().GetNumberOfValues(), 12);
    EXPECT_EQ(ds->GetCellSet().GetNumberOfPoints(), 12);
    EXPECT_EQ(ds->GetCellSet().GetNumberOfCells(), 6);
    EXPECT_TRUE(ds->HasField("vert_vals"));
    EXPECT_TRUE(ds->HasField("ele_vals"));
    EXPECT_EQ(ds->GetField("vert_vals").GetData().GetNumberOfValues(), 12);
    EXPECT_EQ(ds->GetField("ele_vals").GetData().GetNumberOfValues(), 6);

    viskores::cont::ArrayHandle<viskores::Float64> vert_vals;
    viskores::cont::ArrayHandle<viskores::Float64> ele_vals;
    viskores::cont::ArrayCopy(ds->GetField("vert_vals").GetData(), vert_vals);
    viskores::cont::ArrayCopy(ds->GetField("ele_vals").GetData(), ele_vals);

    auto vert_portal = vert_vals.ReadPortal();
    for(viskores::Id i = 0; i < vert_vals.GetNumberOfValues(); ++i)
    {
        EXPECT_EQ(vert_portal.Get(i), static_cast<viskores::Float64>(i + 1));
    }

    auto ele_portal = ele_vals.ReadPortal();
    for(viskores::Id i = 0; i < ele_vals.GetNumberOfValues(); ++i)
    {
        EXPECT_EQ(ele_portal.Get(i), static_cast<viskores::Float64>(i + 1));
    }

    delete ds;
}

//-----------------------------------------------------------------------------
TEST(ascent_data_adapter, strided_structured_column_major_to_viskores)
{
    Node data, verify_info;
    data.parse(R"yaml(
coordsets:
  coords:
    type: explicit
    values:
      x: [0.0, 0.0, 0.0, 10.0, 10.0, 10.0]
      y: [0.0, 1.0, 2.0, 0.0, 1.0, 2.0]
topologies:
  mesh:
    type: structured
    coordset: coords
    elements:
      dims:
        i: 1
        j: 2
        strides: [3, 1]
fields:
  logical_vals:
    association: vertex
    topology: mesh
    strides: [3, 1]
    values: [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]
)yaml", "yaml");
    ASSERT_TRUE(conduit::blueprint::mesh::verify(data, verify_info))
      << verify_info.to_yaml();

    viskores::cont::DataSet *ds =
      VTKHDataAdapter::BlueprintToViskoresDataSet(data, true, "mesh");
    ASSERT_NE(ds, nullptr);
    EXPECT_EQ(ds->GetCoordinateSystem().GetData().GetNumberOfValues(), 6);
    EXPECT_EQ(ds->GetCellSet().GetNumberOfPoints(), 6);
    EXPECT_EQ(ds->GetCellSet().GetNumberOfCells(), 2);

    viskores::cont::ArrayHandle<viskores::Vec3f_64> coords;
    viskores::cont::ArrayHandle<viskores::Float64> values;
    viskores::cont::ArrayCopy(ds->GetCoordinateSystem().GetData(), coords);
    viskores::cont::ArrayCopy(ds->GetField("logical_vals").GetData(), values);

    auto coords_portal = coords.ReadPortal();
    auto values_portal = values.ReadPortal();
    for(viskores::Id j = 0; j < 3; ++j)
    {
        for(viskores::Id i = 0; i < 2; ++i)
        {
            const viskores::Id logical_idx = j * 2 + i;
            const viskores::Vec3f_64 point = coords_portal.Get(logical_idx);
            EXPECT_EQ(point[0], static_cast<viskores::Float64>(i * 10));
            EXPECT_EQ(point[1], static_cast<viskores::Float64>(j));
            EXPECT_EQ(point[2], 0.0);
            EXPECT_EQ(values_portal.Get(logical_idx),
                      static_cast<viskores::Float64>(logical_idx + 1));
        }
    }

    delete ds;
}

//-----------------------------------------------------------------------------
TEST(ascent_data_adapter, strided_structured_3d_to_viskores)
{
    Node data, desc, verify_info;
    conduit::blueprint::mesh::examples::strided_structured(desc, 4, 3, 2, data);
    ASSERT_TRUE(conduit::blueprint::mesh::verify(data, verify_info))
      << verify_info.to_yaml();

    viskores::cont::DataSet *ds =
      VTKHDataAdapter::BlueprintToViskoresDataSet(data, true, "mesh");
    ASSERT_NE(ds, nullptr);
    EXPECT_EQ(ds->GetCoordinateSystem().GetData().GetNumberOfValues(), 24);
    EXPECT_EQ(ds->GetCellSet().GetNumberOfPoints(), 24);
    EXPECT_EQ(ds->GetCellSet().GetNumberOfCells(), 6);

    viskores::cont::ArrayHandle<viskores::Float64> vert_vals;
    viskores::cont::ArrayHandle<viskores::Float64> ele_vals;
    viskores::cont::ArrayCopy(ds->GetField("vert_vals").GetData(), vert_vals);
    viskores::cont::ArrayCopy(ds->GetField("ele_vals").GetData(), ele_vals);
    auto vert_portal = vert_vals.ReadPortal();
    auto ele_portal = ele_vals.ReadPortal();
    for(viskores::Id i = 0; i < vert_vals.GetNumberOfValues(); ++i)
    {
        EXPECT_EQ(vert_portal.Get(i), static_cast<viskores::Float64>(i + 1));
    }
    for(viskores::Id i = 0; i < ele_vals.GetNumberOfValues(); ++i)
    {
        EXPECT_EQ(ele_portal.Get(i), static_cast<viskores::Float64>(i + 1));
    }

    delete ds;
}

//-----------------------------------------------------------------------------
TEST(ascent_data_adapter, blueprint_recombine_vec_field_to_viskores)
{
    Node n;
    ascent::about(n);
    if(n["runtimes/ascent/viskores/status"].as_string() == "disabled")
    {
        ASCENT_INFO("Ascent viskores support disabled, skipping test");
        return;
    }

    Node data, verify_info;
    data.parse(R"yaml(
coordsets:
  coords:
    type: explicit
    values:
      x: [0.0, 0.0, 0.0, 10.0, 10.0, 10.0]
      y: [0.0, 1.0, 2.0, 0.0, 1.0, 2.0]
topologies:
  mesh:
    type: structured
    coordset: coords
    elements:
      dims:
        i: 1
        j: 2
fields:
  energy:
    association: element
    topology: mesh
    values:
      e0: [0.0, 1.0]
      e1: [10.0, 11.0]
      e2: [20.0, 21.0]
      e3: [30.0, 31.0]
)yaml", "yaml");
    ASSERT_TRUE(conduit::blueprint::mesh::verify(data, verify_info))
      << verify_info.to_yaml();

    viskores::cont::DataSet *ds =
      VTKHDataAdapter::BlueprintToViskoresDataSet(data, true, "mesh");
    ASSERT_NE(ds, nullptr);
    ASSERT_TRUE(ds->HasField("energy"));

    data["fields/energy/values/e2"].as_float64_ptr()[1] = 121.0;

    const viskores::cont::Field &field = ds->GetField("energy");
    EXPECT_EQ(field.GetData().GetNumberOfValues(), 2);
    EXPECT_EQ(field.GetData().GetNumberOfComponentsFlat(), 4);

    auto values =
      field.GetData().AsArrayHandle<viskores::cont::ArrayHandleRecombineVec<viskores::Float64>>();
    auto portal = values.ReadPortal();
    for(viskores::Id i = 0; i < values.GetNumberOfValues(); ++i)
    {
      auto value = portal.Get(i);
      for(viskores::IdComponent c = 0; c < values.GetNumberOfComponents(); ++c)
      {
        const viskores::Float64 expected = (c == 2 && i == 1)
          ? 121.0
          : static_cast<viskores::Float64>(c * 10 + i);
        EXPECT_DOUBLE_EQ(viskores::VecTraits<decltype(value)>::GetComponent(value, c),
                         expected);
      }
    }

    delete ds;
}

//-----------------------------------------------------------------------------
TEST(ascent_data_adapter, blueprint_recombine_vec_rejects_interleaved_field)
{
    Node n;
    ascent::about(n);
    if(n["runtimes/ascent/viskores/status"].as_string() == "disabled")
    {
        ASCENT_INFO("Ascent viskores support disabled, skipping test");
        return;
    }

    Node data, verify_info;
    data.parse(R"yaml(
coordsets:
  coords:
    type: explicit
    values:
      x: [0.0, 0.0, 0.0, 10.0, 10.0, 10.0]
      y: [0.0, 1.0, 2.0, 0.0, 1.0, 2.0]
topologies:
  mesh:
    type: structured
    coordset: coords
    elements:
      dims:
        i: 1
        j: 2
fields:
  energy:
    association: element
    topology: mesh
    values:
      e0: [0.0, 1.0]
      e1: [10.0, 11.0]
      e2: [20.0, 21.0]
      e3: [30.0, 31.0]
)yaml", "yaml");

    Node interleaved_values;
    conduit::blueprint::mcarray::to_interleaved(data["fields/energy/values"],
                                               interleaved_values);
    data["fields/energy/values"].set_external(interleaved_values);

    EXPECT_TRUE(conduit::blueprint::mcarray::is_interleaved(data["fields/energy/values"]));
    ASSERT_TRUE(conduit::blueprint::mesh::verify(data, verify_info))
      << verify_info.to_yaml();

    viskores::cont::DataSet *ds = nullptr;
    EXPECT_THROW(ds = VTKHDataAdapter::BlueprintToViskoresDataSet(data, true, "mesh"),
                 conduit::Error);
    delete ds;
}


//-----------------------------------------------------------------------------
TEST(ascent_data_adapter, consistent_domain_ids_check)
{
    Node n;
    ascent::about(n);
    // only run this test if ascent was built with viskores support
    if(n["runtimes/ascent/viskores/status"].as_string() == "disabled")
    {
        ASCENT_INFO("Ascent viskores support disabled, skipping test");
        return;
    }

    Node multi_dom;
    Node &mesh1 = multi_dom.append();
    Node &mesh2 = multi_dom.append();
    conduit::blueprint::mesh::examples::braid("hexs",
                                              2,
                                              2,
                                              2,
                                              mesh1);
    conduit::blueprint::mesh::examples::braid("hexs",
                                              2,
                                              2,
                                              2,
                                              mesh2);
    mesh1.remove("state");
    mesh2["state/domain_id"] = 1;
    bool consistent_ids = false;


    //
    // Publish inconsistent ids to Ascent
    //

    Ascent ascent;

    Node ascent_opts;
    ascent_opts["runtime/type"] = "ascent";
    ascent_opts["exceptions"] = "forward";
    ascent.open(ascent_opts);
    EXPECT_THROW(ascent.publish(multi_dom),conduit::Error);
    ascent.close();
}

//-----------------------------------------------------------------------------
TEST(ascent_data_adapter, interleaved_3d)
{
    // CYRUSH: I tried recreate an issue with interleaved coords
    // we hit in AMReX with this test case, however it does not
    // replicate it  (rendering still works with the viskores interleaved logic)
    // It is still a good basic interleaved test case.
    Node n;
    ascent::about(n);
    // only run this test if ascent was built with viskores support
    if(n["runtimes/ascent/viskores/status"].as_string() == "disabled")
    {
        ASCENT_INFO("Ascent viskores support disabled, skipping test");
        return;
    }

    Node mesh;
    conduit::blueprint::mesh::examples::braid("points",
                                              10,
                                              10,
                                              10,
                                              mesh);

    // change the x,y,z coords to interleaved

    Node icoords;
    conduit::blueprint::mcarray::to_interleaved(mesh["coordsets/coords/values"],icoords);
    mesh["coordsets/coords/values"].set_external(icoords);

    EXPECT_TRUE(conduit::blueprint::mcarray::is_interleaved(mesh["coordsets/coords/values"]));

    string output_path = prepare_output_dir();
    string output_file = conduit::utils::join_file_path(output_path,
                                    "tout_render_3d_interleaved");

    // remove old images before rendering
    remove_test_image(output_file);


    conduit::Node scenes;
    scenes["s1/plots/p1/type"]  = "pseudocolor";
    scenes["s1/plots/p1/field"] = "braid";
    scenes["s1/image_prefix"] = output_file;

    conduit::Node actions;
    conduit::Node &add_plots = actions.append();
    add_plots["action"] = "add_scenes";
    add_plots["scenes"] = scenes;

    // make sure we can render interleaved data
    Ascent ascent;
    Node ascent_opts;
    ascent_opts["runtime/type"] = "ascent";
    ascent.open(ascent_opts);
    ascent.publish(mesh);
    ascent.execute(actions);
    ascent.close();

    // NOTE: RELAXED TOLERANCE TO FROM default
    //       to mitigate differences between platforms
    EXPECT_TRUE(check_test_image(output_file,0.01f));
}

//-----------------------------------------------------------------------------
TEST(ascent_multi_topo, adapter_test)
{
    Node n;
    ascent::about(n);
    // only run this test if ascent was built with viskores support
    if(n["runtimes/ascent/viskores/status"].as_string() == "disabled")
    {
        ASCENT_INFO("Ascent viskores support disabled, skipping test");
        return;
    }

    ASCENT_INFO("Testing round trip of multi_topo");
    //
    // Create an example mesh convert it, and convert it back.
    //
    Node data;
    build_multi_topo(data, EXAMPLE_MESH_SIDE_DIM);

    VTKHCollection* collection = VTKHDataAdapter::BlueprintToVTKHCollection(data,true);

    Node out_data;
    VTKHDataAdapter::VTKHCollectionToBlueprintDataSet(collection, out_data);

    Node verify_info;
    EXPECT_TRUE(conduit::blueprint::mesh::verify(out_data, verify_info));
    delete collection;
}

//-----------------------------------------------------------------------------

TEST(ascent_data_adapter, rz_mesh_structured)
{
    Node n;
    ascent::about(n);
    // only run this test if ascent was built with viskores support
    if(n["runtimes/ascent/viskores/status"].as_string() == "disabled")
    {
        ASCENT_INFO("Ascent viskores support disabled, skipping test");
        return;
    }

    Node mesh, verify_info;
    conduit::blueprint::mesh::examples::rz_cylinder("structured",
                                                    10,
                                                    10,
                                                    mesh);
    mesh["state/cycle"] = 100;
    EXPECT_TRUE(conduit::blueprint::mesh::verify(mesh,verify_info));

    string output_path = prepare_output_dir();
    string output_file = conduit::utils::join_file_path(output_path, "tout_vtkh_data_adapter_rz_structured");

    //
    // Create the actions.
    //

    conduit::Node scenes;
    scenes["s1/plots/p1/type"] = "pseudocolor";
    scenes["s1/plots/p1/field"] = "cyl";
    scenes["s1/image_prefix"] = output_file;
    scenes["s1/renders/r1/image_prefix"]   = output_file;

    // conduit::Node extracts;
    // extracts["e1/type"] = "relay";
    // extracts["e1/params/path"] = conduit::utils::join_file_path(output_path, "tout_vtkh_data_adapter_rz_structured_export");;
    // extracts["e1/params/protocol"] = "blueprint/mesh/hdf5";

    conduit::Node actions;
    conduit::Node &add_plots = actions.append();
    add_plots["action"] = "add_scenes";
    add_plots["scenes"] = scenes;

    // conduit::Node &add_extracts = actions.append();
    // add_extracts["action"] = "add_extracts";
    // add_extracts["extracts"] = extracts;

    //
    // Publish to Ascent
    //

    Ascent ascent;

    Node ascent_opts;
    ascent_opts["runtime/type"] = "ascent";
    ascent_opts["exceptions"] = "forward";
    ascent.open(ascent_opts);
    ascent.publish(mesh);
    ascent.execute(actions);
    ascent.close();

    EXPECT_TRUE(check_test_image(output_file, 0.001f));
}

//-----------------------------------------------------------------------------

TEST(ascent_data_adapter, rz_mesh_unstructured)
{
    Node n;
    ascent::about(n);
    // only run this test if ascent was built with viskores support
    if(n["runtimes/ascent/viskores/status"].as_string() == "disabled")
    {
        ASCENT_INFO("Ascent viskores support disabled, skipping test");
        return;
    }

    Node mesh, verify_info;
    conduit::blueprint::mesh::examples::rz_cylinder("unstructured",
                                                    10,
                                                    10,
                                                    mesh);
    mesh["state/cycle"] = 100;
    EXPECT_TRUE(conduit::blueprint::mesh::verify(mesh,verify_info));

    string output_path = prepare_output_dir();
    string output_file = conduit::utils::join_file_path(output_path, "tout_vtkh_data_adapter_rz_unstructured");

    //
    // Create the actions. 
    //

    conduit::Node scenes;
    scenes["s1/plots/p1/type"] = "pseudocolor";
    scenes["s1/plots/p1/field"] = "cyl";
    scenes["s1/image_prefix"] = output_file;
    scenes["s1/renders/r1/image_prefix"]   = output_file;

    // conduit::Node extracts;
    // extracts["e1/type"] = "relay";
    // extracts["e1/params/path"] = conduit::utils::join_file_path(output_path, "tout_vtkh_data_adapter_rz_unstructured_export");;
    // extracts["e1/params/protocol"] = "blueprint/mesh/hdf5";

    conduit::Node actions;
    conduit::Node &add_plots = actions.append();
    add_plots["action"] = "add_scenes";
    add_plots["scenes"] = scenes;

    // conduit::Node &add_extracts = actions.append();
    // add_extracts["action"] = "add_extracts";
    // add_extracts["extracts"] = extracts;

    //
    // Publish to Ascent
    //

    Ascent ascent;

    Node ascent_opts;
    ascent_opts["runtime/type"] = "ascent";
    ascent_opts["exceptions"] = "forward";
    ascent.open(ascent_opts);
    ascent.publish(mesh);
    ascent.execute(actions);
    ascent.close();

    EXPECT_TRUE(check_test_image(output_file, 0.001f));
}

//-----------------------------------------------------------------------------

TEST(ascent_data_adapter, rz_mesh_uniform)
{
    Node n;
    ascent::about(n);
    // only run this test if ascent was built with viskores support
    if(n["runtimes/ascent/viskores/status"].as_string() == "disabled")
    {
        ASCENT_INFO("Ascent viskores support disabled, skipping test");
        return;
    }

    Node mesh, verify_info;
    conduit::blueprint::mesh::examples::rz_cylinder("uniform",
                                                    10,
                                                    10,
                                                    mesh);
    mesh["state/cycle"] = 100;
    EXPECT_TRUE(conduit::blueprint::mesh::verify(mesh,verify_info));

    string output_path = prepare_output_dir();
    string output_file = conduit::utils::join_file_path(output_path, "tout_vtkh_data_adapter_rz_uniform");

    //
    // Create the actions. 
    //

    conduit::Node scenes;
    scenes["s1/plots/p1/type"] = "pseudocolor";
    scenes["s1/plots/p1/field"] = "cyl";
    scenes["s1/image_prefix"] = output_file;
    scenes["s1/renders/r1/image_prefix"]   = output_file;

    // conduit::Node extracts;
    // extracts["e1/type"] = "relay";
    // extracts["e1/params/path"] = conduit::utils::join_file_path(output_path, "tout_vtkh_data_adapter_rz_uniform_export");;
    // extracts["e1/params/protocol"] = "blueprint/mesh/hdf5";

    conduit::Node actions;
    conduit::Node &add_plots = actions.append();
    add_plots["action"] = "add_scenes";
    add_plots["scenes"] = scenes;

    // conduit::Node &add_extracts = actions.append();
    // add_extracts["action"] = "add_extracts";
    // add_extracts["extracts"] = extracts;

    //
    // Publish to Ascent
    //

    Ascent ascent;

    Node ascent_opts;
    ascent_opts["runtime/type"] = "ascent";
    ascent_opts["exceptions"] = "forward";
    ascent.open(ascent_opts);
    ascent.publish(mesh);
    ascent.execute(actions);
    ascent.close();

    EXPECT_TRUE(check_test_image(output_file, 0.001f));
}

//-----------------------------------------------------------------------------

TEST(ascent_data_adapter, rz_mesh_rectilinear)
{
    Node n;
    ascent::about(n);
    // only run this test if ascent was built with viskores support
    if(n["runtimes/ascent/viskores/status"].as_string() == "disabled")
    {
        ASCENT_INFO("Ascent viskores support disabled, skipping test");
        return;
    }

    Node mesh, verify_info;
    conduit::blueprint::mesh::examples::rz_cylinder("rectilinear",
                                                    10,
                                                    10,
                                                    mesh);
    mesh["state/cycle"] = 100;
    EXPECT_TRUE(conduit::blueprint::mesh::verify(mesh,verify_info));

    string output_path = prepare_output_dir();
    string output_file = conduit::utils::join_file_path(output_path, "tout_vtkh_data_adapter_rz_rectilinear");

    //
    // Create the actions. 
    //

    conduit::Node scenes;
    scenes["s1/plots/p1/type"] = "pseudocolor";
    scenes["s1/plots/p1/field"] = "cyl";
    scenes["s1/image_prefix"] = output_file;
    scenes["s1/renders/r1/image_prefix"]   = output_file;

    // conduit::Node extracts;
    // extracts["e1/type"] = "relay";
    // extracts["e1/params/path"] = conduit::utils::join_file_path(output_path, "tout_vtkh_data_adapter_rz_rectilinear_export");;
    // extracts["e1/params/protocol"] = "blueprint/mesh/hdf5";

    conduit::Node actions;
    conduit::Node &add_plots = actions.append();
    add_plots["action"] = "add_scenes";
    add_plots["scenes"] = scenes;
    
    // conduit::Node &add_extracts = actions.append();
    // add_extracts["action"] = "add_extracts";
    // add_extracts["extracts"] = extracts;

    //
    // Publish to Ascent
    //

    Ascent ascent;

    Node ascent_opts;
    ascent_opts["runtime/type"] = "ascent";
    ascent_opts["exceptions"] = "forward";
    ascent.open(ascent_opts);
    ascent.publish(mesh);
    ascent.execute(actions);
    ascent.close();

    EXPECT_TRUE(check_test_image(output_file, 0.001f));
}

//-----------------------------------------------------------------------------
// Rectilinear coordsets become a cartesian product of
// ArrayHandle<viskores::FloatDefault>, the only layout Viskores and VTK-h
// treat as rectilinear, for any coordinate dtype and whether or not Viskores
// was built with Viskores_USE_DOUBLE_PRECISION. Coordinates are zero-copied
// only if they are already of type viskores::FloatDefault, contiguous (no
// stride) and aligned (any byte offset that is a multiple of the alignment).
namespace
{

using FloatDefaultHandle = viskores::cont::ArrayHandle<viskores::FloatDefault>;
using RectilinearCoords =
    viskores::cont::ArrayHandleCartesianProduct<FloatDefaultHandle,
                                                FloatDefaultHandle,
                                                FloatDefaultHandle>;

const index_t FLOAT_DEFAULT_ID =
    std::is_same<viskores::FloatDefault, float64>::value ? DataType::FLOAT64_ID
                                                         : DataType::FLOAT32_ID;

// Memory layouts of coordinate values
enum class CoordLayout
{
    Contiguous, // [v0, v1, ...]
    Offset,     // [pad, v0, v1, ...]: contiguous, at a byte offset
    Misaligned, // [half pad, v0, v1, ...]: contiguous, misaligned
    Strided     // [v0, pad, v1, pad, ...]
};

std::string
layout_name(CoordLayout layout)
{
    switch(layout)
    {
        case CoordLayout::Contiguous: return "contiguous";
        case CoordLayout::Offset:     return "offset";
        case CoordLayout::Misaligned: return "misaligned";
        case CoordLayout::Strided:    return "strided";
    }
    return "unknown";
}

// Convert the values in n_vals to dtype_id, in the given layout. For the
// offset and strided layouts, the values and their padding are stored in
// n_storage, which must outlive n_vals.
void
convert_coord_values(Node &n_vals,
                     index_t dtype_id,
                     CoordLayout layout,
                     Node &n_storage)
{
    Node n_converted;
    n_vals.to_data_type(dtype_id, n_converted);
    if(layout == CoordLayout::Contiguous)
    {
        n_vals.set(n_converted);
        return;
    }

    const index_t num_vals = n_converted.dtype().number_of_elements();
    const index_t ele_bytes = n_converted.dtype().element_bytes();
    const bool strided = layout == CoordLayout::Strided;
    const index_t offset = strided ? 0
                         : (layout == CoordLayout::Misaligned ? ele_bytes / 2
                                                              : ele_bytes);
    const index_t stride = strided ? 2 * ele_bytes : ele_bytes;

    // padding bytes are 0xff (NaN or -1), so misread values stand out
    n_storage.set(DataType(dtype_id, strided ? 2 * num_vals : num_vals + 1));
    uint8 *dest = (uint8 *) n_storage.data_ptr();
    memset(dest, 0xff, n_storage.dtype().number_of_elements() * ele_bytes);
    const uint8 *src = (const uint8 *) n_converted.data_ptr();
    for(index_t i = 0; i < num_vals; ++i)
    {
        memcpy(dest + offset + i * stride, src + i * ele_bytes, ele_bytes);
    }
    n_vals.set_external(DataType(dtype_id,
                                 num_vals,
                                 offset,
                                 stride,
                                 ele_bytes,
                                 Endianness::DEFAULT_ID),
                        n_storage.data_ptr());
}

// Check that the coordinate system of ds is a FloatDefault cartesian product
// of n_axes (and a single 0 for missing axes).
void
check_rectilinear_coords(const viskores::cont::DataSet &ds,
                         const std::vector<const Node *> &n_axes,
                         bool expect_zero_copy)
{
    EXPECT_TRUE(vtkh::VISKORESDataSetInfo::IsRectilinear(ds));
    const viskores::cont::UnknownArrayHandle data = ds.GetCoordinateSystem().GetData();
    ASSERT_TRUE(data.IsType<RectilinearCoords>());
    const RectilinearCoords coords = data.AsArrayHandle<RectilinearCoords>();

    const FloatDefaultHandle axes[3] = {coords.GetFirstArray(),
                                        coords.GetSecondArray(),
                                        coords.GetThirdArray()};
    for(size_t a = 0; a < 3; ++a)
    {
        SCOPED_TRACE("axis " + std::to_string(a));
        const auto portal = axes[a].ReadPortal();
        if(a >= n_axes.size())
        {
            ASSERT_EQ(portal.GetNumberOfValues(), 1);
            EXPECT_EQ(portal.Get(0), viskores::FloatDefault(0));
            continue;
        }

        // compact first: compact_to copies bytes, so it also handles
        // misaligned values
        Node n_compact, n_expected;
        n_axes[a]->compact_to(n_compact);
        n_compact.to_float64_array(n_expected);
        const float64_array expected = n_expected.value();
        ASSERT_EQ(portal.GetNumberOfValues(), expected.number_of_elements());
        for(viskores::Id i = 0; i < portal.GetNumberOfValues(); ++i)
        {
            EXPECT_EQ(portal.Get(i), static_cast<viskores::FloatDefault>(expected[i]));
        }

        // element_ptr(0) includes the byte offset, unlike data_ptr()
        const void *viskores_ptr = portal.GetArray();
        if(expect_zero_copy)
        {
            EXPECT_EQ(viskores_ptr, n_axes[a]->element_ptr(0));
        }
        else
        {
            EXPECT_NE(viskores_ptr, n_axes[a]->element_ptr(0));
        }
    }
}

} // namespace

//-----------------------------------------------------------------------------
TEST(ascent_data_adapter, rectilinear_coord_dtypes_to_viskores)
{
    Node n;
    ascent::about(n);
    // only run this test if ascent was built with viskores support
    if(n["runtimes/ascent/viskores/status"].as_string() == "disabled")
    {
        ASCENT_INFO("Ascent viskores support disabled, skipping test");
        return;
    }

    for(const index_t dtype_id : {(index_t) DataType::FLOAT64_ID,
                                  (index_t) DataType::FLOAT32_ID,
                                  (index_t) DataType::INT32_ID})
    for(const index_t nz : {0, 4})
    for(const CoordLayout layout : {CoordLayout::Contiguous,
                                    CoordLayout::Offset,
                                    CoordLayout::Misaligned,
                                    CoordLayout::Strided})
    for(const bool zero_copy : {false, true})
    {
        // misaligned values of other dtypes take the same conversion path
        // as strided ones
        if(layout == CoordLayout::Misaligned && dtype_id != FLOAT_DEFAULT_ID)
        {
            continue;
        }
        SCOPED_TRACE("dtype: " + DataType::id_to_name(dtype_id) +
                     ", nz: " + std::to_string(nz) +
                     ", layout: " + layout_name(layout) +
                     ", zero_copy: " + std::to_string(zero_copy));

        Node mesh, verify_info;
        conduit::blueprint::mesh::examples::braid("rectilinear", 5, 3, nz, mesh);
        Node &n_vals = mesh["coordsets/coords/values"];

        std::vector<std::string> axis_names = {"x", "y"};
        if(nz > 0)
        {
            axis_names.push_back("z");
        }
        Node n_storage[3];
        std::vector<const Node *> n_axes;
        for(size_t a = 0; a < axis_names.size(); ++a)
        {
            convert_coord_values(n_vals[axis_names[a]], dtype_id, layout, n_storage[a]);
            n_axes.push_back(&n_vals[axis_names[a]]);
            if(layout == CoordLayout::Misaligned)
            {
                ASSERT_NE(reinterpret_cast<std::uintptr_t>(n_axes.back()->element_ptr(0)) %
                              alignof(viskores::FloatDefault),
                          0u);
            }
        }
        EXPECT_TRUE(conduit::blueprint::mesh::verify(mesh, verify_info));

        viskores::cont::DataSet *ds =
            VTKHDataAdapter::BlueprintToViskoresDataSet(mesh, zero_copy, "mesh");
        check_rectilinear_coords(*ds,
                                 n_axes,
                                 zero_copy &&
                                 (layout == CoordLayout::Contiguous ||
                                  layout == CoordLayout::Offset) &&
                                 dtype_id == FLOAT_DEFAULT_ID);
        delete ds;
    }
}

//-----------------------------------------------------------------------------
TEST(ascent_data_adapter, rz_rectilinear_coord_dtypes_to_viskores)
{
    Node n;
    ascent::about(n);
    // only run this test if ascent was built with viskores support
    if(n["runtimes/ascent/viskores/status"].as_string() == "disabled")
    {
        ASCENT_INFO("Ascent viskores support disabled, skipping test");
        return;
    }

    for(const index_t dtype_id : {(index_t) DataType::FLOAT64_ID,
                                  (index_t) DataType::FLOAT32_ID})
    for(const bool zero_copy : {false, true})
    {
        SCOPED_TRACE("dtype: " + DataType::id_to_name(dtype_id) +
                     ", zero_copy: " + std::to_string(zero_copy));

        Node mesh, verify_info;
        conduit::blueprint::mesh::examples::rz_cylinder("rectilinear", 10, 10, mesh);
        Node &n_vals = mesh["coordsets/coords/values"];
        Node n_storage[2];
        convert_coord_values(n_vals["r"], dtype_id, CoordLayout::Contiguous, n_storage[0]);
        convert_coord_values(n_vals["z"], dtype_id, CoordLayout::Contiguous, n_storage[1]);
        EXPECT_TRUE(conduit::blueprint::mesh::verify(mesh, verify_info));

        viskores::cont::DataSet *ds =
            VTKHDataAdapter::BlueprintToViskoresDataSet(mesh, zero_copy, "topo");
        // Viskores coordinates are (z, r, 0)
        check_rectilinear_coords(*ds,
                                 {&n_vals["z"], &n_vals["r"]},
                                 zero_copy && dtype_id == FLOAT_DEFAULT_ID);
        delete ds;
    }
}

//-----------------------------------------------------------------------------
int main(int argc, char* argv[])
{
    int result = 0;

    ::testing::InitGoogleTest(&argc, argv);

    // allow override of the data size via the command line
    if(argc == 2)
    {
        EXAMPLE_MESH_SIDE_DIM = atoi(argv[1]);
    }

    result = RUN_ALL_TESTS();
    return result;
}
