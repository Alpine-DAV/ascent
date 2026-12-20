//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other Ascent
// Project developers. See top-level LICENSE AND COPYRIGHT files for dates and
// other details. No copyright assignment is required to contribute to Ascent.
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

//-----------------------------------------------------------------------------
///
/// file: t_ascent_divergence.cpp
///
//-----------------------------------------------------------------------------


#include "gtest/gtest.h"

#include <ascent.hpp>

#include <fstream>
#include <iostream>
#include <math.h>
#include <string>
#include <vector>

#include <conduit_blueprint.hpp>
#include <conduit_relay_io_blueprint.hpp>

#include "t_config.hpp"
#include "t_utils.hpp"




using namespace std;
using namespace conduit;
using namespace ascent;


index_t EXAMPLE_MESH_SIDE_DIM = 100;
float64 RADIUS = .25;

namespace
{

bool
copy_test_file(const std::string &src, const std::string &dest)
{
  std::ifstream input(src.c_str(), std::ios::binary);
  std::ofstream output(dest.c_str(), std::ios::binary);

  if(!input || !output)
  {
    return false;
  }

  output << input.rdbuf();
  return output.good();
}

bool
ensure_directory(const std::string &path)
{
  return conduit::utils::is_directory(path) ||
         conduit::utils::create_directory(path);
}

void expect_matset_matches_fields(const Node &domain, const Node &source, const std::string &matset_name, const std::string &field_prefix)
{
  ASSERT_TRUE(domain.has_path("matsets/" + matset_name));
  const Node &matset = domain["matsets/" + matset_name];
  EXPECT_EQ(matset["topology"].as_string(), "topo");
  EXPECT_TRUE(matset.has_child("material_map"));
  EXPECT_TRUE(matset.has_child("sizes"));
  EXPECT_TRUE(matset.has_child("offsets"));
  EXPECT_TRUE(matset.has_child("material_ids"));
  EXPECT_TRUE(matset.has_child("volume_fractions"));

  index_t_accessor sizes = matset["sizes"].value();
  index_t_accessor offsets = matset["offsets"].value();
  index_t_accessor material_ids = matset["material_ids"].value();
  float64_accessor volume_fractions = matset["volume_fractions"].value();
  const index_t num_elements = matset["sizes"].dtype().number_of_elements();

  const std::vector<std::string> material_names = {"background", "circle_a", "circle_b", "circle_c"};
  for(const std::string &material_name : material_names)
  {
    ASSERT_TRUE(matset.has_path("material_map/" + material_name));
    const index_t material_id = matset["material_map/" + material_name].to_index_t();

    Node expected_as_float64;
    source["fields/" + field_prefix + material_name + "/values"].to_float64_array(expected_as_float64);
    ASSERT_EQ(expected_as_float64.dtype().number_of_elements(), num_elements);
    const float64 *expected = expected_as_float64.as_float64_ptr();

    for(index_t element = 0; element < num_elements; ++element)
    {
      float64 actual = 0.0;
      for(index_t contribution = offsets[element]; contribution < offsets[element] + sizes[element]; ++contribution)
      {
        if(material_ids[contribution] == material_id)
        {
          actual = volume_fractions[contribution];
          break;
        }
      }
      EXPECT_NEAR(actual, expected[element], 1e-12) << "material=" << material_name << ", element=" << element;
    }
  }
}

bool
stage_axom_klee_fixture(const std::string &fixture_name,
                        std::string &root_file)
{
  // Stage the fixture beside test output so relative HDF5 links resolve.
  const std::string input_dir = conduit::utils::join_file_path(conduit::utils::join_file_path(std::string(ASCENT_T_DATA_DIR),"axom_klee_test_data"),fixture_name);
  const std::string staged_dir = conduit::utils::join_file_path(prepare_output_dir(),"axom_klee_test_data_" + fixture_name);
  const std::string input_shaping_dir = conduit::utils::join_file_path(input_dir, "shaping");
  const std::string staged_shaping_dir = conduit::utils::join_file_path(staged_dir, "shaping");

  root_file = conduit::utils::join_file_path(staged_dir, "shaping.root");

  return ensure_directory(staged_dir) && ensure_directory(staged_shaping_dir) &&
                                         copy_test_file(conduit::utils::join_file_path(input_dir,"shaping.root"),root_file) &&
                                         copy_test_file(conduit::utils::join_file_path(input_shaping_dir,"shaping_0000000.hdf5"),conduit::utils::join_file_path(staged_shaping_dir,"shaping_0000000.hdf5"));
}

}

//-----------------------------------------------------------------------------
TEST(ascent_mir, venn_viskores_mir_full)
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
    conduit::blueprint::mesh::examples::venn("full",
                                              EXAMPLE_MESH_SIDE_DIM,
                                              EXAMPLE_MESH_SIDE_DIM,
                                              RADIUS,
                                              data);
    EXPECT_TRUE(conduit::blueprint::mesh::verify(data,verify_info));

    ASCENT_INFO("Testing the MIR filter with 'full' data");

    data["state/cycle"] = 100;
    string output_path = prepare_output_dir();
    string output_file = conduit::utils::join_file_path(output_path,"tout_mir_venn_full");

    // remove old images before rendering
    remove_test_image(output_file);

    //
    // Create the actions.
    //

    conduit::Node pipelines;
    // pipeline 1

    pipelines["pl1/f1/type"] = "mir";
    conduit::Node &params = pipelines["pl1/f1/params"];
    params["matset"] = "matset";         // name of the material set  
    params["error_scaling"] = 0.0;
    params["scaling_decay"] = 0.0;
    params["iterations"] = 0;
    params["max_error"] = 0.00001;
    params["output_name"] = "matset";   // name of the output field; default is `matset` param

    conduit::Node scenes;
    scenes["s1/plots/p1/type"] = "pseudocolor";
    scenes["s1/plots/p1/field"] = "matset";
    scenes["s1/plots/p1/color_table/discrete"] = "true";
    scenes["s1/plots/p1/pipeline"] = "pl1";
    scenes["s1/image_prefix"] = output_file;

    conduit::Node extracts;
    extracts["e1/type"]  = "relay";
    extracts["e1/params/path"] = output_file;
    extracts["e1/params/protocol"] = "blueprint/mesh/hdf5";

    conduit::Node actions;
    // add the pipeline
    conduit::Node &add_pipelines = actions.append();
    add_pipelines["action"] = "add_pipelines";
    add_pipelines["pipelines"] = pipelines;
    // add the scenes
    conduit::Node &add_scenes= actions.append();
    add_scenes["action"] = "add_scenes";
    add_scenes["scenes"] = scenes;
    // add the extracts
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

    // check that we created an image
    EXPECT_TRUE(check_test_image(output_file));
    std::string msg = "An example of using the MIR filter "
                      "and plotting the field 'cellMat'.";
    ASCENT_ACTIONS_DUMP(actions,output_file,msg);

}
//
////-----------------------------------------------------------------------------
TEST(ascent_mir, venn_viskores_mir_sparse_by_element)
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
    conduit::blueprint::mesh::examples::venn("sparse_by_element",
                                              EXAMPLE_MESH_SIDE_DIM,
                                              EXAMPLE_MESH_SIDE_DIM,
                                              RADIUS,
                                              data);
    EXPECT_TRUE(conduit::blueprint::mesh::verify(data,verify_info));

    ASCENT_INFO("Testing the MIR filter with 'sparse by element' data");

    data["state/cycle"] = 100;
    string output_path = prepare_output_dir();
    string output_file = conduit::utils::join_file_path(output_path,"tout_mir_venn_sparse_by_element");

    // remove old images before rendering
    remove_test_image(output_file);

    //
    // Create the actions.
    //

    conduit::Node pipelines;
    // pipeline 1

    pipelines["pl1/f1/type"] = "mir";
    conduit::Node &params = pipelines["pl1/f1/params"];
    params["matset"] = "matset";         // name of the material set  
    params["error_scaling"] = 0.0;
    params["scaling_decay"] = 0.0;
    params["iterations"] = 0;
    params["max_error"] = 0.00001;
    params["output_name"] = "matset";   // name of the output field; default is `matset` param

    conduit::Node scenes;
    scenes["s1/plots/p1/type"]         = "pseudocolor";
    scenes["s1/plots/p1/field"] = "matset";
    scenes["s1/plots/p1/color_table/discrete"] = "true";
    scenes["s1/plots/p1/pipeline"] = "pl1";
    scenes["s1/image_prefix"] = output_file;

    conduit::Node extracts;
    extracts["e1/type"]  = "relay";
    extracts["e1/params/path"] = output_file;
    extracts["e1/params/protocol"] = "blueprint/mesh/hdf5";

    conduit::Node actions;
    // add the pipeline
    conduit::Node &add_pipelines = actions.append();
    add_pipelines["action"] = "add_pipelines";
    add_pipelines["pipelines"] = pipelines;
    // add the scenes
    conduit::Node &add_scenes= actions.append();
    add_scenes["action"] = "add_scenes";
    add_scenes["scenes"] = scenes;
    // add the extracts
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

    // check that we created an image
    EXPECT_TRUE(check_test_image(output_file));
    std::string msg = "An example of using the MIR filter "
                      "and plotting the field 'cellMat'.";
    ASCENT_ACTIONS_DUMP(actions,output_file,msg);

}

//-----------------------------------------------------------------------------
TEST(ascent_mir, venn_viskores_mir_sparse_by_material)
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
    conduit::blueprint::mesh::examples::venn("sparse_by_material",
                                              EXAMPLE_MESH_SIDE_DIM,
                                              EXAMPLE_MESH_SIDE_DIM,
                                              RADIUS,
                                              data);
    EXPECT_TRUE(conduit::blueprint::mesh::verify(data,verify_info));

    ASCENT_INFO("Testing the MIR filter with 'sparse by material' data");

    data["state/cycle"] = 100;
    string output_path = prepare_output_dir();
    string output_file = conduit::utils::join_file_path(output_path,"tout_mir_venn_sparse_by_material");

    // remove old images before rendering
    remove_test_image(output_file);

    //
    // Create the actions.
    //

    conduit::Node pipelines;
    // pipeline 1

    pipelines["pl1/f1/type"] = "mir";
    conduit::Node &params = pipelines["pl1/f1/params"];
    params["matset"] = "matset";         // name of the material set  
    params["error_scaling"] = 0.0;
    params["scaling_decay"] = 0.0;
    params["iterations"] = 0;
    params["max_error"] = 0.00001;
    params["output_name"] = "matset";   // name of the output field; default is `matset` param

    conduit::Node scenes;
    scenes["s1/plots/p1/type"]         = "pseudocolor";
    scenes["s1/plots/p1/color_table/discrete"] = "true";
    scenes["s1/plots/p1/field"] = "matset";
    scenes["s1/plots/p1/pipeline"] = "pl1";
    scenes["s1/image_prefix"] = output_file;

    conduit::Node extracts;
    extracts["e1/type"]  = "relay";
    extracts["e1/params/path"] = output_file;
    extracts["e1/params/protocol"] = "blueprint/mesh/hdf5";

    conduit::Node actions;
    // add the pipeline
    conduit::Node &add_pipelines = actions.append();
    add_pipelines["action"] = "add_pipelines";
    add_pipelines["pipelines"] = pipelines;
    // add the scenes
    conduit::Node &add_scenes= actions.append();
    add_scenes["action"] = "add_scenes";
    add_scenes["scenes"] = scenes;
    // add the extracts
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

    // check that we created an image
    EXPECT_TRUE(check_test_image(output_file));
    std::string msg = "An example of using the MIR filter "
                      "and plotting the field 'cellMat'.";
    ASCENT_ACTIONS_DUMP(actions,output_file,msg);

}

//-----------------------------------------------------------------------------
TEST(ascent_mir, vol_frac_field_matset_transform_extract)
{
  // Verify a synthesized matset survives a Viskores transform and extract.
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
  conduit::blueprint::mesh::examples::venn("full",
                                            EXAMPLE_MESH_SIDE_DIM,
                                            EXAMPLE_MESH_SIDE_DIM,
                                            RADIUS,
                                            data);
  EXPECT_TRUE(conduit::blueprint::mesh::verify(data,verify_info));

  data["fields"].rename_child("circle_a", "vol_frac_circle_a");
  data["fields"].rename_child("circle_b", "vol_frac_circle_b");
  data["fields"].rename_child("circle_c", "vol_frac_circle_c");
  data["fields"].rename_child("background", "vol_frac_background");

  data.remove_child("matsets");
  data["fields"].remove_child("area");
  data["fields"].remove_child("mat_check");
  data["fields"].remove_child("importance");

  ASCENT_INFO("Testing a material-field matset through a transform extract");

  data["state/cycle"] = 100;
  string output_path = prepare_output_dir();
  string output_file = conduit::utils::join_file_path(output_path,"tout_mir_venn_full_reconstruction");
  string output_root_file = output_file + ".cycle_000100.root";

  if(conduit::utils::is_file(output_root_file))
  {
    conduit::utils::remove_file(output_root_file);
  }

  //
  // Create the actions.
  //

  conduit::Node pipelines;
  pipelines["pl1/f1/type"] = "transform";
  conduit::Node &params = pipelines["pl1/f1/params"];
  params["translate/x"] = "1";
  params["translate/y"] = 0;
  params["translate/z"] = 0;

  conduit::Node extracts;
  extracts["e1/type"]  = "relay";
  extracts["e1/pipeline"] = "pl1";
  extracts["e1/params/path"] = output_file;
  extracts["e1/params/protocol"] = "blueprint/mesh/hdf5";

  conduit::Node actions;
  // add the pipeline
  conduit::Node &add_pipelines = actions.append();
  add_pipelines["action"] = "add_pipelines";
  add_pipelines["pipelines"] = pipelines;
  // add the extracts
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

  Node extracted, extracted_verify_info;
  conduit::relay::io::blueprint::load_mesh(output_root_file, extracted);
  EXPECT_TRUE(conduit::blueprint::mesh::verify(extracted, extracted_verify_info));

  const Node &extracted_dom = extracted.has_child("matsets") ? extracted : extracted.child(0);
  // Compare every reconstructed fraction with its original material field.
  expect_matset_matches_fields(extracted_dom, data, "materials", "vol_frac_");
}

//-----------------------------------------------------------------------------
TEST(ascent_mir, explicit_matset_layouts_transform_extract)
{
  Node about;
  ascent::about(about);
  if(about["runtimes/ascent/viskores/status"].as_string() == "disabled")
  {
    ASCENT_INFO("Ascent viskores support disabled, skipping test");
    return;
  }

  // Round-trip every explicit material layout supported by the adapter.
  const std::vector<std::string> layouts = {"full", "sparse_by_element", "sparse_by_material"};
  for(index_t layout_index = 0; layout_index < static_cast<index_t>(layouts.size()); ++layout_index)
  {
    const std::string &layout = layouts[static_cast<size_t>(layout_index)];
    SCOPED_TRACE("layout=" + layout);

    Node data;
    Node verify_info;
    conduit::blueprint::mesh::examples::venn(layout, EXAMPLE_MESH_SIDE_DIM, EXAMPLE_MESH_SIDE_DIM, RADIUS, data);
    ASSERT_TRUE(conduit::blueprint::mesh::verify(data, verify_info)) << verify_info.to_yaml();

    data["state/cycle"] = 100;
    const std::string output_file = conduit::utils::join_file_path(prepare_output_dir(), "tout_matset_round_trip_" + layout);
    const std::string output_root_file = output_file + ".cycle_000100.root";
    if(conduit::utils::is_file(output_root_file))
    {
      conduit::utils::remove_file(output_root_file);
    }

    conduit::Node pipelines;
    pipelines["pl1/f1/type"] = "transform";
    pipelines["pl1/f1/params/translate/x"] = 1.0;
    pipelines["pl1/f1/params/translate/y"] = 0.0;
    pipelines["pl1/f1/params/translate/z"] = 0.0;

    conduit::Node extracts;
    extracts["e1/type"] = "relay";
    extracts["e1/pipeline"] = "pl1";
    extracts["e1/params/path"] = output_file;
    extracts["e1/params/protocol"] = "blueprint/mesh/hdf5";

    conduit::Node actions;
    conduit::Node &add_pipelines = actions.append();
    add_pipelines["action"] = "add_pipelines";
    add_pipelines["pipelines"] = pipelines;
    conduit::Node &add_extracts = actions.append();
    add_extracts["action"] = "add_extracts";
    add_extracts["extracts"] = extracts;

    Ascent ascent;
    Node ascent_opts;
    ascent_opts["runtime/type"] = "ascent";
    ascent.open(ascent_opts);
    ascent.publish(data);
    ascent.execute(actions);
    ascent.close();

    Node extracted;
    Node extracted_verify_info;
    conduit::relay::io::blueprint::load_mesh(output_root_file, extracted);
    ASSERT_TRUE(conduit::blueprint::mesh::verify(extracted, extracted_verify_info)) << extracted_verify_info.to_yaml();

    const Node &extracted_dom = extracted.has_child("matsets") ? extracted : extracted.child(0);
    expect_matset_matches_fields(extracted_dom, data, "matset", "");
  }
}

//-----------------------------------------------------------------------------
TEST(ascent_mir, test_material_field_selection)
{
  // Verify the "materials" field selection keeps material fields and matsets.
  auto mesh_domain = [](Node &mesh) -> Node *
  {
    if(mesh.has_path("fields"))
    {
      return &mesh;
    }

    for(index_t i = 0; i < mesh.number_of_children(); ++i)
    {
      Node &candidate = mesh.child(i);
      if(candidate.has_path("fields"))
      {
        return &candidate;
      }
    }

    return nullptr;
  };

  Node data;
  std::string root_file;
  ASSERT_TRUE(stage_axom_klee_fixture("3mat_q12o12", root_file));

  conduit::relay::io::blueprint::load_mesh(root_file, data);
  Node *input_dom = mesh_domain(data);
  ASSERT_TRUE(input_dom != nullptr);
  ASSERT_TRUE(input_dom->has_path("fields/vol_frac_inner"));
  ASSERT_TRUE(input_dom->has_path("fields/vol_frac_middle"));
  ASSERT_TRUE(input_dom->has_path("fields/vol_frac_outer"));
  (*input_dom)["state/cycle"] = 0;

  const std::string output_path = prepare_output_dir();
  const std::string output_file =
    conduit::utils::join_file_path(output_path,
                                   "tout_material_field_selection");
  const std::string output_root_file = output_file + ".cycle_000000.root";

  if(conduit::utils::is_file(output_root_file))
  {
    conduit::utils::remove_file(output_root_file);
  }

  conduit::Node actions;
  conduit::Node &add_extracts = actions.append();
  add_extracts["action"] = "add_extracts";
  conduit::Node &extracts = add_extracts["extracts"];
  extracts["e1/type"] = "relay";
  extracts["e1/params/path"] = output_file;
  extracts["e1/params/protocol"] = "blueprint/mesh/hdf5";
  extracts["e1/params/fields"].append() = "materials";

  Ascent ascent;
  ascent.open();
  ascent.publish(data);
  ascent.execute(actions);
  ascent.close();

  Node filtered;
  conduit::relay::io::blueprint::load_mesh(output_root_file, filtered);
  Node *filtered_dom = mesh_domain(filtered);
  ASSERT_TRUE(filtered_dom != nullptr);

  const Node &dom = *filtered_dom;
  EXPECT_TRUE(dom.has_path("fields/mesh_material_attribute"));
  EXPECT_TRUE(dom.has_path("fields/boundary_material_attribute"));
  EXPECT_TRUE(dom.has_path("fields/vol_frac_inner"));
  EXPECT_TRUE(dom.has_path("fields/vol_frac_middle"));
  EXPECT_TRUE(dom.has_path("fields/vol_frac_outer"));
  EXPECT_TRUE(dom.has_path("matsets/material"));

  const Node &material_values = dom["fields/mesh_material_attribute/values"];
  ASSERT_EQ(material_values.dtype().number_of_elements(), 1);
  ASSERT_TRUE(material_values.dtype().is_int32() || material_values.dtype().is_int64());
  if(material_values.dtype().is_int32())
  {
    EXPECT_EQ(material_values.as_int32_ptr()[0], 1);
  }
  else
  {
    EXPECT_EQ(material_values.as_int64_ptr()[0], 1);
  }

  const Node &inner_values = dom["fields/vol_frac_inner/values"];
  ASSERT_TRUE(inner_values.dtype().is_float64() ||
              inner_values.dtype().is_float32());

  double inner_min = std::numeric_limits<double>::max();
  double inner_max = -std::numeric_limits<double>::max();
  const index_t num_inner_values = inner_values.dtype().number_of_elements();
  if(inner_values.dtype().is_float64())
  {
    const float64 *values = inner_values.as_float64_ptr();
    for(index_t i = 0; i < num_inner_values; ++i)
    {
      inner_min = std::min(inner_min, values[i]);
      inner_max = std::max(inner_max, values[i]);
    }
  }
  else
  {
    const float32 *values = inner_values.as_float32_ptr();
    for(index_t i = 0; i < num_inner_values; ++i)
    {
      inner_min = std::min(inner_min, static_cast<double>(values[i]));
      inner_max = std::max(inner_max, static_cast<double>(values[i]));
    }
  }

  EXPECT_GT(num_inner_values, 0);
  EXPECT_GT(inner_max, inner_min);
}

//-----------------------------------------------------------------------------
TEST(ascent_mir, venn_viskores_mir_domain_without_matset)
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
    // Create two domains: one with the matset, one without it.
    //
    Node data, verify_info;
    Node &dom_mat = data.append();
    conduit::blueprint::mesh::examples::venn("full",
                                              EXAMPLE_MESH_SIDE_DIM,
                                              EXAMPLE_MESH_SIDE_DIM,
                                              RADIUS,
                                              dom_mat);
    dom_mat["state/domain_id"] = 0;

    Node &dom_no_mat = data.append();
    dom_no_mat.set(dom_mat);
    dom_no_mat["state/domain_id"] = 1;
    dom_no_mat.remove("matsets");
    // and the fields that refer to the matset
    std::vector<std::string> matset_fields;
    NodeConstIterator fields_itr = dom_no_mat["fields"].children();
    while(fields_itr.has_next())
    {
        const Node &n_field = fields_itr.next();
        if(n_field.has_child("matset"))
        {
            matset_fields.push_back(fields_itr.name());
        }
    }
    for(const std::string &field_name : matset_fields)
    {
        dom_no_mat["fields"].remove(field_name);
    }
    EXPECT_TRUE(conduit::blueprint::mesh::verify(data,verify_info));

    ASCENT_INFO("Testing the MIR filter with a domain without the matset");

    //
    // Create the actions.
    //
    conduit::Node actions;
    conduit::Node &add_pipelines = actions.append();
    add_pipelines["action"] = "add_pipelines";
    conduit::Node &pipelines = add_pipelines["pipelines"];
    pipelines["pl1/f1/type"] = "mir";
    conduit::Node &params = pipelines["pl1/f1/params"];
    params["matset"] = "matset";
    params["error_scaling"] = 0.0;
    params["scaling_decay"] = 0.0;
    params["iterations"] = 0;
    params["max_error"] = 0.00001;
    params["output_name"] = "matset";

    // keep the result in memory
    conduit::Node &add_extracts = actions.append();
    add_extracts["action"] = "add_extracts";
    conduit::Node &extracts = add_extracts["extracts"];
    extracts["e1/type"] = "conduit";
    extracts["e1/pipeline"] = "pl1";

    //
    // Run Ascent
    //
    Ascent ascent;

    Node ascent_opts;
    ascent_opts["runtime/type"] = "ascent";
    ascent_opts["exceptions"] = "forward";
    ascent.open(ascent_opts);
    ascent.publish(data);
    ascent.execute(actions);

    // the domain without the matset is skipped
    conduit::Node result;
    result.set(ascent.info()["extracts"][0]["data"]);
    ascent.close();

    EXPECT_EQ(conduit::blueprint::mesh::number_of_domains(result), 1);
    const Node &n_dom = conduit::blueprint::mesh::is_multi_domain(result)
                        ? result.child(0) : result;
    EXPECT_TRUE(n_dom.has_path("fields/matset"));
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
