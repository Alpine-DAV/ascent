//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other Ascent
// Project developers. See top-level LICENSE AND COPYRIGHT files for dates and
// other details. No copyright assignment is required to contribute to Ascent.
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

//-----------------------------------------------------------------------------
///
/// file: t_ascent_render_3d.cpp
///
//-----------------------------------------------------------------------------


#include "gtest/gtest.h"

#include <ascent.hpp>

#include <conduit_blueprint.hpp>
#include <conduit_relay.hpp>

#include "rover_test_utils.hpp"

using namespace std;
using namespace conduit;
using namespace ascent;

//
// Rover X-Ray tests
//

// TODO: Create an imaging planes and rays mesh test

//-----------------------------------------------------------------------------
TEST(ascent_rover, test_xray_blueprint_braid)
{
    ASCENT_INFO("Testing xray extract on conduit braid example mesh\n");

    if (is_viskores_disabled())
    {
        return; // Returning early is equivalent to passing the test
    }

    // Test names
    const std::string query_name = "tout_rover_xray_blueprint_braid";
    const std::string query_suffix = "_000100.cycle_000100.root";

    // Set up paths
    const std::string output_path = prepare_output_dir();
    const std::string query_path = utils::join_file_path(output_path, query_name);
    const std::string output_data_path = query_path + query_suffix;

    // Remove old test data
    const int cycle = 100;
    remove_rover_test_data(query_path, query_suffix, cycle);

    // Generate and verify test data
    Node test_data, verify_info;
    blueprint::mesh::examples::braid("hexs",
                                     EXAMPLE_MESH_SIDE_DIM,
                                     EXAMPLE_MESH_SIDE_DIM,
                                     EXAMPLE_MESH_SIDE_DIM,
                                     test_data);
    EXPECT_TRUE(blueprint::mesh::verify(test_data, verify_info));

    // Define Ascent actions
    Node extracts;
    extracts["e1/type"] = "xray";
    extracts["e1/params/rover/filename"] = query_path;
    extracts["e1/params/rover/absorption"] = "radial";
    extracts["e1/params/rover/emission"] = "radial";
    extracts["e1/params/rover/output_type"] = "yaml";
    extracts["e1/params/rover/precision"] = "double";

    Node actions;
    Node &add_extracts = actions.append();
    add_extracts["action"] = "add_extracts";
    add_extracts["extracts"] = extracts;

    // Execute Ascent actions
    Ascent ascent;
    Node ascent_opts;
    ascent_opts["exceptions"] = "forward";
    ascent.open(ascent_opts);
    ascent.publish(test_data);
    ascent.execute(actions);
    // TODO can we ask Ascent for the name of the file it wrote?
    // std::cout << ascent.info().to_yaml() << std::endl;
    ascent.close();

    // Load and verify output mesh
    Node xray_blueprint_output;
    relay::io::blueprint::load_mesh(output_data_path, xray_blueprint_output);
    EXPECT_TRUE(blueprint::mesh::verify(xray_blueprint_output, verify_info));

    // Load and verify baseline data
    Node baseline_data;
    get_default_baseline(baseline_data, extracts["e1/params"], cycle);

    // Manually override the remaining fields with expected values
    baseline_data["time"] = 3.1414999961853;
    baseline_data["xray_view/position"] = {0.0, 0.0, 34.6410179138184};
    baseline_data["xray_view/near_plane"] = 3.46410179138184;
    baseline_data["xray_view/far_plane"] = 346.410186767578;
    baseline_data["xray_data/detector_width"] = 4.00000016604152;
    baseline_data["xray_data/detector_height"] = 4.00000016604152;
    baseline_data["xray_data/intensity_max"] = 173.205078125;
    baseline_data["xray_data/optical_depth_max"] = 2712.37073838052;

    // Diff the baseline data with our new output
    const Node &state_output = xray_blueprint_output["domain_000000/state"];
    check_blueprint_diff(baseline_data, state_output);

    // Render and verify each field
    render_fields(xray_blueprint_output, query_path, cycle);

    // Dump info
    const std::string msg = "Rendered XRay diagnostic images of an example braid mesh";
    ASCENT_ACTIONS_DUMP(actions, query_path, msg);
}

//-----------------------------------------------------------------------------
TEST(ascent_rover, test_xray_blueprint_braid_rotated)
{
    ASCENT_INFO("Testing xray extract on conduit braid example mesh (rotated)\n");

    if (is_viskores_disabled())
    {
        return; // Returning early is equivalent to passing the test
    }

    // Test names
    const std::string query_name = "tout_rover_xray_blueprint_braid_rotated";
    const std::string query_suffix = "_000100.cycle_000100.root";

    // Set up paths
    const std::string output_path = prepare_output_dir();
    const std::string query_path = utils::join_file_path(output_path, query_name);
    const std::string output_data_path = query_path + query_suffix;

    // Remove old test data
    const int cycle = 100;
    remove_rover_test_data(query_path, query_suffix, cycle);

    // Generate and verify test data
    Node test_data, verify_info;
    blueprint::mesh::examples::braid("hexs",
                                     EXAMPLE_MESH_SIDE_DIM,
                                     EXAMPLE_MESH_SIDE_DIM,
                                     EXAMPLE_MESH_SIDE_DIM,
                                     test_data);
    EXPECT_TRUE(blueprint::mesh::verify(test_data, verify_info));

    // Define Ascent actions
    Node extracts;
    extracts["e1/type"] = "xray";
    extracts["e1/params/rover/filename"] = query_path;
    extracts["e1/params/rover/absorption"] = "radial";
    extracts["e1/params/rover/emission"] = "radial";
    extracts["e1/params/rover/output_type"] = "json";
    extracts["e1/params/rover/background_intensity"] = 100.0;
    extracts["e1/params/camera/azimuth"] = 45.0;
    extracts["e1/params/camera/elevation"] = 45.0;

    Node actions;
    Node &add_extracts = actions.append();
    add_extracts["action"] = "add_extracts";
    add_extracts["extracts"] = extracts;

    // Execute Ascent actions
    Ascent ascent;
    Node ascent_opts;
    ascent_opts["exceptions"] = "forward";
    ascent.open(ascent_opts);
    ascent.publish(test_data);
    ascent.execute(actions);
    // TODO can we ask Ascent for the name of the file it wrote?
    // std::cout << ascent.info().to_yaml() << std::endl;
    ascent.close();

    // Load and verify output mesh
    Node xray_blueprint_output;
    relay::io::blueprint::load_mesh(output_data_path, xray_blueprint_output);
    EXPECT_TRUE(blueprint::mesh::verify(xray_blueprint_output, verify_info));

    // Load and verify baseline data
    Node baseline_data;
    get_default_baseline(baseline_data, extracts["e1/params"], cycle);

    // Manually override the remaining fields with expected values
    baseline_data["time"] = 3.1414999961853;
    baseline_data["xray_view/position"] = {17.3205070495605, 24.49489402771, 17.3205070495605};
    baseline_data["xray_view/near_plane"] = 3.46410179138184;
    baseline_data["xray_view/far_plane"] = 346.410186767578;
    baseline_data["xray_data/detector_width"] = 4.00000016604152;
    baseline_data["xray_data/detector_height"] = 4.00000016604152;
    baseline_data["xray_data/intensity_max"] = 173.205078125;
    baseline_data["xray_data/intensity_min"] = 100.0;
    baseline_data["xray_data/optical_depth_max"] = 2463.29663085938;

    // Diff the baseline data with our new output
    const Node &state_output = xray_blueprint_output["domain_000000/state"];
    check_blueprint_diff(baseline_data, state_output);

    // Render and verify each field
    render_fields(xray_blueprint_output, query_path, cycle);

    // Dump info
    const std::string msg = "Rendered XRay diagnostic images of an example braid mesh (rotated)";
    ASCENT_ACTIONS_DUMP(actions, query_path, msg);
}

//-----------------------------------------------------------------------------
TEST(ascent_rover, test_xray_blueprint_braid_absorption_only)
{
    ASCENT_INFO("Testing xray extract on conduit braid example mesh (absorption only)\n");

    if (is_viskores_disabled())
    {
        return; // Returning early is equivalent to passing the test
    }

    // Test names
    const std::string query_name = "tout_rover_xray_blueprint_braid_absorption_only";
    const std::string query_suffix = "_000100.cycle_000100.root";

    // Set up paths
    const std::string output_path = prepare_output_dir();
    const std::string query_path = utils::join_file_path(output_path, query_name);
    const std::string output_data_path = query_path + query_suffix;

    // Remove old test data
    const int cycle = 100;
    remove_rover_test_data(query_path, query_suffix, cycle);

    // Generate and verify test data
    Node test_data, verify_info;
    blueprint::mesh::examples::braid("hexs",
                                     EXAMPLE_MESH_SIDE_DIM,
                                     EXAMPLE_MESH_SIDE_DIM,
                                     EXAMPLE_MESH_SIDE_DIM,
                                     test_data);
    EXPECT_TRUE(blueprint::mesh::verify(test_data, verify_info));

    // Define Ascent actions
    Node extracts;
    extracts["e1/type"] = "xray";
    extracts["e1/params/rover/filename"] = query_path;
    extracts["e1/params/rover/absorption"] = "radial";
    extracts["e1/params/rover/output_type"] = "yaml";
    extracts["e1/params/rover/precision"] = "double";

    Node actions;
    Node &add_extracts = actions.append();
    add_extracts["action"] = "add_extracts";
    add_extracts["extracts"] = extracts;

    // Execute Ascent actions
    Ascent ascent;
    Node ascent_opts;
    ascent_opts["exceptions"] = "forward";
    ascent.open(ascent_opts);
    ascent.publish(test_data);
    ascent.execute(actions);
    // TODO can we ask Ascent for the name of the file it wrote?
    // std::cout << ascent.info().to_yaml() << std::endl;
    ascent.close();

    // Load and verify output mesh
    Node xray_blueprint_output;
    relay::io::blueprint::load_mesh(output_data_path, xray_blueprint_output);
    EXPECT_TRUE(blueprint::mesh::verify(xray_blueprint_output, verify_info));

    // Load and verify baseline data
    Node baseline_data;
    get_default_baseline(baseline_data, extracts["e1/params"], cycle);

    // Manually override the remaining fields with expected values
    baseline_data["time"] = 3.1414999961853;
    baseline_data["xray_view/position"] = {0.0, 0.0, 34.6410179138184};
    baseline_data["xray_view/near_plane"] = 3.46410179138184;
    baseline_data["xray_view/far_plane"] = 346.410186767578;
    baseline_data["xray_data/detector_width"] = 4.00000016604152;
    baseline_data["xray_data/detector_height"] = 4.00000016604152;
    baseline_data["xray_data/optical_depth_max"] = 2712.37073838052;

    // Diff the baseline data with our new output
    const Node &state_output = xray_blueprint_output["domain_000000/state"];
    check_blueprint_diff(baseline_data, state_output);

    // Render and verify each field
    const bool render_intensities = false;
    render_fields(xray_blueprint_output, query_path, cycle, render_intensities);

    // Dump info
    const std::string msg = "Rendered XRay diagnostic images of an example braid mesh (absorption only, rotated)";
    ASCENT_ACTIONS_DUMP(actions, query_path, msg);
}

//-----------------------------------------------------------------------------
TEST(ascent_rover, test_xray_blueprint_braid_absorption_only_rotated)
{
    ASCENT_INFO("Testing xray extract on conduit braid example mesh (absorption only, rotated)\n");

    if (is_viskores_disabled())
    {
        return; // Returning early is equivalent to passing the test
    }

    // Test names
    const std::string query_name = "tout_rover_xray_blueprint_braid_absorption_only_rotated";
    const std::string query_suffix = "_000100.cycle_000100.root";

    // Set up paths
    const std::string output_path = prepare_output_dir();
    const std::string query_path = utils::join_file_path(output_path, query_name);
    const std::string output_data_path = query_path + query_suffix;

    // Remove old test data
    const int cycle = 100;
    remove_rover_test_data(query_path, query_suffix, cycle);

    // Generate and verify test data
    Node test_data, verify_info;
    blueprint::mesh::examples::braid("hexs",
                                     EXAMPLE_MESH_SIDE_DIM,
                                     EXAMPLE_MESH_SIDE_DIM,
                                     EXAMPLE_MESH_SIDE_DIM,
                                     test_data);
    EXPECT_TRUE(blueprint::mesh::verify(test_data, verify_info));

    // Define Ascent actions
    Node extracts;
    extracts["e1/type"] = "xray";
    extracts["e1/params/rover/filename"] = query_path;
    extracts["e1/params/rover/absorption"] = "radial";
    extracts["e1/params/rover/output_type"] = "yaml";
    extracts["e1/params/rover/precision"] = "double";
    extracts["e1/params/camera/azimuth"] = 45.0;
    extracts["e1/params/camera/elevation"] = 45.0;

    Node actions;
    Node &add_extracts = actions.append();
    add_extracts["action"] = "add_extracts";
    add_extracts["extracts"] = extracts;

    // Execute Ascent actions
    Ascent ascent;
    Node ascent_opts;
    ascent_opts["exceptions"] = "forward";
    ascent.open(ascent_opts);
    ascent.publish(test_data);
    ascent.execute(actions);
    // TODO can we ask Ascent for the name of the file it wrote?
    // std::cout << ascent.info().to_yaml() << std::endl;
    ascent.close();

    // Load and verify output mesh
    Node xray_blueprint_output;
    relay::io::blueprint::load_mesh(output_data_path, xray_blueprint_output);
    EXPECT_TRUE(blueprint::mesh::verify(xray_blueprint_output, verify_info));

    // Load and verify baseline data
    Node baseline_data;
    get_default_baseline(baseline_data, extracts["e1/params"], cycle);

    // Manually override the remaining fields with expected values
    baseline_data["time"] = 3.1414999961853;
    baseline_data["xray_view/position"] = {17.3205070495605, 24.49489402771, 17.3205070495605};
    baseline_data["xray_view/near_plane"] = 3.46410179138184;
    baseline_data["xray_view/far_plane"] = 346.410186767578;
    baseline_data["xray_data/detector_width"] = 4.00000016604152;
    baseline_data["xray_data/detector_height"] = 4.00000016604152;
    baseline_data["xray_data/optical_depth_max"] = 2463.29296903174;

    // Diff the baseline data with our new output
    const Node &state_output = xray_blueprint_output["domain_000000/state"];
    check_blueprint_diff(baseline_data, state_output);

    // Render and verify each field
    const bool render_intensities = false;
    render_fields(xray_blueprint_output, query_path, cycle, render_intensities);

    // Dump info
    const std::string msg = "Rendered XRay diagnostic images of an example braid mesh (absorption only, rotated)";
    ASCENT_ACTIONS_DUMP(actions, query_path, msg);
}

//-----------------------------------------------------------------------------
TEST(ascent_rover, test_xray_blueprint_braid_uniform_multi_domain)
{
    ASCENT_INFO("Testing xray extract on a conduit braid_uniform_multi_domain example mesh\n");

    if (is_viskores_disabled())
    {
        return; // Returning early is equivalent to passing the test
    }

    // Test names
    const std::string query_name = "tout_rover_xray_blueprint_braid_uniform_multi_domain";
    const std::string query_suffix = "_000000.cycle_000000.root";

    // Set up paths
    const std::string output_path = prepare_output_dir();
    const std::string query_path = utils::join_file_path(output_path, query_name);
    const std::string output_data_path = query_path + query_suffix;

    // Remove old test data
    remove_rover_test_data(query_path, query_suffix);

    // Generate and verify test data
    Node test_data;
    get_braid_multi_domain_test_data(test_data);

    // Define Ascent actions
    Node extracts;
    extracts["e1/type"] = "xray";
    extracts["e1/params/rover/filename"] = query_path;
    extracts["e1/params/rover/absorption"] = "radial";
    extracts["e1/params/rover/emission"] = "radial";
    extracts["e1/params/rover/output_type"] = "json";
    extracts["e1/params/rover/precision"] = "double";
    extracts["e1/params/rover/unit_scalar"] = 1.234;

    Node actions;
    Node &add_extracts = actions.append();
    add_extracts["action"] = "add_extracts";
    add_extracts["extracts"] = extracts;

    // Execute Ascent actions
    Ascent ascent;
    Node ascent_opts;
    ascent_opts["exceptions"] = "forward";
    ascent.open(ascent_opts);
    ascent.publish(test_data);
    ascent.execute(actions);
    // TODO can we ask Ascent for the name of the file it wrote?
    // std::cout << ascent.info().to_yaml() << std::endl;
    ascent.close();

    // Load and verify output mesh
    Node xray_blueprint_output, verify_info;
    relay::io::blueprint::load_mesh(output_data_path, xray_blueprint_output);
    EXPECT_TRUE(blueprint::mesh::verify(xray_blueprint_output, verify_info));

    // Load and verify baseline data
    Node baseline_data;
    get_default_baseline(baseline_data, extracts["e1/params"]);

    // Manually override the remaining fields with expected values
    baseline_data["time"] = 3.1414999961853;
    baseline_data["xray_view/position"] = {10.0, 0.0, 48.9897956848145};
    baseline_data["xray_view/look_at"] = {10.0, 0.0, 0.0};
    baseline_data["xray_view/near_plane"] = 4.89897966384888;
    baseline_data["xray_view/far_plane"] = 489.89794921875;
    baseline_data["xray_data/detector_width"] = 5.65685440236809;
    baseline_data["xray_data/detector_height"] = 5.65685440236809;
    baseline_data["xray_data/intensity_max"] = 213.735064037837;
    baseline_data["xray_data/optical_depth_max"] = 3668.14749205133;

    // Diff the baseline data with our new output
    const Node &state_output = xray_blueprint_output["domain_000000/state"];
    check_blueprint_diff(baseline_data, state_output);

    // Render and verify each field
    render_fields(xray_blueprint_output, query_path);

    // Dump info
    const std::string msg = "Rendered xray diagnostic images of an example braid_uniform_multi_domain mesh";
    ASCENT_ACTIONS_DUMP(actions, query_path, msg);
}

//-----------------------------------------------------------------------------
TEST(ascent_rover, test_xray_blueprint_braid_uniform_multi_domain_rotated)
{
    ASCENT_INFO("Testing xray extract on a conduit braid_uniform_multi_domain example mesh (rotated)\n");

    if (is_viskores_disabled())
    {
        return; // Returning early is equivalent to passing the test
    }

    // Test names
    const std::string query_name = "tout_rover_xray_blueprint_braid_uniform_multi_domain_rotated";
    const std::string query_suffix = "_000000.cycle_000000.root";

    // Set up paths
    const std::string output_path = prepare_output_dir();
    const std::string query_path = utils::join_file_path(output_path, query_name);
    const std::string output_data_path = query_path + query_suffix;

    // Remove old test data
    remove_rover_test_data(query_path, query_suffix);

    // Generate and verify test data
    Node test_data;
    get_braid_multi_domain_test_data(test_data);

    // Define Ascent actions
    Node extracts;
    extracts["e1/type"] = "xray";
    extracts["e1/params/rover/filename"] = query_path;
    extracts["e1/params/rover/absorption"] = "radial";
    extracts["e1/params/rover/emission"] = "radial";
    extracts["e1/params/rover/output_type"] = "yaml";
    extracts["e1/params/rover/background_intensity"] = 12.34f;
    extracts["e1/params/rover/enable_rays_mesh"] = "true";
    extracts["e1/params/camera/azimuth"] = 60.0;
    extracts["e1/params/camera/elevation"] = 45.0;

    Node actions;
    Node &add_extracts = actions.append();
    add_extracts["action"] = "add_extracts";
    add_extracts["extracts"] = extracts;

    // Execute Ascent actions
    Ascent ascent;
    Node ascent_opts;
    ascent_opts["exceptions"] = "forward";
    ascent.open(ascent_opts);
    ascent.publish(test_data);
    ascent.execute(actions);
    // TODO can we ask Ascent for the name of the file it wrote?
    // std::cout << ascent.info().to_yaml() << std::endl;
    ascent.close();

    // Load and verify output mesh
    Node xray_blueprint_output, verify_info;
    relay::io::blueprint::load_mesh(output_data_path, xray_blueprint_output);
    EXPECT_TRUE(blueprint::mesh::verify(xray_blueprint_output, verify_info));

    // Load and verify baseline data
    Node baseline_data;
    get_default_baseline(baseline_data, extracts["e1/params"]);

    // Manually override the remaining fields with expected values
    baseline_data["time"] = 3.1414999961853;
    baseline_data["xray_view/position"] = {40.0, 34.6410140991211, 17.3205070495605};
    baseline_data["xray_view/look_at"] = {10.0, 0.0, 0.0};
    baseline_data["xray_view/near_plane"] = 4.89897966384888;
    baseline_data["xray_view/far_plane"] = 489.89794921875;
    baseline_data["xray_query/background_intensity"] = 12.3400001525879;
    baseline_data["xray_data/detector_width"] = 5.65685440236809;
    baseline_data["xray_data/detector_height"] = 5.65685440236809;
    baseline_data["xray_data/intensity_max"] = 173.205078125;
    baseline_data["xray_data/intensity_min"] = 12.3400001525879;
    baseline_data["xray_data/optical_depth_max"] = 3102.98266601562;

    // Diff the baseline data with our new output
    const Node &state_output = xray_blueprint_output["domain_000000/state"];
    check_blueprint_diff(baseline_data, state_output);

    // Render and verify each field
    render_fields(xray_blueprint_output, query_path);

    // Dump info
    const std::string msg = "Rendered xray diagnostic images of an example braid_uniform_multi_domain mesh (rotated)";
    ASCENT_ACTIONS_DUMP(actions, query_path, msg);
}

//-----------------------------------------------------------------------------
TEST(ascent_rover, test_xray_blueprint_braid_lowres)
{
    ASCENT_INFO("Testing lowres xray extract on conduit braid example mesh\n");

    if (is_viskores_disabled())
    {
        return; // Returning early is equivalent to passing the test
    }

    // Test names
    const std::string query_name = "tout_rover_xray_blueprint_braid_lowres";
    const std::string query_suffix = "_000100.cycle_000100.root";

    // Set up paths
    const std::string output_path = prepare_output_dir();
    const std::string query_path = utils::join_file_path(output_path, query_name);
    const std::string output_data_path = query_path + query_suffix;

    // Remove old test data
    const int cycle = 100;
    remove_rover_test_data(query_path, query_suffix, cycle);

    // Generate and verify test data
    Node test_data, verify_info;
    blueprint::mesh::examples::braid("hexs",
                                     EXAMPLE_MESH_SIDE_DIM,
                                     EXAMPLE_MESH_SIDE_DIM,
                                     EXAMPLE_MESH_SIDE_DIM,
                                     test_data);
    EXPECT_TRUE(blueprint::mesh::verify(test_data, verify_info));

    // Define Ascent actions
    Node extracts;
    extracts["e1/type"] = "xray";
    extracts["e1/params/rover/filename"] = query_path;
    extracts["e1/params/rover/absorption"] = "radial";
    extracts["e1/params/rover/emission"] = "radial";
    extracts["e1/params/rover/output_type"] = "yaml";
    extracts["e1/params/rover/precision"] = "double";
    extracts["e1/params/rover/width"] = 11;
    extracts["e1/params/rover/height"] = 11;

    Node actions;
    Node &add_extracts = actions.append();
    add_extracts["action"] = "add_extracts";
    add_extracts["extracts"] = extracts;

    // Execute Ascent actions
    Ascent ascent;
    Node ascent_opts;
    ascent_opts["exceptions"] = "forward";
    ascent.open(ascent_opts);
    ascent.publish(test_data);
    ascent.execute(actions);
    // TODO can we ask Ascent for the name of the file it wrote?
    // std::cout << ascent.info().to_yaml() << std::endl;
    ascent.close();

    // Load and verify output mesh
    Node xray_blueprint_output;
    relay::io::blueprint::load_mesh(output_data_path, xray_blueprint_output);
    EXPECT_TRUE(blueprint::mesh::verify(xray_blueprint_output, verify_info));

    const Node &output_domain = xray_blueprint_output["domain_000000"];

    // Check that the requested low resolution made it into the blueprint mesh
    EXPECT_EQ(output_domain["coordsets/image_coords/values/x"].dtype().number_of_elements(), 12);
    EXPECT_EQ(output_domain["coordsets/image_coords/values/y"].dtype().number_of_elements(), 12);
    EXPECT_EQ(output_domain["fields/optical_depth/values"].dtype().number_of_elements(), 121);
    EXPECT_EQ(output_domain["fields/intensities/values"].dtype().number_of_elements(), 121);

    // Load and verify baseline data
    Node baseline_data;
    get_default_baseline(baseline_data, extracts["e1/params"], cycle);

    // Manually override the remaining stable fields with expected values
    baseline_data["time"] = 3.1414999961853;
    baseline_data["xray_view/position"] = {0.0, 0.0, 34.6410179138184};
    baseline_data["xray_view/near_plane"] = 3.46410179138184;
    baseline_data["xray_view/far_plane"] = 346.410186767578;
    baseline_data["xray_data/detector_width"] = 4.00000016604152;
    baseline_data["xray_data/detector_height"] = 4.00000016604152;
    baseline_data["xray_data/intensity_max"] = 173.205080756888;
    baseline_data["xray_data/intensity_min"] = 0.0;
    baseline_data["xray_data/optical_depth_max"] = 2589.57833169951;
    baseline_data["xray_data/optical_depth_min"] = 0.0;

    // Diff the baseline data with our new output
    const Node &state_output = output_domain["state"];
    check_blueprint_diff(baseline_data, state_output);

    // Render and verify each field
    render_fields(xray_blueprint_output, query_path, cycle);

    // Dump info
    const std::string msg = "Rendered lowres XRay diagnostic images of an example braid mesh";
    ASCENT_ACTIONS_DUMP(actions, query_path, msg);
}

// //-----------------------------------------------------------------------------
// TEST(ascent_rover, test_xray_blueprint_curv3d)
// {
//     ASCENT_INFO("Testing xray extract on curv3d data\n");

//     if (is_viskores_disabled())
//     {
//         return; // Returning early is equivalent to passing the test
//     }

//     // Test names
//     const std::string query_name = "tout_rover_xray_blueprint_curv3d";
//     const std::string query_suffix = "_000048.cycle_000048.root";
    
//     // Set up paths
//     const std::string output_path = prepare_output_dir();
//     const std::string query_path = utils::join_file_path(output_path, query_name);
//     const std::string output_data_path = query_path + query_suffix;

//     // Remove old test data
//     const int cycle = 48;
//     remove_rover_test_data(query_path, query_suffix, cycle);

//     // Load and verify test data
//     Node test_data, verify_info;
//     const std::string filename = "curv3d_blueprint.cycle_000048.root";
//     const std::string baseline_path = 
//         utils::join_file_path(std::string(ASCENT_T_DATA_DIR), filename);
//     relay::io::blueprint::load_mesh(baseline_path, test_data);
//     EXPECT_TRUE(blueprint::mesh::verify(test_data, verify_info));

//     // Define Ascent actions
//     Node extracts;
//     extracts["e1/type"] = "xray";
//     extracts["e1/params/rover/filename"] = query_path;
//     extracts["e1/params/rover/absorption"] = "d";
//     extracts["e1/params/rover/emission"] = "p";
//     extracts["e1/params/rover/output_type"] = "yaml";
//     extracts["e1/params/rover/precision"] = "double";

//     Node actions;
//     Node &add_extracts = actions.append();
//     add_extracts["action"] = "add_extracts";
//     add_extracts["extracts"] = extracts;

//     // Execute Ascent actions
//     Ascent ascent;
//     Node ascent_opts;
//     ascent_opts["exceptions"] = "forward";
//     ascent.open(ascent_opts);
//     ascent.publish(test_data);
//     ascent.execute(actions);
//     // TODO can we ask Ascent for the name of the file it wrote?
//     // std::cout << ascent.info().to_yaml() << std::endl;
//     ascent.close();

//     // Load and verify output mesh
//     Node xray_blueprint_output;
//     relay::io::blueprint::load_mesh(output_data_path, xray_blueprint_output);
//     EXPECT_TRUE(blueprint::mesh::verify(xray_blueprint_output, verify_info));

//     // Load and verify baseline data
//     Node baseline_data;
//     get_default_baseline(baseline_data, extracts["e1/params"], cycle);

//     // Manually override the remaining fields with expected values
//     baseline_data["time"] = 4.80000019073486;
//     baseline_data["xray_view/position"] = {0.0, 2.5, 47.0156211853027};
//     baseline_data["xray_view/look_at"] = {0.0, 2.5, 15.0};
//     baseline_data["xray_view/near_plane"] = 3.20156216621399;
//     baseline_data["xray_view/far_plane"] = 320.156219482422;
//     baseline_data["xray_data/detector_width"] = 3.69684552235394;
//     baseline_data["xray_data/detector_height"] = 3.69684552235394;
//     baseline_data["xray_data/intensity_max"] = 0.491446942090988;
//     baseline_data["xray_data/optical_depth_max"] = 124.861520287385;

//     // Diff the baseline data with our new output
//     const Node &state_output = xray_blueprint_output["domain_000000/state"];
//     check_blueprint_diff(baseline_data, state_output);

//     // Render and verify each field
//     render_fields(xray_blueprint_output, query_path, cycle);

//     // Dump info
//     const std::string msg = "Rendered XRay diagnostic images of the curv3d dataset";
//     ASCENT_ACTIONS_DUMP(actions, query_path, msg);
// }

// //-----------------------------------------------------------------------------
// TEST(ascent_rover, test_xray_blueprint_curv3d_rotated)
// {
//     ASCENT_INFO("Testing xray extract on curv3d data (rotated)\n");

//     if (is_viskores_disabled())
//     {
//         return; // Returning early is equivalent to passing the test
//     }

//     // Test names
//     const std::string query_name = "tout_rover_xray_blueprint_curv3d_rotated";
//     const std::string query_suffix = "_000048.cycle_000048.root";
    
//     // Set up paths
//     const std::string output_path = prepare_output_dir();
//     const std::string query_path = utils::join_file_path(output_path, query_name);
//     const std::string output_data_path = query_path + query_suffix;

//     // Remove old test data
//     const int cycle = 48;
//     remove_rover_test_data(query_path, query_suffix, cycle);

//     // Load and verify test data
//     Node test_data, verify_info;
//     const std::string filename = "curv3d_blueprint.cycle_000048.root";
//     const std::string baseline_path = 
//         utils::join_file_path(std::string(ASCENT_T_DATA_DIR), filename);
//     relay::io::blueprint::load_mesh(baseline_path, test_data);
//     EXPECT_TRUE(blueprint::mesh::verify(test_data, verify_info));

//     // Define Ascent actions
//     Node extracts;
//     extracts["e1/type"] = "xray";
//     extracts["e1/params/rover/filename"] = query_path;
//     extracts["e1/params/rover/absorption"] = "d";
//     extracts["e1/params/rover/emission"] = "p";
//     extracts["e1/params/rover/output_type"] = "json";
//     extracts["e1/params/camera/azimuth"] = 45.0;
//     extracts["e1/params/camera/elevation"] = 45.0;

//     Node actions;
//     Node &add_extracts = actions.append();
//     add_extracts["action"] = "add_extracts";
//     add_extracts["extracts"] = extracts;

//     // Execute Ascent actions
//     Ascent ascent;
//     Node ascent_opts;
//     ascent_opts["exceptions"] = "forward";
//     ascent.open(ascent_opts);
//     ascent.publish(test_data);
//     ascent.execute(actions);
//     // TODO can we ask Ascent for the name of the file it wrote?
//     // std::cout << ascent.info().to_yaml() << std::endl;
//     ascent.close();

//     // Load and verify output mesh
//     Node xray_blueprint_output;
//     relay::io::blueprint::load_mesh(output_data_path, xray_blueprint_output);
//     EXPECT_TRUE(blueprint::mesh::verify(xray_blueprint_output, verify_info));

//     // Load and verify baseline data
//     Node baseline_data;
//     get_default_baseline(baseline_data, extracts["e1/params"], cycle);

//     // Manually override the remaining fields with expected values
//     baseline_data["time"] = 4.80000019073486;
//     baseline_data["xray_view/position"] = {16.0078086853027, 25.1384601593018, 31.0078086853027};
//     baseline_data["xray_view/look_at"] = {0.0, 2.5, 15.0};
//     baseline_data["xray_view/near_plane"] = 3.20156216621399;
//     baseline_data["xray_view/far_plane"] = 320.156219482422;
//     baseline_data["xray_data/detector_width"] = 3.69684552235394;
//     baseline_data["xray_data/detector_height"] = 3.69684552235394;
//     baseline_data["xray_data/intensity_max"] = 0.478813946247101;
//     baseline_data["xray_data/optical_depth_max"] = 36.9158592224121;

//     // Diff the baseline data with our new output
//     const Node &state_output = xray_blueprint_output["domain_000000/state"];
//     check_blueprint_diff(baseline_data, state_output);

//     // Render and verify each field
//     render_fields(xray_blueprint_output, query_path, cycle);

//     // Dump info
//     const std::string msg = "Rendered XRay diagnostic images of the curv3d dataset (rotated)";
//     ASCENT_ACTIONS_DUMP(actions, query_path, msg);
// }

// //-----------------------------------------------------------------------------
// TEST(ascent_rover, test_xray_blueprint_curv3d_camera_params)
// {
//     ASCENT_INFO("Testing xray extract on curv3d data (all camera params)\n");

//     if (is_viskores_disabled())
//     {
//         return; // Returning early is equivalent to passing the test
//     }

//     // Test names
//     const std::string query_name = "tout_rover_xray_blueprint_curv3d_camera_params";
//     const std::string query_suffix = "_000048.cycle_000048.root";

//     // Set up paths
//     const std::string output_path = prepare_output_dir();
//     const std::string query_path = utils::join_file_path(output_path, query_name);
//     const std::string output_data_path = query_path + query_suffix;

//     // Remove old test data
//     const int cycle = 48;
//     remove_rover_test_data(query_path, query_suffix, cycle);

//     // Load and verify test data
//     Node test_data, verify_info;
//     const std::string filename = "curv3d_blueprint.cycle_000048.root";
//     const std::string baseline_path = 
//         utils::join_file_path(std::string(ASCENT_T_DATA_DIR), filename);
//     relay::io::blueprint::load_mesh(baseline_path, test_data);
//     EXPECT_TRUE(blueprint::mesh::verify(test_data, verify_info));

//     // Define Ascent actions
//     Node extracts;
//     // TODO: Investigate why using "hdf5" here fails the diff test. Seems to be a Conduit issue?
//     extracts["e1/type"] = "xray";
//     extracts["e1/params/rover/filename"] = query_path;
//     extracts["e1/params/rover/absorption"] = "d";
//     extracts["e1/params/rover/emission"] = "p";
//     extracts["e1/params/rover/output_type"] = "yaml";
    
//     // These errors all originate from within rover
//     // TODO: Setting anything for position (e.g. 0,0,0) throws a vector range error
//     // TODO: Setting (0,0,0) for up throws a vector range error
//     // TODO: If xpan = 1 and ypan = 2, throws a vector range error

//     // Change all of the default camera parameters
//     double vec3[3] = {1.0, 1.0, 1.0};
//     extracts["e1/params/camera/look_at"].set_float64_ptr(vec3, 3);
//     // extracts["e1/params/camera/position"].set_float64_ptr(vec3, 3);
//     extracts["e1/params/camera/up"].set_float64_ptr(vec3, 3);
//     extracts["e1/params/camera/fov"] = 60.0;
//     // extracts["e1/params/camera/xpan"] = -0.1;
//     // extracts["e1/params/camera/ypan"] = 0.1;
//     extracts["e1/params/camera/zoom"] = 1.5;
//     extracts["e1/params/camera/near_plane"] = 2.0;
//     extracts["e1/params/camera/far_plane"] = 50.0;

//     Node actions;
//     Node &add_extracts = actions.append();
//     add_extracts["action"] = "add_extracts";
//     add_extracts["extracts"] = extracts;

//     // Execute Ascent actions
//     Ascent ascent;
//     Node ascent_opts;
//     ascent_opts["exceptions"] = "forward";
//     ascent.open(ascent_opts);
//     ascent.publish(test_data);
//     ascent.execute(actions);
//     // TODO can we ask Ascent for the name of the file it wrote?
//     // std::cout << ascent.info().to_yaml() << std::endl;
//     ascent.close();

//     // Load and verify output mesh
//     Node xray_blueprint_output;
//     relay::io::blueprint::load_mesh(output_data_path, xray_blueprint_output);
//     EXPECT_TRUE(blueprint::mesh::verify(xray_blueprint_output, verify_info));

//     // Load and verify baseline data
//     Node baseline_data;
//     get_default_baseline(baseline_data, extracts["e1/params"], cycle);

//     // Manually override the remaining fields with expected values
//     baseline_data["time"] = 4.80000019073486;
//     baseline_data["xray_view/position"] = {0.0, 2.5, 47.0156211853027};
//     baseline_data["xray_view/zoom"] = 1.5;
//     baseline_data["xray_view/look_at"] = {1.0, 1.0, 1.0};
//     baseline_data["xray_view/up"] = {0.577350258827209, 0.577350258827209, 0.577350258827209};
//     baseline_data["xray_view/near_plane"] = 2.0;
//     baseline_data["xray_view/far_plane"] = 50.0;
//     baseline_data["xray_data/detector_width"] = 1.53960070341771;
//     baseline_data["xray_data/detector_height"] = 1.53960070341771;
//     baseline_data["xray_data/intensity_max"] = 0.491446971893311;
//     baseline_data["xray_data/optical_depth_max"] = 125.823989868164;

//     // Diff the baseline data with our new output
//     const Node &state_output = xray_blueprint_output["domain_000000/state"];
//     check_blueprint_diff(baseline_data, state_output);

//     // Render and verify each field
//     render_fields(xray_blueprint_output, query_path, cycle);

//     // Dump info
//     const std::string msg = "Rendered XRay diagnostic images of the curv3d dataset (all camera params)";
//     ASCENT_ACTIONS_DUMP(actions, query_path, msg);
// }

// //-----------------------------------------------------------------------------
// TEST(ascent_rover, test_xray_blueprint_multiple_groups)
// {
//     ASCENT_INFO("Testing xray extract on multi-group curv3d example mesh\n");

//     if (is_viskores_disabled())
//     {
//         return; // Returning early is equivalent to passing the test
//     }

//     // Test names
//     const std::string query_name = "tout_rover_xray_blueprint_multiple_groups";
//     const std::string query_suffix = "_000048.cycle_000048.root";

//     // Set up paths
//     const std::string output_path = prepare_output_dir();
//     const std::string query_path = utils::join_file_path(output_path, query_name);
//     const std::string output_data_path = query_path + query_suffix;

//     // Remove old test data
//     const int cycle = 48;
//     remove_rover_test_data(query_path, query_suffix, cycle);

//     // Generate and verify test data
//     Node test_data;
//     get_multi_group_curv3d_data(test_data);

//     // Define Ascent actions
//     Node extracts;
//     extracts["e1/type"] = "xray";
//     extracts["e1/params/rover/filename"] = query_path;
//     extracts["e1/params/rover/absorption"] = "d_multi";
//     extracts["e1/params/rover/emission"] = "p_multi";
//     extracts["e1/params/rover/output_type"] = "yaml";

//     Node actions;
//     Node &add_extracts = actions.append();
//     add_extracts["action"] = "add_extracts";
//     add_extracts["extracts"] = extracts;

//     // Execute Ascent actions
//     Ascent ascent;
//     Node ascent_opts;
//     ascent_opts["exceptions"] = "forward";
//     ascent.open(ascent_opts);
//     ascent.publish(test_data);
//     ascent.execute(actions);
//     // TODO can we ask Ascent for the name of the file it wrote?
//     // std::cout << ascent.info().to_yaml() << std::endl;
//     ascent.close();

//     // Load and verify output mesh
//     Node xray_blueprint_output, verify_info;
//     relay::io::blueprint::load_mesh(output_data_path, xray_blueprint_output);
//     EXPECT_TRUE(blueprint::mesh::verify(xray_blueprint_output, verify_info));

//     // Load and verify baseline data
//     Node baseline_data;
//     get_default_baseline(baseline_data, extracts["e1/params"], cycle);

//     // Manually override the remaining fields with expected values
//     baseline_data["time"] = 4.80000019073486;
//     baseline_data["xray_view/position"] = {0.0, 2.49999904632568, 47.0156211853027};
//     baseline_data["xray_view/look_at"] = {0.0, 2.49999904632568, 15.0};
//     baseline_data["xray_view/near_plane"] = 3.20156216621399;
//     baseline_data["xray_view/far_plane"] = 320.156219482422;
//     baseline_data["xray_data/detector_width"] = 3.69684552235394;
//     baseline_data["xray_data/detector_height"] = 3.69684552235394;
//     baseline_data["xray_data/intensity_max"] = 2.94868206977844;
//     baseline_data["xray_data/optical_depth_max"] = 749.168884277344;

//     // Diff the baseline data with our new output
//     const Node &state_output = xray_blueprint_output["domain_000000/state"];
//     check_blueprint_diff(baseline_data, state_output);

//     // Render and verify each field
//     render_multi_group_fields(xray_blueprint_output, query_path, cycle);

//     // Dump info
//     const std::string msg = "Rendered XRay diagnostic images of an example multi-group curv3d mesh";
//     ASCENT_ACTIONS_DUMP(actions, query_path, msg);
// }

// //-----------------------------------------------------------------------------
// TEST(ascent_rover, test_xray_blueprint_multiple_groups_absorption_only)
// {
//     ASCENT_INFO("Testing xray extract on multi-group curv3d example mesh (absorption only)\n");

//     if (is_viskores_disabled())
//     {
//         return; // Returning early is equivalent to passing the test
//     }

//     // Test names
//     const std::string query_name = "tout_rover_xray_blueprint_multiple_groups_absorption_only";
//     const std::string query_suffix = "_000048.cycle_000048.root";

//     // Set up paths
//     const std::string output_path = prepare_output_dir();
//     const std::string query_path = utils::join_file_path(output_path, query_name);
//     const std::string output_data_path = query_path + query_suffix;

//     // Remove old test data
//     const int cycle = 48;
//     remove_rover_test_data(query_path, query_suffix, cycle);

//     // Generate and verify test data
//     Node test_data;
//     get_multi_group_curv3d_data(test_data);

//     // Define Ascent actions (absorption only, no emission)
//     Node extracts;
//     extracts["e1/type"] = "xray";
//     extracts["e1/params/rover/filename"] = query_path;
//     extracts["e1/params/rover/absorption"] = "d_multi";
//     extracts["e1/params/rover/output_type"] = "yaml";

//     Node actions;
//     Node &add_extracts = actions.append();
//     add_extracts["action"] = "add_extracts";
//     add_extracts["extracts"] = extracts;

//     // Execute Ascent actions
//     Ascent ascent;
//     Node ascent_opts;
//     ascent_opts["exceptions"] = "forward";
//     ascent.open(ascent_opts);
//     ascent.publish(test_data);
//     ascent.execute(actions);
//     // TODO can we ask Ascent for the name of the file it wrote?
//     // std::cout << ascent.info().to_yaml() << std::endl;
//     ascent.close();

//     // Load and verify output mesh
//     Node xray_blueprint_output, verify_info;
//     relay::io::blueprint::load_mesh(output_data_path, xray_blueprint_output);
//     EXPECT_TRUE(blueprint::mesh::verify(xray_blueprint_output, verify_info));

//     // Load and verify baseline data
//     Node baseline_data;
//     get_default_baseline(baseline_data, extracts["e1/params"], cycle);

//     // Manually override the remaining fields with expected values
//     baseline_data["time"] = 4.80000019073486;
//     baseline_data["xray_view/position"] = {0.0, 2.49999904632568, 47.0156211853027};
//     baseline_data["xray_view/look_at"] = {0.0, 2.49999904632568, 15.0};
//     baseline_data["xray_view/near_plane"] = 3.20156216621399;
//     baseline_data["xray_view/far_plane"] = 320.156219482422;
//     baseline_data["xray_data/detector_width"] = 3.69684552235394;
//     baseline_data["xray_data/detector_height"] = 3.69684552235394;
//     baseline_data["xray_data/optical_depth_max"] = 749.168884277344;

//     // Diff the baseline data with our new output
//     const Node &state_output = xray_blueprint_output["domain_000000/state"];
//     check_blueprint_diff(baseline_data, state_output);

//     // Render and verify each field
//     const bool render_intensities = false;
//     render_multi_group_fields(xray_blueprint_output, query_path, cycle, render_intensities);

//     // Dump info
//     const std::string msg = "Rendered XRay diagnostic images of an example multi-group curv3d mesh (absorption only)";
//     ASCENT_ACTIONS_DUMP(actions, query_path, msg);
// }

// //-----------------------------------------------------------------------------
// TEST(ascent_rover, test_xray_blueprint_multiple_groups_mismatched)
// {
//     ASCENT_INFO("Testing xray extract on multi-group curv3d example mesh (mismatched number of fields)\n");

//     if (is_viskores_disabled())
//     {
//         return; // Returning early is equivalent to passing the test
//     }

//     // Test names
//     const std::string query_name = "tout_rover_xray_blueprint_multiple_groups_mismatched";
//     const std::string query_suffix = "_000048.cycle_000048.root";

//     // Set up paths
//     const std::string output_path = prepare_output_dir();
//     const std::string query_path = utils::join_file_path(output_path, query_name);
//     const std::string output_data_path = query_path + query_suffix;

//     // Remove old test data
//     const int cycle = 48;
//     remove_rover_test_data(query_path, query_suffix, cycle);

//     // Generate and verify test data
//     Node test_data;
//     get_multi_group_curv3d_data(test_data);

//     // Create mismatched fields by removing one component from emission field
//     for (const auto &child : test_data.child_names())
//     {
//         test_data[child]["fields/p_multi/values"].remove("p2");
//     }

//     // Define Ascent actions
//     Node extracts;
//     extracts["e1/type"] = "xray";
//     extracts["e1/params/rover/filename"] = query_path;
//     extracts["e1/params/rover/absorption"] = "d_multi";
//     extracts["e1/params/rover/emission"] = "p_multi";
//     extracts["e1/params/rover/output_type"] = "yaml";

//     Node actions;
//     Node &add_extracts = actions.append();
//     add_extracts["action"] = "add_extracts";
//     add_extracts["extracts"] = extracts;

//     // Execute Ascent actions
//     Ascent ascent;
//     Node ascent_opts;
//     ascent_opts["exceptions"] = "forward";
//     ascent.open(ascent_opts);
//     ascent.publish(test_data);
//     EXPECT_THROW(ascent.execute(actions), conduit::Error);
//     ascent.close();

//     // Dump info
//     const std::string msg = "Expected failure for XRay with mismatched number of field components";
//     ASCENT_ACTIONS_DUMP(actions, query_path, msg);
// }

// //-----------------------------------------------------------------------------
// TEST(ascent_rover, test_xray_blueprint_multi_curv3d)
// {
//     ASCENT_INFO("Testing xray extract on multi_curv3d data\n");

//     if (is_viskores_disabled())
//     {
//         return; // Returning early is equivalent to passing the test
//     }

//     // Test names
//     const std::string query_name = "tout_rover_xray_blueprint_multi_curv3d";
//     const std::string query_suffix = "_000048.cycle_000048.root";
    
//     // Set up paths
//     const std::string output_path = prepare_output_dir();
//     const std::string query_path = utils::join_file_path(output_path, query_name);
//     const std::string output_data_path = query_path + query_suffix;

//     // Remove old test data
//     const int cycle = 48;
//     remove_rover_test_data(query_path, query_suffix, cycle);

//     // Load and verify test data
//     Node test_data, verify_info;
//     const std::string filename = "multi_curv3d_blueprint.cycle_000048.root";
//     const std::string baseline_path = 
//         utils::join_file_path(std::string(ASCENT_T_DATA_DIR), filename);
//     relay::io::blueprint::load_mesh(baseline_path, test_data);
//     EXPECT_TRUE(blueprint::mesh::verify(test_data, verify_info));

//     // Define Ascent actions
//     Node extracts;
//     extracts["e1/type"] = "xray";
//     extracts["e1/params/rover/filename"] = query_path;
//     extracts["e1/params/rover/absorption"] = "d";
//     extracts["e1/params/rover/emission"] = "p";
//     extracts["e1/params/rover/output_type"] = "yaml";
//     // TODO: Investigate why using double precision with this
//     // dataset has an artifact in the intensity output
//     // extracts["e1/params/rover/precision"] = "double";
//     extracts["e1/params/rover/divide_emis_by_absorb"] = "true";

//     Node actions;
//     Node &add_extracts = actions.append();
//     add_extracts["action"] = "add_extracts";
//     add_extracts["extracts"] = extracts;

//     // Execute Ascent actions
//     Ascent ascent;
//     Node ascent_opts;
//     ascent_opts["exceptions"] = "forward";
//     ascent.open(ascent_opts);
//     ascent.publish(test_data);
//     ascent.execute(actions);
//     // TODO can we ask Ascent for the name of the file it wrote?
//     // std::cout << ascent.info().to_yaml() << std::endl;
//     ascent.close();

//     // Load and verify output mesh
//     Node xray_blueprint_output;
//     relay::io::blueprint::load_mesh(output_data_path, xray_blueprint_output);
//     EXPECT_TRUE(blueprint::mesh::verify(xray_blueprint_output, verify_info));

//     // Load and verify baseline data
//     Node baseline_data;
//     get_default_baseline(baseline_data, extracts["e1/params"], cycle);

//     // Manually override the remaining fields with expected values
//     baseline_data["time"] = 4.80000019073486;
//     baseline_data["xray_view/position"] = {0.0, 2.49999904632568, 47.0156211853027};
//     baseline_data["xray_view/look_at"] = {0.0, 2.49999904632568, 15.0};
//     baseline_data["xray_view/near_plane"] = 3.20156216621399;
//     baseline_data["xray_view/far_plane"] = 320.156219482422;
//     baseline_data["xray_data/detector_width"] = 3.69684552235394;
//     baseline_data["xray_data/detector_height"] = 3.69684552235394;
//     baseline_data["xray_data/intensity_max"] = 0.241532012820244;
//     baseline_data["xray_data/optical_depth_max"] = 124.861480712891;

//     // Diff the baseline data with our new output
//     const Node &state_output = xray_blueprint_output["domain_000000/state"];
//     check_blueprint_diff(baseline_data, state_output);

//     // Render and verify each field
//     render_fields(xray_blueprint_output, query_path, cycle);

//     // Dump info
//     const std::string msg = "Rendered XRay diagnostic images of the multi_curv3d dataset";
//     ASCENT_ACTIONS_DUMP(actions, query_path, msg);
// }

// //-----------------------------------------------------------------------------
// TEST(ascent_rover, test_xray_blueprint_multi_curv3d_rotated)
// {
//     ASCENT_INFO("Testing xray extract on multi_curv3d data (rotated)\n");

//     if (is_viskores_disabled())
//     {
//         return; // Returning early is equivalent to passing the test
//     }

//     // Test names
//     const std::string query_name = "tout_rover_xray_blueprint_multi_curv3d_rotated";
//     const std::string query_suffix = "_000048.cycle_000048.root";
    
//     // Set up paths
//     const std::string output_path = prepare_output_dir();
//     const std::string query_path = utils::join_file_path(output_path, query_name);
//     const std::string output_data_path = query_path + query_suffix;

//     // Remove old test data
//     const int cycle = 48;
//     remove_rover_test_data(query_path, query_suffix, cycle);

//     // Load and verify test data
//     Node test_data, verify_info;
//     const std::string filename = "multi_curv3d_blueprint.cycle_000048.root";
//     const std::string baseline_path = 
//         utils::join_file_path(std::string(ASCENT_T_DATA_DIR), filename);
//     relay::io::blueprint::load_mesh(baseline_path, test_data);
//     EXPECT_TRUE(blueprint::mesh::verify(test_data, verify_info));

//     // Define Ascent actions
//     Node extracts;
//     extracts["e1/type"] = "xray";
//     extracts["e1/params/rover/filename"] = query_path;
//     extracts["e1/params/rover/absorption"] = "d";
//     extracts["e1/params/rover/emission"] = "p";
//     extracts["e1/params/rover/output_type"] = "json";
//     extracts["e1/params/camera/azimuth"] = 45.0;
//     extracts["e1/params/camera/elevation"] = 45.0;

//     Node actions;
//     Node &add_extracts = actions.append();
//     add_extracts["action"] = "add_extracts";
//     add_extracts["extracts"] = extracts;

//     // Execute Ascent actions
//     Ascent ascent;
//     Node ascent_opts;
//     ascent_opts["exceptions"] = "forward";
//     ascent.open(ascent_opts);
//     ascent.publish(test_data);
//     ascent.execute(actions);
//     // TODO can we ask Ascent for the name of the file it wrote?
//     // std::cout << ascent.info().to_yaml() << std::endl;
//     ascent.close();

//     // Load and verify output mesh
//     Node xray_blueprint_output;
//     relay::io::blueprint::load_mesh(output_data_path, xray_blueprint_output);
//     EXPECT_TRUE(blueprint::mesh::verify(xray_blueprint_output, verify_info));

//     // Load and verify baseline data
//     Node baseline_data;
//     get_default_baseline(baseline_data, extracts["e1/params"], cycle);

//     // Manually override the remaining fields with expected values
//     baseline_data["time"] = 4.80000019073486;
//     baseline_data["xray_view/position"] = {16.0078086853027, 25.1384582519531, 31.0078086853027};
//     baseline_data["xray_view/look_at"] = {0.0, 2.49999904632568, 15.0};
//     baseline_data["xray_view/near_plane"] = 3.20156216621399;
//     baseline_data["xray_view/far_plane"] = 320.156219482422;
//     baseline_data["xray_data/detector_width"] = 3.69684552235394;
//     baseline_data["xray_data/detector_height"] = 3.69684552235394;
//     baseline_data["xray_data/intensity_max"] = 0.478814035654068;
//     baseline_data["xray_data/optical_depth_max"] = 36.9157333374023;

//     // Diff the baseline data with our new output
//     const Node &state_output = xray_blueprint_output["domain_000000/state"];
//     check_blueprint_diff(baseline_data, state_output);
    
//     // Render and verify each field
//     render_fields(xray_blueprint_output, query_path, cycle);

//     // Dump info
//     const std::string msg = "Rendered XRay diagnostic images of the multi_curv3d dataset (rotated)";
//     ASCENT_ACTIONS_DUMP(actions, query_path, msg);
// }

// #if 0
// //-----------------------------------------------------------------------------
// TEST(ascent_rover, test_xray_blueprint_tire)
// {
//     // the viskores runtime is currently our only rendering runtime
//     Node n;
//     ascent::about(n);
//     // only run this test if ascent was built with viskores support
//     if(is_vtk_disabled(n))
//     {
//         return;
//     }

//     //
//     // Open an example mesh.
//     //
//     Node data, verify_info;
//     const std::string root_file = 
//         conduit::utils::join_file_path(std::string(ASCENT_T_DATA_DIR),
//                                        "tire_blueprint.cycle_000000.root");

//     conduit::relay::io::blueprint::load_mesh(root_file, data);

//     EXPECT_TRUE(conduit::blueprint::mesh::verify(data, verify_info));

//     ASCENT_INFO("Testing xray_extract on tire example\n");

//     const std::string query_output_path = prepare_output_dir();
//     const std::string query_output_file = 
//         conduit::utils::join_file_path(query_output_path,
//                                        "tout_rover_xray_tire_blueprint_query");

//     // remove old images before rendering
//     remove_test_image(query_output_file);

//     //
//     // Create the actions.
//     //

//     conduit::Node extracts;
//     extracts["e1/type"] = "xray";
//     // field names are pressure, sb, and temperature
//     extracts["e1/params/rover/absorption"] = "pressure";
//     // extracts["e1/params/rover/emission"] = "pressure";
//     extracts["e1/params/rover/filename"] = query_output_file;
//     extracts["e1/params/rover/output_type"] = "yaml";

//     conduit::Node actions;
//     // add the pipeline
//     conduit::Node &add_extracts = actions.append();
//     add_extracts["action"] = "add_extracts";
//     add_extracts["extracts"] = extracts;

//     //
//     // Run Ascent
//     //

//     Ascent ascent;

//     Node ascent_opts;
//     ascent.open(ascent_opts);
//     ascent.publish(data);
//     // TODO: Figure out why is this so slow to run
//     ascent.execute(actions);
//     // TODO can we ask Ascent for the name of the file it wrote?
//     // std::cout << ascent.info().to_yaml() << std::endl;
//     ascent.close();

//     const std::string full_outfile_name = query_output_file + ".cycle_000000.root";

//     Node load_mesh;
//     conduit::relay::io::blueprint::load_mesh(full_outfile_name, load_mesh);
//     EXPECT_TRUE(conduit::blueprint::mesh::verify(load_mesh, verify_info));

//     const std::string image_output_path = prepare_output_dir();
//     const std::string image_output_base =
//         conduit::utils::join_file_path(image_output_path, "tout_rover_xray_tire");

//     render_blueprint_result("intensities", image_output_base, load_mesh);
//     EXPECT_TRUE(check_test_image(image_output_base, 0.01f, 48));
    
//     std::string msg = "Render an XRay diagnostic image of the tire mesh";
//     ASCENT_ACTIONS_DUMP_CYCLE(actions, image_output_base, msg, 48);
// }

// //-----------------------------------------------------------------------------
// TEST(ascent_rover, test_xray_blueprint_curv2d)
// {
//     // the viskores runtime is currently our only rendering runtime
//     Node n;
//     ascent::about(n);
//     // only run this test if ascent was built with viskores support
//     if(is_vtk_disabled(n))
//     {
//         return;
//     }

//     //
//     // Open an example mesh.
//     //
//     Node data, verify_info;
//     const std::string root_file = 
//         conduit::utils::join_file_path(std::string(ASCENT_T_DATA_DIR),
//                                        "curv2d_blueprint.cycle_000048.root");

//     conduit::relay::io::blueprint::load_mesh(root_file, data);

//     EXPECT_TRUE(conduit::blueprint::mesh::verify(data, verify_info));

//     ASCENT_INFO("Testing xray_extract on curv2d example\n");

//     const std::string query_output_path = prepare_output_dir();
//     const std::string query_output_file = 
//         conduit::utils::join_file_path(query_output_path,
//                                        "tout_rover_xray_curv2d_blueprint_query");

//     // remove old images before rendering
//     remove_test_image(query_output_file, 48);

//     //
//     // Create the actions.
//     //

//     conduit::Node extracts;
//     extracts["e1/type"] = "xray";
//     extracts["e1/params/rover/absorption"] = "d";
//     extracts["e1/params/rover/emission"] = "p";
//     extracts["e1/params/rover/filename"] = query_output_file;
//     extracts["e1/params/rover/output_type"] = "yaml";

//     conduit::Node actions;
//     // add the pipeline
//     conduit::Node &add_extracts = actions.append();
//     add_extracts["action"] = "add_extracts";
//     add_extracts["extracts"] = extracts;

//     //
//     // Run Ascent
//     //

//     Ascent ascent;

//     Node ascent_opts;
//     ascent.open(ascent_opts);
//     ascent.publish(data);
//     // TODO: It seems that rover doesn't support datasets defined using z/r
//     ascent.execute(actions);
//     // TODO can we ask Ascent for the name of the file it wrote?
//     // std::cout << ascent.info().to_yaml() << std::endl;
//     ascent.close();

//     const std::string full_outfile_name = query_output_file + "_000048.cycle_000048.root";

//     Node load_mesh;
//     conduit::relay::io::blueprint::load_mesh(full_outfile_name, load_mesh);
//     EXPECT_TRUE(conduit::blueprint::mesh::verify(load_mesh, verify_info));

//     const std::string image_output_path = prepare_output_dir();
//     const std::string image_output_base =
//         conduit::utils::join_file_path(image_output_path, "tout_rover_xray_curv2d");

//     render_blueprint_result("intensities", image_output_base, load_mesh);
//     EXPECT_TRUE(check_test_image(image_output_base, 0.01f, 48));
    
//     std::string msg = "Render an XRay diagnostic image of the curv2d mesh";
//     ASCENT_ACTIONS_DUMP_CYCLE(actions, image_output_base, msg, 48);
// }

// //-----------------------------------------------------------------------------
// TEST(ascent_rover, test_xray_serial_image_params)
// {
//     // the viskores runtime is currently our only rendering runtime
//     Node n;
//     ascent::about(n);
//     // only run this test if ascent was built with viskores support
//     if(is_vtk_disabled(n))
//     {
//         return;
//     }

//     //
//     // Create an example mesh.
//     //

//     Node data;
//     Node verify_info;
//     conduit::blueprint::mesh::examples::braid("hexs",
//                                               EXAMPLE_MESH_SIDE_DIM,
//                                               EXAMPLE_MESH_SIDE_DIM,
//                                               EXAMPLE_MESH_SIDE_DIM,
//                                               data);
//     EXPECT_TRUE(conduit::blueprint::mesh::verify(data, verify_info));
//     data.print();
//     // get_valid_test_data(data);

//     ASCENT_INFO("Testing xray_extract\n");

//     string output_path = prepare_output_dir();
//     string output_file = conduit::utils::join_file_path(output_path, "tout_rover_xray_params");

//     // remove old images before rendering
//     remove_test_image(output_file);

//     //
//     // Create the actions.
//     //

//     conduit::Node extracts;
//     extracts["e1/type"]  = "xray";
//     // populate some param examples
//     extracts["e1/params/rover/absorption"] = "radial";
//     extracts["e1/params/rover/precision"] = "single";
//     extracts["e1/params/rover/filename"] = output_file;
//     extracts["e1/params/rover/unit_scalar"] = 0.001f;
//     extracts["e1/params/image_params/min_value"] = 0.006f;
//     extracts["e1/params/image_params/max_value"] = 1.000;
//     extracts["e1/params/image_params/log_scale"] = "true";

//     conduit::Node actions;
//     // add the pipeline
//     conduit::Node &add_extracts = actions.append();
//     add_extracts["action"] = "add_extracts";
//     add_extracts["extracts"] = extracts;

//     //
//     // Run Ascent
//     //

//     Ascent ascent;

//     Node ascent_opts;
//     ascent_opts["exceptions"] = "forward";
//     ascent.open(ascent_opts);
//     ascent.publish(data);
//     ascent.execute(actions);
//     ascent.close();

//     // check that we created an image
//     // NOTE: RELAXED TOLERANCE TO FROM 0.0001f
//     //       to mitigate differences between platforms
//     EXPECT_TRUE(check_test_image(output_file, 0.01f));

//     std::string msg = "An example of using the xray extract.";
//     ASCENT_ACTIONS_DUMP(actions, output_file, msg);
// }

// //-----------------------------------------------------------------------------
// TEST(ascent_rover, test_xray_serial)
// {
//     // the viskores runtime is currently our only rendering runtime
//     Node n;
//     ascent::about(n);
//     // only run this test if ascent was built with viskores support
//     if(is_vtk_disabled(n))
//     {
//         return;
//     }

//     //
//     // Create an example mesh.
//     //
    
//     Node data;
//     get_valid_test_data(data);

//     ASCENT_INFO("Testing xray_extract\n");

//     string output_path = prepare_output_dir();
//     string output_file = conduit::utils::join_file_path(output_path, "tout_rover_xray");

//     // remove old images before rendering
//     remove_test_image(output_file);

//     //
//     // Create the actions.
//     //

//     conduit::Node extracts;
//     extracts["e1/type"]  = "xray";
//     extracts["e1/params/rover/absorption"] = "radial";
//     extracts["e1/params/rover/emission"] = "radial";
//     extracts["e1/params/rover/filename"] = output_file;

//     conduit::Node actions;
//     conduit::Node &add_extracts = actions.append();
//     add_extracts["action"] = "add_extracts";
//     add_extracts["extracts"] = extracts;

//     //
//     // Run Ascent
//     //

//     Ascent ascent;

//     Node ascent_opts;
//     ascent.open(ascent_opts);
//     ascent.publish(data);
//     ascent.execute(actions);
//     ascent.close();

//     // check that we created an image
//     // NOTE: RELAXED TOLERANCE TO FROM 0.0001f
//     //       to mitigate differences between platforms
//     EXPECT_TRUE(check_test_image(output_file, 0.01f));

//     std::string msg = "An example of using the xray extract.";
//     ASCENT_ACTIONS_DUMP(actions,output_file,msg);
// }
// #endif

// //-----------------------------------------------------------------------------
// TEST(ascent_rover, generate_xray_image_smoke_all_options_no_helpers)
// {
//     ASCENT_INFO("Generating an xray image with all rover and camera options spelled out inline\n");

//     Node about_info;
//     ascent::about(about_info);
//     if ("disabled" == about_info["runtimes/ascent/viskores/status"].as_string())
//     {
//         ASCENT_INFO("Skipping test: Ascent was built without Viskores\n");
//         return;
//     }

//     Node data;
//     const std::string input_file =
//         conduit::utils::join_file_path(std::string(ASCENT_T_DATA_DIR),
//                                        "curv3d_blueprint.cycle_000048.root");
//     conduit::relay::io::blueprint::load_mesh(input_file, data);

//     //
//     // Set up an output path.
//     //

//     std::string output_path = ASCENT_T_BIN_DIR;
//     output_path = conduit::utils::join_file_path(output_path, "_output");
//     if (!conduit::utils::is_directory(output_path))
//     {
//         conduit::utils::create_directory(output_path);
//     }

//     const std::string output_base =
//         conduit::utils::join_file_path(output_path,
//                                        "tout_rover_xray_all_rover_and_camera_options_no_helpers");
//     const std::string output_root = output_base + "_000048.cycle_000048.root";
//     const std::string image_prefix = output_base + "_intensities";
//     const std::string image_file = image_prefix + "_000048.png";

//     if (conduit::utils::is_file(output_root))
//     {
//         conduit::utils::remove_file(output_root);
//     }
//     if (conduit::utils::is_file(image_file))
//     {
//         conduit::utils::remove_file(image_file);
//     }

//     //
//     // Create the action tree explicitly.
//     //

//     Node extracts;
//     extracts["e1/type"] = "xray";

//     // Rover options:
//     //
//     // absorption              field used for optical depth
//     // background_intensity    initial intensity before emission/absorption
//     // divide_emis_by_absorb   use emission / absorption during tracing
//     // emission                field used for emitted intensity
//     // enable_rays_mesh        include every ray as a mesh in the blueprint output
//     // filename                output path prefix for the xray blueprint
//     // height                  detector image height in pixels
//     // output_type             blueprint protocol: hdf5, yaml, or json
//     // precision               tracing precision: single or double
//     // unit_scalar             scale factor applied to path length units
//     // width                   detector image width in pixels
//     extracts["e1/params/rover/absorption"] = "d";
//     // extracts["e1/params/rover/emission"] = "p";
//     // extracts["e1/params/rover/background_intensity"] = 0.5;
//     // extracts["e1/params/rover/divide_emis_by_absorb"] = "true";
//     extracts["e1/params/rover/enable_rays_mesh"] = "true";
//     extracts["e1/params/rover/filename"] = output_base;
//     extracts["e1/params/rover/width"] = 10;
//     extracts["e1/params/rover/height"] = 10;
//     extracts["e1/params/rover/output_type"] = "hdf5";
//     extracts["e1/params/rover/precision"] = "double";
//     // extracts["e1/params/rover/unit_scalar"] = 0.25;

//     // Camera options:
//     //
//     // azimuth     rotate the camera horizontally around look_at
//     // elevation   rotate the camera vertically around look_at
//     // far_plane   far clipping plane distance
//     // fov         perspective field of view, in degrees
//     // look_at     point the camera looks at
//     // near_plane  near clipping plane distance
//     // position    camera position
//     // up          view-up direction
//     // xpan        horizontal image pan
//     // ypan        vertical image pan
//     // zoom        camera zoom
//     // extracts["e1/params/camera/azimuth"] = 20.0;
//     // extracts["e1/params/camera/elevation"] = 15.0;
//     extracts["e1/params/camera/near_plane"] = 15.0;
//     extracts["e1/params/camera/far_plane"] = 60.0;
//     extracts["e1/params/camera/fov"] = 30.0;
//     double camera_look_at[3] = {0.0, 2.5, 15.0};
//     extracts["e1/params/camera/look_at"].set_float64_ptr(camera_look_at, 3);
//     double camera_position[3] = {0.0, 2.5, 50.0};
//     extracts["e1/params/camera/position"].set_float64_ptr(camera_position, 3);
//     double camera_up[3] = {0.0, 1.0, 0.0};
//     extracts["e1/params/camera/up"].set_float64_ptr(camera_up, 3);
//     // extracts["e1/params/camera/xpan"] = 0.0;
//     // extracts["e1/params/camera/ypan"] = 0.0;
//     // extracts["e1/params/camera/zoom"] = 1.0;

//     // Optional image parameters accepted by the xray extract. These only affect
//     // rover's direct png output path, but they are shown here for completeness.
//     // extracts["e1/params/image_params/log_scale"] = "false";
//     // extracts["e1/params/image_params/min_value"] = 0.0;
//     // extracts["e1/params/image_params/max_value"] = 1.0;

//     Node actions;
//     Node &add_extracts = actions.append();
//     add_extracts["action"] = "add_extracts";
//     add_extracts["extracts"] = extracts;

//     //
//     // Run the xray extract. This creates the xray blueprint at output_root.
//     //

//     Ascent ascent;
//     Node ascent_opts;
//     ascent_opts["exceptions"] = "forward";
//     ascent.open(ascent_opts);
//     ascent.publish(data);
//     ascent.execute(actions);
//     ascent.close();

//     // //
//     // // Load the xray blueprint and render the intensities field to a png.
//     // //

//     // Node xray_output;
//     // conduit::relay::io::blueprint::load_mesh(output_root, xray_output);

//     // Node render_actions;
//     // Node &add_scenes = render_actions.append();
//     // add_scenes["action"] = "add_scenes";
//     // add_scenes["scenes/s1/plots/p1/type"] = "pseudocolor";
//     // add_scenes["scenes/s1/plots/p1/field"] = "intensities";
//     // add_scenes["scenes/s1/renders/r1/image_prefix"] = image_prefix;

//     // Ascent render_ascent;
//     // render_ascent.open(ascent_opts);
//     // render_ascent.publish(xray_output);
//     // render_ascent.execute(render_actions);
//     // render_ascent.close();
// }
