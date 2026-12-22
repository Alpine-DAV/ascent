//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//
// Copyright (c) Lawrence Livermore National Security, LLC and other Ascent
// Project developers. See top-level LICENSE AND COPYRIGHT files for dates and
// other details. No copyright assignment is required to contribute to Ascent.
//~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~//

//-----------------------------------------------------------------------------
///
/// file: t_ascent_mpi_rover.cpp
///
//-----------------------------------------------------------------------------


#include "gtest/gtest.h"

#include <ascent.hpp>

#include <math.h>
#include <mpi.h>

#include <conduit_blueprint_mpi.hpp>

#include "rover_test_utils.hpp"

using namespace std;
using namespace conduit;
using namespace ascent;

// MPI variables that get used everywhere
int par_rank = 0;
int par_size = 1;

//
// MPI Rover X-Ray tests
//

// TODO: Create an imaging planes and rays mesh test for MPI

//-----------------------------------------------------------------------------
TEST(ascent_rover, test_xray_mpi_blueprint_braid_uniform_multi_domain)
{
    // Set up MPI
    MPI_Comm_rank(COMM, &par_rank);
    MPI_Comm_size(COMM, &par_size);
    const bool is_root = (0 == par_rank);

    if (is_root)
    {
        ASCENT_INFO("Testing xray extract using MPI on a conduit braid_uniform_multi_domain example mesh\n");
    }

    if (is_viskores_disabled(is_root))
    {
        return; // Returning early is equivalent to passing the test
    }

    // Test names
    const std::string query_name = "tout_rover_xray_mpi_blueprint_braid_uniform_multi_domain";
    const std::string query_suffix = "_000000.cycle_000000.root";

    // Set up paths
    const std::string output_path = prepare_output_dir();
    const std::string query_path = utils::join_file_path(output_path, query_name);
    const std::string output_data_path = query_path + query_suffix;

    // Remove old test data
    remove_rover_test_data(query_path, query_suffix);

    // Generate test data
    Node test_data;
    get_mpi_braid_multi_domain_test_data(test_data, par_rank, par_size);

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
    ascent_opts["mpi_comm"] = MPI_Comm_c2f(COMM);
    ascent.open(ascent_opts);
    ascent.publish(test_data);
    ascent.execute(actions);
    // TODO can we ask Ascent for the name of the file it wrote?
    // std::cout << ascent.info().to_yaml() << std::endl;
    ascent.close();
    
    // Load and verify output mesh
    Node xray_blueprint_output, verify_info;
    relay::mpi::io::blueprint::load_mesh(output_data_path, xray_blueprint_output, COMM);
    EXPECT_TRUE(blueprint::mpi::mesh::verify(xray_blueprint_output, verify_info, COMM));

    // Rover's output is only single-domain, so we only use rank 0 to verify the output
    if (is_root)
    {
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
    }

    // Render and verify each field
    render_fields(xray_blueprint_output, query_path);

    // We only want to dump info if we are rank 0
    if (is_root)
    {
        // Dump info
        const std::string msg = "Rendered x-ray diagnostic images using MPI on a conduit braid_uniform_multi_domain example mesh";
        ASCENT_ACTIONS_DUMP(actions, query_path, msg);
    }
}

//-----------------------------------------------------------------------------
TEST(ascent_rover, test_xray_mpi_blueprint_braid_uniform_multi_domain_rotated)
{
    // Set up MPI
    MPI_Comm_rank(COMM, &par_rank);
    MPI_Comm_size(COMM, &par_size);
    const bool is_root = (0 == par_rank);

    if (is_root)
    {
        ASCENT_INFO("Testing xray extract using MPI on a conduit braid_uniform_multi_domain example mesh (rotated)\n");
    }

    if (is_viskores_disabled(is_root))
    {
        return; // Returning early is equivalent to passing the test
    }

    // Test names
    const std::string query_name = "tout_rover_xray_mpi_blueprint_braid_uniform_multi_domain_rotated";
    const std::string query_suffix = "_000000.cycle_000000.root";

    // Set up paths
    const std::string output_path = prepare_output_dir();
    const std::string query_path = utils::join_file_path(output_path, query_name);
    const std::string output_data_path = query_path + query_suffix;
    
    // Remove old test data
    remove_rover_test_data(query_path, query_suffix);

    // Generate test data
    Node test_data;
    get_mpi_braid_multi_domain_test_data(test_data, par_rank, par_size);

    // Define Ascent actions
    Node extracts;
    extracts["e1/type"] = "xray";
    extracts["e1/params/rover/filename"] = query_path;
    extracts["e1/params/rover/absorption"] = "radial";
    extracts["e1/params/rover/emission"] = "radial";
    extracts["e1/params/rover/output_type"] = "json";
    extracts["e1/params/rover/background_intensity"] = 12.34;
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
    ascent_opts["mpi_comm"] = MPI_Comm_c2f(COMM);
    ascent.open(ascent_opts);
    ascent.publish(test_data);
    ascent.execute(actions);
    // TODO can we ask Ascent for the name of the file it wrote?
    // std::cout << ascent.info().to_yaml() << std::endl;
    ascent.close();
    
    // Load and verify output mesh
    Node xray_blueprint_output, verify_info;
    relay::mpi::io::blueprint::load_mesh(output_data_path, xray_blueprint_output, COMM);
    EXPECT_TRUE(blueprint::mpi::mesh::verify(xray_blueprint_output, verify_info, COMM));

    // Rover's output is only single-domain, so we only use rank 0 to verify the output
    if (is_root)
    {
        // Load and verify baseline data
        Node baseline_data;
        get_default_baseline(baseline_data, extracts["e1/params"]);
    
        // Manually override the remaining fields with expected values
        baseline_data["time"] = 3.1414999961853;
        baseline_data["xray_view/position"] = {40.0, 34.6410140991211, 17.3205070495605};
        baseline_data["xray_view/look_at"] = {10.0, 0.0, 0.0};
        baseline_data["xray_view/near_plane"] = 4.89897966384888;
        baseline_data["xray_view/far_plane"] = 489.89794921875;
        baseline_data["xray_data/detector_width"] = 5.65685440236809;
        baseline_data["xray_data/detector_height"] = 5.65685440236809;
        baseline_data["xray_data/intensity_max"] = 173.205078125;
        baseline_data["xray_data/intensity_min"] = 12.3400001525879;
        baseline_data["xray_data/optical_depth_max"] = 3102.98266601562;

        // Diff the baseline data with our new output
        const Node &state_output = xray_blueprint_output["domain_000000/state"];
        check_blueprint_diff(baseline_data, state_output);
    }

    // Render and verify each field
    render_fields(xray_blueprint_output, query_path);

    // We only want to dump info if we are rank 0
    if (is_root)
    {
        // Dump info
        const std::string msg = "Rendered x-ray diagnostic images using MPI on a conduit braid_uniform_multi_domain example mesh (rotated)";
        ASCENT_ACTIONS_DUMP(actions, query_path, msg);
    }
}

//-----------------------------------------------------------------------------
TEST(ascent_rover, test_xray_mpi_blueprint_braid_uniform_multi_domain_absorption_only)
{
    // Set up MPI
    MPI_Comm_rank(COMM, &par_rank);
    MPI_Comm_size(COMM, &par_size);
    const bool is_root = (0 == par_rank);

    if (is_root)
    {
        ASCENT_INFO("Testing xray extract using MPI on a conduit braid_uniform_multi_domain example mesh (absorption only)\n");
    }

    if (is_viskores_disabled(is_root))
    {
        return; // Returning early is equivalent to passing the test
    }

    // Test names
    const std::string query_name = "tout_rover_xray_mpi_blueprint_braid_uniform_multi_domain_absorption_only";
    const std::string query_suffix = "_000000.cycle_000000.root";

    // Set up paths
    const std::string output_path = prepare_output_dir();
    const std::string query_path = utils::join_file_path(output_path, query_name);
    const std::string output_data_path = query_path + query_suffix;

    // Remove old test data
    remove_rover_test_data(query_path, query_suffix);

    // Generate test data
    Node test_data;
    get_mpi_braid_multi_domain_test_data(test_data, par_rank, par_size);

    // Define Ascent actions
    Node extracts;
    extracts["e1/type"] = "xray";
    extracts["e1/params/rover/filename"] = query_path;
    extracts["e1/params/rover/absorption"] = "radial";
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
    ascent_opts["mpi_comm"] = MPI_Comm_c2f(COMM);
    ascent.open(ascent_opts);
    ascent.publish(test_data);
    ascent.execute(actions);
    // TODO can we ask Ascent for the name of the file it wrote?
    // std::cout << ascent.info().to_yaml() << std::endl;
    ascent.close();
    
    // Load and verify output mesh
    Node xray_blueprint_output, verify_info;
    relay::mpi::io::blueprint::load_mesh(output_data_path, xray_blueprint_output, COMM);
    EXPECT_TRUE(blueprint::mpi::mesh::verify(xray_blueprint_output, verify_info, COMM));

    // Rover's output is only single-domain, so we only use rank 0 to verify the output
    if (is_root)
    {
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
        baseline_data["xray_data/optical_depth_max"] = 3668.14749205133;

        // Diff the baseline data with our new output
        const Node &state_output = xray_blueprint_output["domain_000000/state"];
        check_blueprint_diff(baseline_data, state_output);
    }

    // Render and verify each field
    const int cycle = 0;
    const bool render_intensities = false;
    render_fields(xray_blueprint_output, query_path, cycle, render_intensities);

    // We only want to dump info if we are rank 0
    if (is_root)
    {
        // Dump info
        const std::string msg = "Rendered x-ray diagnostic images using MPI on a conduit braid_uniform_multi_domain example mesh (absorption only)";
        ASCENT_ACTIONS_DUMP(actions, query_path, msg);
    }
}

//-----------------------------------------------------------------------------
TEST(ascent_rover, test_xray_mpi_blueprint_braid_uniform_single_domain_multiple_ranks)
{
    // Set up MPI
    MPI_Comm_rank(COMM, &par_rank);
    MPI_Comm_size(COMM, &par_size);
    const bool is_root = (0 == par_rank);

    if (is_root)
    {
        ASCENT_INFO("Testing xray extract using MPI on a conduit braid_uniform_single_domain example mesh\n");
    }

    if (is_viskores_disabled(is_root))
    {
        return; // Returning early is equivalent to passing the test
    }

    // Test names
    const std::string query_name = "tout_rover_xray_mpi_blueprint_braid_uniform_single_domain";
    const std::string query_suffix = "_000000.cycle_000000.root";

    // Set up paths
    const std::string output_path = prepare_output_dir();
    const std::string query_path = utils::join_file_path(output_path, query_name);
    const std::string output_data_path = query_path + query_suffix;
    
    // Remove old test data
    remove_rover_test_data(query_path, query_suffix);

    // Generate test data
    Node test_data;

    // We only want rank 0 to have data so that we test the case in which
    // multiple ranks are used but not all of them have data
    if (is_root)
    {
        get_braid_multi_domain_test_data(test_data, 1);
    }

    // Define Ascent actions
    Node extracts;
    extracts["e1/type"] = "xray";
    extracts["e1/params/rover/filename"] = query_path;
    extracts["e1/params/rover/absorption"] = "radial";
    extracts["e1/params/rover/emission"] = "radial";
    extracts["e1/params/rover/output_type"] = "yaml";

    Node actions;
    Node &add_extracts = actions.append();
    add_extracts["action"] = "add_extracts";
    add_extracts["extracts"] = extracts;

    // Execute Ascent actions
    Ascent ascent;
    Node ascent_opts;
    ascent_opts["exceptions"] = "forward";
    ascent_opts["mpi_comm"] = MPI_Comm_c2f(COMM);
    ascent.open(ascent_opts);
    ascent.publish(test_data);
    ascent.execute(actions);
    // TODO can we ask Ascent for the name of the file it wrote?
    // std::cout << ascent.info().to_yaml() << std::endl;
    ascent.close();
    
    // Load and verify output mesh
    Node xray_blueprint_output, verify_info;
    relay::mpi::io::blueprint::load_mesh(output_data_path, xray_blueprint_output, COMM);
    EXPECT_TRUE(blueprint::mpi::mesh::verify(xray_blueprint_output, verify_info, COMM));

    // Rover's output is only single-domain, so we only use rank 0 to verify the output
    if (is_root)
    {
        // Load and verify baseline data
        Node baseline_data;
        get_default_baseline(baseline_data, extracts["e1/params"]);

        // Manually override the remaining fields with expected values
        baseline_data["time"] = 3.1414999961853;
        baseline_data["xray_view/position"] = {0.0, 0.0, 34.6410179138184};
        baseline_data["xray_view/look_at"] = {0.0, 0.0, 0.0};
        baseline_data["xray_view/near_plane"] = 3.46410179138184;
        baseline_data["xray_view/far_plane"] = 346.410186767578;
        baseline_data["xray_data/detector_width"] = 4.00000016604152;
        baseline_data["xray_data/detector_height"] = 4.00000016604152;
        baseline_data["xray_data/intensity_max"] = 173.205078125;
        baseline_data["xray_data/optical_depth_max"] = 2827.5673828125;
    
        // Diff the baseline data with our new output
        const Node &state_output = xray_blueprint_output["domain_000000/state"];
        check_blueprint_diff(baseline_data, state_output);
    }

    // Render and verify each field
    render_fields(xray_blueprint_output, query_path);

    // We only want to dump info if we are rank 0
    if (is_root)
    {
        // Dump info
        const std::string msg = "Rendered x-ray diagnostic images using MPI on a conduit braid_uniform_multi_domain example mesh";
        ASCENT_ACTIONS_DUMP(actions, query_path, msg);
    }
}

//-----------------------------------------------------------------------------
TEST(ascent_rover, test_xray_mpi_blueprint_multiple_groups)
{
    // Set up MPI
    MPI_Comm_rank(COMM, &par_rank);
    MPI_Comm_size(COMM, &par_size);
    const bool is_root = (0 == par_rank);

    if (is_root)
    {
        ASCENT_INFO("Testing xray extract using MPI on multi-group curv3d example mesh\n");
    }

    if (is_viskores_disabled(is_root))
    {
        return; // Returning early is equivalent to passing the test
    }

    // Test names
    const std::string query_name = "tout_rover_xray_mpi_blueprint_multiple_groups";
    const std::string query_suffix = "_000048.cycle_000048.root";

    // Set up paths
    const std::string output_path = prepare_output_dir();
    const std::string query_path = utils::join_file_path(output_path, query_name);
    const std::string output_data_path = query_path + query_suffix;

    // Remove old test data
    const int cycle = 48;
    remove_rover_test_data(query_path, query_suffix, cycle);

    // Generate test data for MPI
    Node test_data;
    get_multi_group_curv3d_data(test_data);

    // Define Ascent actions
    Node extracts;
    extracts["e1/type"] = "xray";
    extracts["e1/params/rover/filename"] = query_path;
    extracts["e1/params/rover/absorption"] = "d_multi";
    extracts["e1/params/rover/emission"] = "p_multi";
    extracts["e1/params/rover/output_type"] = "yaml";

    Node actions;
    Node &add_extracts = actions.append();
    add_extracts["action"] = "add_extracts";
    add_extracts["extracts"] = extracts;

    // Execute Ascent actions
    Ascent ascent;
    Node ascent_opts;
    ascent_opts["exceptions"] = "forward";
    ascent_opts["mpi_comm"] = MPI_Comm_c2f(COMM);
    ascent.open(ascent_opts);
    ascent.publish(test_data);
    ascent.execute(actions);
    // TODO can we ask Ascent for the name of the file it wrote?
    // std::cout << ascent.info().to_yaml() << std::endl;
    ascent.close();

    // Load and verify output mesh
    Node xray_blueprint_output, verify_info;
    relay::mpi::io::blueprint::load_mesh(output_data_path, xray_blueprint_output, COMM);
    EXPECT_TRUE(blueprint::mpi::mesh::verify(xray_blueprint_output, verify_info, COMM));

    // Rover's output is only single-domain, so we only use rank 0 to verify the output
    if (is_root)
    {
        // Load and verify baseline data
        Node baseline_data;
        get_default_baseline(baseline_data, extracts["e1/params"], cycle);

        // Manually override the remaining fields with expected values
        baseline_data["time"] = 4.80000019073486;
        baseline_data["xray_view/position"] = {0.0, 2.49999904632568, 47.0156211853027};
        baseline_data["xray_view/look_at"] = {0.0, 2.49999904632568, 15.0};
        baseline_data["xray_view/near_plane"] = 3.20156216621399;
        baseline_data["xray_view/far_plane"] = 320.156219482422;
        baseline_data["xray_data/detector_width"] = 3.69684552235394;
        baseline_data["xray_data/detector_height"] = 3.69684552235394;
        baseline_data["xray_data/intensity_max"] = 2.94868206977844;
        baseline_data["xray_data/optical_depth_max"] = 749.168884277344;

        // Diff the baseline data with our new output
        const Node &state_output = xray_blueprint_output["domain_000000/state"];
        check_blueprint_diff(baseline_data, state_output);
    }

    // Render and verify each field for multi-group data
    render_multi_group_fields(xray_blueprint_output, query_path, cycle);

    // We only want to dump info if we are rank 0
    if (is_root)
    {
        // Dump info
        const std::string msg = "Rendered XRay diagnostic images using MPI on an example multi-group curv3d mesh";
        ASCENT_ACTIONS_DUMP(actions, query_path, msg);
    }
}

//-----------------------------------------------------------------------------
int main(int argc, char* argv[])
{
    ::testing::InitGoogleTest(&argc, argv);
    MPI_Init(&argc, &argv);
    int result = RUN_ALL_TESTS();
    MPI_Finalize();
    return result;
}
