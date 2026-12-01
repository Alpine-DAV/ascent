# Copyright (c) Lawrence Livermore National Security, LLC and other Ascent
# Project developers. See top-level LICENSE AND COPYRIGHT files for dates and
# other details. No copyright assignment is required to contribute to Ascent.
###############################################################################

################################
# Ascent 3rd Party Dependencies
################################

###############################################################################
# gtest, fruit, mpi, cuda, openmp, sphinx and doxygen are handled by blt
###############################################################################

################################
# Setup Python if requested
################################
if(ENABLE_PYTHON)
    include(cmake/thirdparty/SetupPython.cmake)
    message(STATUS "Using Python Include: ${PYTHON_INCLUDE_DIRS}")
    include_directories(${PYTHON_INCLUDE_DIRS})
    # if we don't find python, throw a fatal error
    if(NOT PYTHON_FOUND)
        message(FATAL_ERROR "ENABLE_PYTHON is true, but Python wasn't found.")
    endif()
endif()

# clear DLL runtime path
set(ASCENT_TPL_DLL_PATHS)

################################
# Conduit
################################
include(cmake/thirdparty/SetupConduit.cmake)

################################################################
################################################################
#
# 3rd Party Libs that underpin Ascent's Pipelines
#
################################################################
################################################################

################################
# Caliper
################################
if(CALIPER_DIR)
    include(cmake/thirdparty/SetupCaliper.cmake)
endif()

################################
# Camp
################################
if(CAMP_DIR) # optional for now
    include(cmake/thirdparty/SetupCamp.cmake)
endif()

################################
# Umpire
################################
if(UMPIRE_DIR) # optional for now
    include(cmake/thirdparty/SetupUmpire.cmake)
endif()

################################
# RAJA
################################
if(RAJA_DIR)  # optional for now
    include(cmake/thirdparty/SetupRAJA.cmake)
endif()

################################
# Setup Kokkos
################################
if (KOKKOS_DIR)
  include(cmake/thirdparty/SetupKokkos.cmake)
endif()

################################
# Setup OCCA
################################
if (OCCA_DIR)
  include(cmake/thirdparty/SetupOcca.cmake)
endif()

################################
# Viskores and supporting libs
################################
if(VISKORES_DIR)
    include(cmake/thirdparty/SetupViskores.cmake)
endif()

if(ENABLE_VTKH AND NOT VISKORES_FOUND)
     MESSAGE(FATAL_ERROR "VTK-h support requires Viskores (ENABLE_VTKH=ON and NOT VISKORES_FOUND)")
endif()

#
# Note: HDF5 is fully handled by importing conduit
#

################################
# Setup MFEM if enabled
################################
if (MFEM_DIR)
  include(cmake/thirdparty/SetupMFEM.cmake)
endif()

################################
# Setup Umpire
################################
if (UMPIRE_DIR)
  include(cmake/thirdparty/SetupUmpire.cmake)
endif()

################################
# Setup ADIOS2
################################
if (ADIOS2_DIR)
  include(cmake/thirdparty/SetupADIOS2.cmake)
endif()

################################
# Setup Fides
################################
if (FIDES_DIR)
  include(cmake/thirdparty/SetupFides.cmake)
endif()

################################
# Setup Babelflow
################################
if (BABELFLOW_DIR OR BabelFlow_DIR)
  include(cmake/thirdparty/SetupBabelFlow.cmake)
endif()


################################
# Setup GenTen
################################
if (GENTEN_DIR)
  include(cmake/thirdparty/SetupGenTen.cmake)
endif()

if (CATALYST_DIR)
  include(cmake/thirdparty/SetupCatalyst.cmake)
endif()

################################
# C++ standard required by Kokkos
################################
# Code that includes the Kokkos headers needs at least the C++ standard
# that Kokkos was built with, which is C++20 or newer since Kokkos 5.
# Kokkos is found via KOKKOS_DIR or as a dependency of Viskores. Its
# targets raise the C++ standard of CXX sources, but not of CUDA and HIP
# sources, so check those for every Kokkos version. For Kokkos 5, also
# check CXX, so that all of Ascent is compiled with one standard.
if(Kokkos_FOUND)
    set(_kokkos_std "")
    set(_kokkos_desc "Kokkos ${Kokkos_VERSION}")
    if("${Kokkos_CXX_STANDARD}" MATCHES "^[0-9]+$")
        set(_kokkos_std "${Kokkos_CXX_STANDARD}")
        set(_kokkos_desc "${_kokkos_desc} (built with C++${Kokkos_CXX_STANDARD})")
    endif()
    set(_kokkos_std_langs)
    # Kokkos 5 (develop snapshots before 5.0.0 are versioned 4.99.x)
    if(Kokkos_VERSION VERSION_GREATER_EQUAL 4.99)
        if("${_kokkos_std}" STREQUAL "" OR _kokkos_std LESS 20)
            set(_kokkos_std 20)
        endif()
        list(APPEND _kokkos_std_langs CXX)
    endif()
    if(ENABLE_CUDA)
        list(APPEND _kokkos_std_langs CUDA)
    endif()
    if(ENABLE_HIP)
        list(APPEND _kokkos_std_langs HIP)
    endif()
    if("${_kokkos_std}" STREQUAL "")
        # Kokkos did not export its standard: nothing to check against
        set(_kokkos_std_langs)
    endif()
    foreach(_lang ${_kokkos_std_langs})
        set(_lang_std "${CMAKE_${_lang}_STANDARD}")
        # note: C++98 is "98", which compares greater than 20
        if("${_lang_std}" STREQUAL "" OR
           "${_lang_std}" STREQUAL "98" OR
           _lang_std LESS _kokkos_std)
            if("${_lang_std}" STREQUAL "")
                set(_lang_std "the compiler default")
            else()
                set(_lang_std "C++${_lang_std}")
            endif()
            # BLT_CXX_STD sets CMAKE_CXX_STANDARD, and CMAKE_CUDA_STANDARD
            # and CMAKE_HIP_STANDARD only if they are not set already
            set(_lang_hint "-DBLT_CXX_STD=c++${_kokkos_std}")
            if(NOT _lang STREQUAL "CXX")
                set(_lang_hint "${_lang_hint} and set CMAKE_${_lang}_STANDARD to ${_kokkos_std} or newer (or leave it unset)")
            endif()
            message(FATAL_ERROR
                    "${_kokkos_desc} requires C++${_kokkos_std} or newer, but "
                    "${_lang} sources are compiled with ${_lang_std} "
                    "(BLT_CXX_STD=${BLT_CXX_STD}, "
                    "CMAKE_${_lang}_STANDARD=${CMAKE_${_lang}_STANDARD}). "
                    "Configure Ascent with ${_lang_hint}.")
        endif()
    endforeach()
    unset(_lang)
    unset(_lang_std)
    unset(_lang_hint)
    unset(_kokkos_std)
    unset(_kokkos_desc)
    unset(_kokkos_std_langs)
endif()
