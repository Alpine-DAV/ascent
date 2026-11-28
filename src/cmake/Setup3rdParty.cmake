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
# Kokkos 5 requires C++20
################################
# Kokkos is found via KOKKOS_DIR or as a dependency of Viskores. Its
# targets raise the C++ standard of CXX sources only, so check every
# language that can include Kokkos headers, including CUDA and HIP.
if(Kokkos_FOUND AND Kokkos_VERSION VERSION_GREATER_EQUAL 5.0.0)
    set(_kokkos_std_langs CXX)
    if(ENABLE_CUDA)
        list(APPEND _kokkos_std_langs CUDA)
    endif()
    if(ENABLE_HIP)
        list(APPEND _kokkos_std_langs HIP)
    endif()
    foreach(_lang ${_kokkos_std_langs})
        set(_lang_std "${CMAKE_${_lang}_STANDARD}")
        # note: C++98 is "98", which compares greater than 20
        if("${_lang_std}" STREQUAL "" OR
           "${_lang_std}" STREQUAL "98" OR
           "${_lang_std}" LESS 20)
            if("${_lang_std}" STREQUAL "")
                set(_lang_std "the compiler default")
            else()
                set(_lang_std "C++${_lang_std}")
            endif()
            # BLT_CXX_STD sets CMAKE_CXX_STANDARD, and CMAKE_CUDA_STANDARD
            # and CMAKE_HIP_STANDARD only if they are not set already
            set(_lang_hint "-DBLT_CXX_STD=c++20")
            if(NOT _lang STREQUAL "CXX")
                set(_lang_hint "${_lang_hint} and set CMAKE_${_lang}_STANDARD to 20 or newer (or leave it unset)")
            endif()
            message(FATAL_ERROR
                    "Kokkos ${Kokkos_VERSION} requires C++20 or newer, but "
                    "${_lang} sources are compiled with ${_lang_std} "
                    "(BLT_CXX_STD=${BLT_CXX_STD}, "
                    "CMAKE_${_lang}_STANDARD=${CMAKE_${_lang}_STANDARD}). "
                    "Configure Ascent with ${_lang_hint}.")
        endif()
    endforeach()
    unset(_lang)
    unset(_lang_std)
    unset(_lang_hint)
    unset(_kokkos_std_langs)
endif()
