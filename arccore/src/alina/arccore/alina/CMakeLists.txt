include (srcs.cmake)

arccore_add_component_library(alina
  FILES ${SOURCES}
)
target_link_libraries(arccore_alina PUBLIC arccore_accelerator)
target_sources(arccore_alina PRIVATE ${SOURCES_INTERNAL})

if (ARCCORE_CXX_COMPILER_IS_GNU_OR_CLANG_BASED)
  target_compile_options(arccore_alina PUBLIC -Wno-conversion -Wno-float-conversion)
endif()

#----------------------------------------------------------------------------
# Add Arccore MPI
# In the future, it will not be needed. Only 'arccore_message_passing' will be needed

if (NOT ARCCORE_ENABLE_MPI)
  message(FATAL_ERROR "Alina is enabled but need MPI but this is disabled in Arccore."
    "You have to disable Alina using -DARCCORE_ENABLE_ALINA=OFF or enabling MPI using -DARCCORE_ENABLE_MPI=ON"
    )
endif()
target_link_libraries(arccore_alina PUBLIC Arccore::arccore_message_passing_mpi)

#----------------------------------------------------------------------------
# Find CUDA for cusparse
#----------------------------------------------------------------------------
if (ARCCORE_HAS_CUDA)
  find_package(CUDAToolkit REQUIRED)
  if (TARGET CUDA::cusparse)
    add_library(cuda_target INTERFACE)
    target_link_libraries(cuda_target INTERFACE CUDA::cusparse)
  endif()
endif()

#----------------------------------------------------------------------------
# Find Metis/Parmetis
#----------------------------------------------------------------------------
find_package(Metis QUIET)
find_package(Parmetis)
if(Parmetis_FOUND)
  message(STATUS "Found Parmetis for Alina")
  target_compile_definitions(arccore_alina PUBLIC ARCCORE_ALINA_HAVE_PARMETIS ARCCORE_ALINA_HAVE_PARMETIS)
  target_link_libraries(arccore_alina PRIVATE arccon::Parmetis)
endif()

#----------------------------------------------------------------------------
# Check compilation of tests and samples
#----------------------------------------------------------------------------


if (ARCCORE_ENABLE_TESTS)
  add_subdirectory(tests)
endif()

option(ARCCORE_ALINA_BUILD_SAMPLES "Build Alina samples" OFF)

if (ARCCORE_ALINA_BUILD_SAMPLES)
  add_subdirectory(samples)
  add_subdirectory(tutorial)
endif()

# ----------------------------------------------------------------------------
# Local Variables:
# tab-width: 2
# indent-tabs-mode: nil
# coding: utf-8-with-signature
# End:
