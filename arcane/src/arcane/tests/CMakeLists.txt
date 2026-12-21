set(TEST_DIRS . anyitem dof inout)

set(TEST_LIBS ${ARCANE_ADDITIONNAL_TEST_LIBRARIES})
if (TARGET arcane_aleph_tests)
  # Aleph is only available if we have MPI and Linux
  set(TEST_LIBS ${TEST_LIBS} arcane_aleph_tests)
endif ()
set(TEST_LIBS ${TEST_LIBS} ${ARCANE_LIBRARIES})

if (ARCANE_HAS_SOLVERS)
  set(TEST_DIRS ${TEST_DIRS} solvers)
  set(TEST_LIBS ${TEST_LIBS} arcane_solvers)
endif ()

list(APPEND TEST_LIBS arcane_geometry)

if (GEOMETRYKERNEL_FOUND)
  set(TEST_DIRS ${TEST_DIRS} corefinement)
  set(TEST_LIBS ${TEST_LIBS} arcane_corefinement)
endif ()

arcane_find_package(Neo QUIET)
if (Neo_FOUND)
  set(TEST_LIBS ${TEST_LIBS} Neo::Neo)
endif ()

arcane_find_package(hiredis QUIET)
# As in 'arcane/lima', HDF5 is found before Lima. Otherwise 'FindLima' resets
# 'HDF5_FOUND' if the C++ component of HDF5 is missing.
arcane_find_package(HDF5)
arcane_find_package(Lima)
if (Lima_FOUND)
  set(TEST_LIBS ${TEST_LIBS} Lima::Lima)
endif ()
list(APPEND TEST_LIBS arcane_materials)

include(srcs.cmake)
include(how_to_test/srcs.cmake)
include(accelerator/srcs.cmake)
include(cartesianmesh/srcs.cmake)
include(geometry/srcs.cmake)
include(material/srcs.cmake)

list(APPEND ARCANE_SOURCES ${ARCANE_ACCELERATOR_SOURCES})
arcane_accelerator_add_source_files(${ARCANE_ACCELERATOR_SOURCES})

if (TARGET hiredis::hiredis)
  list(APPEND ARCANE_SOURCES RedisUnitTest.cc)
endif ()
if (TARGET Arccore::arccore_alina)
  list(APPEND ARCANE_SOURCES AlinaPoissonUnitTest.cc)
endif ()

set(CURRENT_SRC_PATH ${Arcane_SOURCE_DIR}/src)

set(LIBRARY_OUTPUT_PATH ${CMAKE_BINARY_DIR}/lib)
set(BINARY_OUTPUT_PATH ${CMAKE_BINARY_DIR}/bin)

arcane_add_library(arcane_tests_lib
  INPUT_PATH ${CURRENT_SRC_PATH}
  RELATIVE_PATH arcane/tests
  FILES ${ARCANE_SOURCES}
  AXL_FILES ${AXL_FILES}
)

add_executable(arcane_tests_exec ${ARCANE_SRC_PATH}/arcane/tests/ArcaneTestMain.cc)
set(ARCANE_TEST_PATH ${ARCANEBUILDROOT}/src/arcane/tests)

# Copy the DLLs necessary for the test executable into the directory
if (WIN32)
  add_custom_command(TARGET arcane_tests_exec POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_RUNTIME_DLLS:arcane_tests_exec> $<TARGET_FILE_DIR:arcane_tests_exec>
    COMMAND_EXPAND_LISTS
  )
endif ()

file(MAKE_DIRECTORY ${ARCANEBUILDROOT}/arcane/tests)
file(MAKE_DIRECTORY ${ARCANEBUILDROOT}/arcane/tests/geometry)
file(MAKE_DIRECTORY ${ARCANEBUILDROOT}/arcane/tests/solvers)
file(MAKE_DIRECTORY ${ARCANEBUILDROOT}/arcane/tests/anyitem)
file(MAKE_DIRECTORY ${ARCANEBUILDROOT}/arcane/tests/inout)
file(MAKE_DIRECTORY ${ARCANEBUILDROOT}/arcane/tests/dof)
file(MAKE_DIRECTORY ${ARCANEBUILDROOT}/arcane/tests/discreteoperator)
file(MAKE_DIRECTORY ${ARCANEBUILDROOT}/arcane/tests/corefinement)
file(MAKE_DIRECTORY ${ARCANE_TEST_PATH})

target_link_libraries(arcane_tests_exec PRIVATE ${ADD_NO_AS_NEEDED} arcane_tests_lib)
target_link_libraries(arcane_tests_lib PUBLIC ${ADD_NO_AS_NEEDED} ${TEST_LIBS} arcane_full ${ARCANE_LIBRARIES})
if (TARGET Arccore::arccore_alina)
  target_link_libraries(arcane_tests_lib PUBLIC Arccore::arccore_alina)
endif()
# To put the executable in 'lib'
arcane_target_set_standard_path(arcane_tests_exec)
#set_target_properties(arcane_tests_exec PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
#set_target_properties(arcane_tests_lib PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

configure_file(ArcaneTest.config ${CMAKE_BINARY_DIR}/lib COPYONLY)

if (Neo_FOUND)
  target_compile_definitions(arcane_tests_exec PRIVATE ARCANE_HAS_POLYHEDRAL_MESH_TOOLS)
  target_compile_definitions(arcane_tests_lib PUBLIC ARCANE_HAS_POLYHEDRAL_MESH_TOOLS)
endif ()

# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# Management of C# tests.
# The C# wrapper is needed to be able to use these tests
if (TARGET arcane_dotnet_wrapper_services)
  set(ARCANE_HAS_DOTNET_TESTS TRUE)
  message(STATUS "** ** USING C# TEST LIBS=${ARCANE_LIBRARIES}")
  set(OUTLIB ${LIBRARY_OUTPUT_PATH}/ArcaneTest.dll)
  set(CSPATH ${ARCANE_SRC_PATH}/arcane/tests)
  set(CSOUTPATH ${ARCANEBUILDROOT}/arcane/tests)
  if (ARCANE_ENABLE_DOTNET_PYTHON_WRAPPER)
    # This variable is used when generating the '.csproj' file
    set(_HAS_PYTHON_WRAPPER "true")
  endif ()
  configure_file(ArcaneTest.csproj.in ${ARCANE_CSHARP_PROJECT_PATH}/ArcaneTest/ArcaneTest.csproj @ONLY)

  add_custom_command(OUTPUT ${CSOUTPATH}/SimpleHydroCS_axl.cs
    DEPENDS ${CSPATH}/SimpleHydroCS.axl ${ARCANE_AXLSTAR_DEPEND}
    COMMAND ${ARCANE_AXL2CC}
    ARGS -i arcane/tests/. --lang c\# -o ${CSOUTPATH} ${CSPATH}/SimpleHydroCS.axl)

  add_custom_command(OUTPUT ${CSOUTPATH}/PerfectGasEOS_axl.cs
    DEPENDS ${CSPATH}/PerfectGasEOS.axl ${ARCANE_AXLSTAR_DEPEND}
    COMMAND ${ARCANE_AXL2CC}
    ARGS -i arcane/tests/. --lang c\# -o ${CSOUTPATH} ${CSPATH}/PerfectGasEOS.axl)

  add_custom_command(OUTPUT ${CSOUTPATH}/MeshModification_axl.cs
    DEPENDS ${CSPATH}/PerfectGasEOS.axl ${ARCANE_AXLSTAR_DEPEND}
    COMMAND ${ARCANE_AXL2CC}
    ARGS -i arcane/tests/. --lang c\# -o ${CSOUTPATH} ${CSPATH}/MeshModification.axl)

  add_custom_target(arcane_test_cs_generate ALL DEPENDS
    "${CSOUTPATH}/SimpleHydroCS_axl.cs"
    "${CSOUTPATH}/PerfectGasEOS_axl.cs"
    "${CSOUTPATH}/MeshModification_axl.cs"
  )

  arcane_add_global_csharp_target(arcane_test_cs
    BUILD_DIR ${LIBRARY_OUTPUT_PATH}
    ASSEMBLY_NAME ArcaneTest.dll
    PROJECT_PATH ${ARCANE_CSHARP_PROJECT_PATH}/ArcaneTest
    PROJECT_NAME ArcaneTest.csproj
    MSBUILD_ARGS ${ARCANE_MSBUILD_ARGS}
    DEPENDS
    "${CSPATH}/MeshModification.cs"
    "${CSPATH}/DotNetTimeHistoryCurveWriter.cs"
    "${CSPATH}/DotNetCaseFunctionProvider.cs"
    "${CSPATH}/DotNetDataWriter.cs"
    "${CSPATH}/DotNetTestSingleton.cs"
    "${CSPATH}/SimpleHydro.cs"
    "${CSPATH}/PerfectGasEOS.cs"
    "${CSPATH}/Launcher.cs"
    arcane_test_cs_generate
    DOTNET_TARGET_DEPENDS dotnet_wrapper_services dotnet_wrapper_launcher
  )

  arcane_add_global_csharp_target(arcane_test_cs_exe
    BUILD_DIR ${LIBRARY_OUTPUT_PATH}
    ASSEMBLY_NAME ArcaneTestExe.dll
    PROJECT_PATH ${ARCANE_CSHARP_PROJECT_PATH}/ArcaneTestExe
    PROJECT_NAME ArcaneTestExe.csproj
    MSBUILD_ARGS ${ARCANE_MSBUILD_ARGS}
    DOTNET_TARGET_DEPENDS arcane_test_cs
  )

  set(OUTEXE ${LIBRARY_OUTPUT_PATH}/ArcaneTestExe.dll)
  configure_file(ArcaneTestExe.csproj.in ${ARCANE_CSHARP_PROJECT_PATH}/ArcaneTestExe/ArcaneTestExe.csproj @ONLY)

  #add_custom_target(arcane_tests_cs_all ALL DEPENDS ${OUTEXE} ${OUTLIB})
  # So that the target is automatically included in the tests
  add_dependencies(arcane_tests_exec arcane_test_cs_exe)
endif ()

# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------

set(TEST_PATH ${ARCANESRCROOT}/tests)
if (WIN32)
  set(ARCANE_TEST_DRIVER ${ARCANEBUILDROOT}/bin/arcane_test_driver.bat)
  set(ARCANE_CONVERT_MESH_COMMAND ${ARCANEBUILDROOT}/bin/arcane_convert_mesh.bat)
else ()
  set(ARCANE_TEST_DRIVER ${ARCANEBUILDROOT}/bin/arcane_test_driver)
  set(ARCANE_CONVERT_MESH_COMMAND ${ARCANEBUILDROOT}/bin/arcane_convert_mesh)
endif ()
# Save this variable in the cache so that other projects using Arcane can use it.
set(ARCANE_TEST_DRIVER ${ARCANE_TEST_DRIVER} CACHE STRING "Driver for test" FORCE)

# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------

target_link_libraries(arcane_tests_lib PRIVATE arcane_accelerator)
target_link_libraries(arcane_tests_lib PRIVATE arcane_accelerator_core)

# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------

set(ARCANE_TEST_WORKDIR ${CMAKE_BINARY_DIR}/src/arcane/tests)
set(ARCANE_TEST_CASEPATH ${TEST_PATH})
set(ARCANE_TEST_EXECNAME arcane_tests_exec)
set(ARCANE_TEST_DOTNET_ASSEMBLY ${LIBRARY_OUTPUT_PATH}/ArcaneTest.dll)
include(ArcaneTests.cmake)

# ----------------------------------------------------------------------------

function(ARCANE_COPY_MESH orig_mesh_name mesh_name ext)
  execute_process(COMMAND ${CMAKE_COMMAND} -E copy_if_different ${ARCANESRCROOT}/maillages/${orig_mesh_name}.${ext}
    ${ARCANE_TEST_PATH}/${mesh_name}.${ext})
  execute_process(COMMAND ${CMAKE_COMMAND} -E copy_if_different ${ARCANESRCROOT}/maillages/${orig_mesh_name}.vtkfaces.${ext}
    ${ARCANE_TEST_PATH}/${mesh_name}.${ext}faces.${ext})
endfunction()
function(ARCANE_COPY_MESH_DIRECT orig_mesh_name)
  execute_process(COMMAND ${CMAKE_COMMAND} -E copy_if_different ${ARCANESRCROOT}/maillages/${orig_mesh_name}
    ${ARCANE_TEST_PATH}/${orig_mesh_name})
endfunction()

# Function to copy meshes from directories
# which are not in the arcane repositories (for size reasons)
function(ARCANE_COPY_ADDITIONAL_MESH_DIRECT mesh_name)
  if (ARCANE_ADDITIONAL_MESHES_PATH)
    execute_process(COMMAND ${CMAKE_COMMAND} -E copy_if_different ${ARCANE_ADDITIONAL_MESHES_PATH}/${mesh_name}
      ${ARCANE_TEST_PATH}/${mesh_name})
  endif ()
endfunction()
function(ARCANE_COPY_ADDITIONAL_MESH_DIRECTORY mesh_dir_name)
  if (ARCANE_ADDITIONAL_MESHES_PATH)
    execute_process(COMMAND ${CMAKE_COMMAND} -E copy_directory ${ARCANE_ADDITIONAL_MESHES_PATH}/${mesh_dir_name}
      ${ARCANE_TEST_PATH}/${mesh_dir_name})
  endif ()
endfunction()

# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------

# Copy the test meshes
message(STATUS "Copying data for tests")
arcane_copy_mesh(tube5x5x100 sod vtk)
arcane_copy_mesh(tube5x5x100 tube5x5x100 vtk)
arcane_copy_mesh(sphere sphere vtk)
arcane_copy_mesh(plan plan vtk)
arcane_copy_mesh_direct(voronoi.vor)
arcane_copy_mesh_direct(voronoi.format)
arcane_copy_mesh(quadratic3d quadratic3d vtk)
arcane_copy_mesh_direct(elements.vtu)
arcane_copy_mesh_direct(aomd.msh)
arcane_copy_mesh_direct(square_v41.msh)
arcane_copy_mesh_direct(xml_data.xmf)
arcane_copy_mesh_direct(mesh.h5)
arcane_copy_mesh_direct(merge_nodes_2d.vtk)
arcane_copy_mesh_direct(merge_nodes_3d.vtk)
arcane_copy_mesh_direct(mesh1.med)
arcane_copy_mesh_direct(cube_hexa8.med)
arcane_copy_mesh_direct(cube_hexa20.med)
arcane_copy_mesh_direct(circle_cut-poly.med)
arcane_copy_mesh_direct(quadratic3d.msh)
arcane_copy_mesh_direct(tube5x5x100.mli2)
arcane_copy_mesh_direct(tube5x5x100.unf)
arcane_copy_mesh_direct(sphere1.mli2)
arcane_copy_mesh_direct(sphere2.mli2)
arcane_copy_mesh_direct(sod3d-penta6.msh)
arcane_copy_mesh_direct(sod3d-misc.msh)
arcane_copy_mesh_direct(planar_unstructured_quad1.msh)
arcane_copy_mesh_direct(tube2x2x4.vtk)
arcane_copy_mesh_direct(tube2x2x4.vtkfaces.vtk)
arcane_copy_mesh_direct(faultx1_2x1x1.vtk)
arcane_copy_mesh_direct(faultx1_2x1x1.vtkfaces.vtk)
arcane_copy_mesh_direct(cross_a_2x1x1.vtk)
arcane_copy_mesh_direct(cross_a_2x1x1.vtkfaces.vtk)
arcane_copy_mesh_direct(fan_2x1x3.vtk)
arcane_copy_mesh_direct(fan_2x1x3.vtkfaces.vtk)
arcane_copy_mesh_direct(cross_a_2x1x1.vtu)
arcane_copy_mesh_direct(cross_a_2x1x1.vtufaces.vtp)
arcane_copy_mesh_direct(faultx2_8x8x6.vtk)
arcane_copy_mesh_direct(faultx2_2x2x1.vtk)
arcane_copy_mesh_direct(faultx1_2x2x1.vtk)
arcane_copy_mesh_direct(faultx4_3x3x2.vtk)
arcane_copy_mesh_direct(fan_2x1x6.vtk)
arcane_copy_mesh_direct(plancher.msh)
arcane_copy_mesh_direct(plancher.binary.msh)
arcane_copy_mesh_direct(plaque.msh)
arcane_copy_mesh_direct(hex_tetra_pyramics.msh)
arcane_copy_mesh_direct(onesphere.msh)
arcane_copy_mesh_direct(onesphere.order2.msh)
arcane_copy_mesh_direct(periodic_rotation_on_axis.msh)
arcane_copy_mesh_direct(onesphere.binary.msh)
arcane_copy_mesh_direct(mesh_with_loose_items.msh)
arcane_copy_mesh_direct(order2_misc_types.msh)
arcane_copy_mesh_direct(triangles10_v41.msh)
arcane_copy_mesh_direct(cube_polyhedral.med)
arcane_copy_mesh(tied_interface_1 tied_interface_1 vtk)
arcane_copy_mesh(tied_interface_2 tied_interface_2 vtk)
arcane_copy_mesh(tied_interface_2d_1 tied_interface_2d_1 vtk)
arcane_copy_mesh(sphere_na sphere_na vtk)
arcane_copy_mesh(sphere_tied_1 sphere_tied_1 vtk)
arcane_copy_mesh(sphere_tied_2 sphere_tied_2 vtk)
arcane_copy_mesh(tied_interface_2d_1_v4.2 tied_interface_2d_1_v4.2 vtk)
arcane_copy_mesh(sphere_v4.2 sphere_v4.2 vtk)
arcane_copy_mesh(sphere_v4.2_binary sphere_v4.2_binary vtk)
if (Lima_FOUND)
  arcane_copy_additional_mesh_direct(tube2x2x4.unf)
  arcane_copy_additional_mesh_direct(tube3x3x10.unf)
  arcane_copy_additional_mesh_direct(sphere_multi_soudure.unf)
  arcane_copy_additional_mesh_direct(sod_cart_lima.unf)
  #arcane_copy_additional_mesh_direct(soudures_3.mli)
  arcane_copy_additional_mesh_directory(sphere_multi_soudure_cut_4)
  #arcane_copy_additional_mesh_direct(soudures_3_cut_4)
endif ()

# Copy the data directory into the test execution directory
# This is necessary for certain cases such as those performing a restart
# The protection for this test comes from the hydro3_cartesian_small test
file(COPY ${TEST_PATH}/data/test_output_continue_hydro3_cartesian_small
  DESTINATION ${ARCANE_TEST_WORKDIR} USE_SOURCE_PERMISSIONS)
# The protection for this test comes from the hydro3_cartesian_small_4thread test
file(COPY ${TEST_PATH}/data/test_output_continue_hydro3_cartesian_small_4shm
  DESTINATION ${ARCANE_TEST_WORKDIR} USE_SOURCE_PERMISSIONS)

# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------

macro(arcane_add_accelerator_test_all_policies TEST_NAME CASE_FILE)
  arcane_add_test_sequential(${TEST_NAME} ${CASE_FILE} ${ARGN})
  arcane_add_test_sequential_task(${TEST_NAME} ${CASE_FILE} 4 ${ARGN})
  arcane_add_accelerator_test_sequential(${TEST_NAME} ${CASE_FILE} ${ARGN})
endmacro()

include(tests.cmake)
include(how_to_test/tests.cmake)
include(accelerator/tests.cmake)
include(cartesianmesh/tests.cmake)
include(geometry/tests.cmake)
include(material/tests.cmake)

# ----------------------------------------------------------------------------
# Local Variables:
# tab-width: 2
# indent-tabs-mode: nil
# coding: utf-8-with-signature
# End:
