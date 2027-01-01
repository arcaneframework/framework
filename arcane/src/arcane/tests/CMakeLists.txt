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
arcane_copy_mesh_direct(animal_polygons.med)
arcane_copy_mesh_direct(animals_2D.med)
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

# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------

message(STATUS "ADD AUTOMATED TESTS")
arcane_add_test_sequential(utils1 testUtils-1.arc)
arcane_add_test_sequential(stacktrace_default1 testStackTrace-1.arc)
arcane_add_test_sequential(stacktrace_backwardcpp1 testStackTrace-1.arc -We,ARCANE_USE_BACKWARDCPP,1)
arcane_add_test_sequential(stacktrace_backwardcpp2 testStackTrace-1.arc -We,ARCANE_USE_BACKWARDCPP,1 -We,ARCANE_CALLSTACK_VERBOSE,4)
arcane_add_test_sequential(itemtypes1 testItemTypes-1.arc)
arcane_add_test_sequential(json1 testJSON-1.arc)
arcane_add_test_sequential(xml1 testXml-1.arc -We,ARCANE_XML_PATH,${ARCANE_ARC_PATH})
arcane_add_test_sequential(random1 testRandom-1.arc)
arcane_add_test_sequential(simd1 testSimd-1.arc -We,ARCANE_CHECK_SIMDPADDING,2)
arcane_add_test_sequential(singleton1 testSingletonService-1.arc)
arcane_add_test_sequential(array1 testArcane-1.arc)
arcane_add_test_sequential(configuration1 testConfiguration-1.arc)
arcane_add_test_sequential(properties1 testProperties-1.arc)
arcane_add_test_sequential(itemvector1 testItemVector-1.arc)
arcane_add_test_sequential(variable testVariable-1.arc)
if (LZ4_FOUND)
  arcane_add_test_sequential(variable_lz4 testVariable-1-lz4.arc)
endif ()
if (zstd_FOUND)
  arcane_add_test_sequential(variable_zstd testVariable-1-zstd.arc)
endif ()

arcane_add_test_sequential(mdvariable testMDVariable-1.arc)

arcane_add_test_sequential(variablesimd testVariableSimd-1.arc)
arcane_add_test_sequential(partial-variable-seq testPartialVariable-seq.arc)
if (PARTITIONER_FOUND)
  arcane_add_test_parallel(partial-variable testPartialVariable.arc 4)
endif ()
arcane_add_test_sequential(caseoptions testCaseOptions-1.arc)
arcane_add_test_sequential(caseoptions_specificentrypoint testCaseOptions-specific-entry-point.arc
  "-We,ARCANE_CALL_SPECIFIC_ENTRY_POINT,CaseOptionLoop2")

set(APPEND OPTIONAL_ARGS_TEST_COMMAND_LINE_REPLACE)
if (HDF5_FOUND)
  list(APPEND OPTIONAL_ARGS_TEST_COMMAND_LINE_REPLACE "-A,//case-options-tester/post-processor1[3]/@name=VtkHdfV2PostProcessor")
endif ()
arcane_add_test_sequential(caseoptions_commandlinereplace testCaseOptions-commandLineReplace.arc
  "-We,ARCANE_CALL_SPECIFIC_ENTRY_POINT,CaseOptionLoop2"
  "-We,ARCANE_REPLACE_SYMBOLS_IN_DATASET,1"
  "-A,TestId=1"
  "-A,SimpleRealUnit2=0.0"
  "-A,//case-options-tester/simple-real[]=3.0"
  "-A,//case-options-tester/simple-real-unit=4.2"
  "-A,SimpleRealUnit2=0.0"
  "-A,//case-options-tester/simple-realarray-unit=\"2.2 2.3 0.1 3.5\""
  "-A,//case-options-tester/simple-real2=\"3.5 7.2\""
  "-A,SimpleReal3=\"1.2 4.7 7.9\""
  "-A,//case-options-tester/simple-real2x2=\"3.1 3.0 2.9 2.7\""
  "-A,//case-options-tester/simple-real3x3=\"3.3 3.2 2.1 1.1 0.3 0.5 7.2 7.1 4.0\""
  "-A,//case-options-tester/simple-integer=4"
  "-A,//case-options-tester/simple-int32=-23"
  "-A,//case-options-tester/simple-int64=454653457457455474"
  "-A,//case-options-tester/simple-bool=true"
  "-A,//case-options-tester/simple-string=toto"
  "-A,SimpleStringMultiple=toto2"
  "-A,//case-options-tester/simple-string-multiple[3]=toto3"
  "-A,//case-options-tester/simple-string-multiple[4]=\"\""
  "-A,//case-options-tester/simple-real-array=\"3.0 4.1 5.6\""
  "-A,//case-options-tester/simple-real-array-multi[2]=\"4.0 1.1 7.3\""
  "-A,//case-options-tester/simple-integer-array=\"4 5 6 7\""
  "-A,//case-options-tester/simple-int32-array=\"-23 32 -32\""
  "-A,//case-options-tester/simple-int64-array=\"454653457457455474 -453463634634634634\""
  "-A,//case-options-tester/simple-bool-array=\"true false false true\""
  "-A,//case-options-tester/simple-string-array=\"toto titi tata tutu tete\""
  "-A,//case-options-tester/simple-enum=enum1"
  "-A,PostProcessor1FrName=Ensight7PostProcessor"
  "-A,//case-options-tester/post-processor1/fileset-size=1"
  "-A,//case-options-tester/post-processor1[1]/binary-file=false"
  "-A,//case-options-tester/post-processor1[4]/@name=UCDPostProcessor"
  "-A,//case-options-tester/post-processor2[2]/@mesh-name=Mesh1"
  "-A,//case-options-tester/complex1/simple-real-2=3"
  "-A,//case-options-tester/complex1/simple-real-2-multi[2]=2.3"
  ${OPTIONAL_ARGS_TEST_COMMAND_LINE_REPLACE}
)

arcane_add_test_sequential(caseoptions_commandlinereplace_fail1 testCaseOptions-specific-entry-point.arc
  "-We,ARCANE_CALL_SPECIFIC_ENTRY_POINT,CaseOptionLoop2"
  "-We,ARCANE_REPLACE_SYMBOLS_IN_DATASET,1"
  "-A,//case-options-tester/[1]=3.0"
)
set_property(TEST caseoptions_commandlinereplace_fail1 PROPERTY WILL_FAIL true)

arcane_add_test_sequential(caseoptions_commandlinereplace_fail2 testCaseOptions-specific-entry-point.arc
  "-We,ARCANE_CALL_SPECIFIC_ENTRY_POINT,CaseOptionLoop2"
  "-We,ARCANE_REPLACE_SYMBOLS_IN_DATASET,1"
  "-A,//case-options-tester/simple-real[aa]=3.0"
)
set_property(TEST caseoptions_commandlinereplace_fail2 PROPERTY WILL_FAIL true)

arcane_add_test_sequential(caseoptions_commandlinereplace_fail3 testCaseOptions-specific-entry-point.arc
  "-We,ARCANE_CALL_SPECIFIC_ENTRY_POINT,CaseOptionLoop2"
  "-We,ARCANE_REPLACE_SYMBOLS_IN_DATASET,1"
  "-A,//case-options-tester/simple-real[1]/=3.0"
)
set_property(TEST caseoptions_commandlinereplace_fail3 PROPERTY WILL_FAIL true)

arcane_add_test_sequential(caseoptions_commandlinereplace_fail4 testCaseOptions-specific-entry-point.arc
  "-We,ARCANE_CALL_SPECIFIC_ENTRY_POINT,CaseOptionLoop2"
  "-We,ARCANE_REPLACE_SYMBOLS_IN_DATASET,1"
  "-A,//case-options-tester/simple-real-array-multi[6]=\"3.0 4.0\""
)
set_property(TEST caseoptions_commandlinereplace_fail4 PROPERTY WILL_FAIL true)

arcane_add_test_sequential(caseoptions_commandlinereplace_fail5 testCaseOptions-specific-entry-point.arc
  "-We,ARCANE_CALL_SPECIFIC_ENTRY_POINT,CaseOptionLoop2"
  "-We,ARCANE_REPLACE_SYMBOLS_IN_DATASET,1"
  "-A,//case-options-tester/simple-integer=aaa"
)
set_property(TEST caseoptions_commandlinereplace_fail5 PROPERTY WILL_FAIL true)

arcane_add_test_sequential(caseoptions_commandlinereplace_fail6 testCaseOptions-specific-entry-point.arc
  "-We,ARCANE_CALL_SPECIFIC_ENTRY_POINT,CaseOptionLoop2"
  "-We,ARCANE_REPLACE_SYMBOLS_IN_DATASET,1"
  "-A,//case-options-tester/post-processor1-fr[20]/@name=UCDPostProcessor"
)
set_property(TEST caseoptions_commandlinereplace_fail6 PROPERTY WILL_FAIL true)

arcane_add_test_sequential(caseoptions_commandlinereplace_fail7 testCaseOptions-specific-entry-point.arc
  "-We,ARCANE_CALL_SPECIFIC_ENTRY_POINT,CaseOptionLoop2"
  "-We,ARCANE_REPLACE_SYMBOLS_IN_DATASET,1"
  "-A,//case-options-tester/post-processor1-fr/binary-file-=false"
)
set_property(TEST caseoptions_commandlinereplace_fail7 PROPERTY WILL_FAIL true)

arcane_add_test_sequential(caseoptions_commandlinereplace_fail8 testCaseOptions-specific-entry-point.arc
  "-We,ARCANE_CALL_SPECIFIC_ENTRY_POINT,CaseOptionLoop2"
  "-We,ARCANE_REPLACE_SYMBOLS_IN_DATASET,1"
  "-A,//case-options-tester/post-processor1-fr/binary-file:=false"
)
set_property(TEST caseoptions_commandlinereplace_fail8 PROPERTY WILL_FAIL true)

arcane_add_test_sequential(caseoptions_commandlinereplace_fail9 testCaseOptions-specific-entry-point.arc
  "-We,ARCANE_CALL_SPECIFIC_ENTRY_POINT,CaseOptionLoop2"
  "-We,ARCANE_REPLACE_SYMBOLS_IN_DATASET,1"
  "-A,//case-options-tester/complex2[2]/complex3/extended-real-int-c3[9]=enum1"
)
set_property(TEST caseoptions_commandlinereplace_fail9 PROPERTY WILL_FAIL true)

#arcane_add_test_sequential(caseoptions_commandlinereplace_fail99 testCaseOptions-specific-entry-point.arc
#    "-We,ARCANE_CALL_SPECIFIC_ENTRY_POINT,CaseOptionLoop2"
#    "-We,ARCANE_REPLACE_SYMBOLS_IN_DATASET,1"
#    "-A,//case-options-tester/simple-real[=3.0"
#)
#set_property(TEST caseoptions_commandlinereplace_fail99 PROPERTY WILL_FAIL true)


if (UDUNITS_FOUND)
  arcane_add_test_sequential(caseoptions_unit testCaseOptions-2.arc)
endif ()
arcane_add_test_sequential(caseoptions_opt testCaseOptions-3.arc)
arcane_add_test_sequential(caseoptions_default testCaseOptions-4.arc)
arcane_add_test_sequential(caseoptions_category testCaseOptions-5.arc -We,ARCANE_DEFAULT_CATEGORY,X1)
arcane_add_test_sequential(caseoptions_multiplemesh testCaseOptions-multiple-mesh.arc -We,ARCANE_DEFAULT_CATEGORY,X3)
arcane_add_test_sequential(caseoptions_multiplemesh_legacy testCaseOptions-multiple-mesh-legacy.arc -We,ARCANE_DEFAULT_CATEGORY,X3)
arcane_add_test_sequential(casefunction1 testCaseFunction-1.arc)
# Set to true to test Redis, but the server must be running
# (you can test this with the command 'redis-cli PING')
set(ARCANE_ENABLE_REDIS_TEST FALSE)
if (hiredis_FOUND AND ARCANE_ENABLE_REDIS_TEST)
  # For this test, we also need a Redis database to be accessible
  # Since there is no simple way to know this, this test is not active
  # by default.
  arcane_add_test_sequential(redis1 testRedis-1.arc)
endif ()

arcane_add_test(timehistory testTimeHistory-1.arc)

add_test(
  NAME direct_exec1
  COMMAND ${ARCANE_TEST_DRIVER} launch -D "TestRunDirect1"
  WORKING_DIRECTORY ${ARCANE_TEST_WORKDIR}
)
# Test specifying the dataset with the 'CaseDatasetFileName' parameter.
add_test(
  NAME direct_exec1_case_arg
  COMMAND ${ARCANE_TEST_DRIVER} launch "-A,CaseDatasetFileName=${ARCANE_TEST_CASEPATH}/testRunDirect-1.arc" -D TestRunDirectCartesian
  WORKING_DIRECTORY ${ARCANE_TEST_WORKDIR}
)
arcane_add_test_sequential(direct_exec_cartesian_sequential testRunDirect-1.arc -D TestRunDirectCartesianSequential)
arcane_add_test(direct_exec_hello_world testRunDirect-1.arc -D TestRunDirectHelloWorld)
arcane_add_test(direct_exec_cartesian testRunDirect-1.arc -D TestRunDirectCartesian)

add_test(dump_all_internal ${ARCANE_TEST_DRIVER} launch -We,STDENV_CODE_NAME,Arcane -arcane_opt arcane_all_internal)
add_test(dump_internal ${ARCANE_TEST_DRIVER} launch -We,STDENV_CODE_NAME,Arcane -A,MessagePassingService=Sequential -arcane_opt arcane_internal)
add_test(dump_database ${ARCANE_TEST_DRIVER} launch -We,STDENV_CODE_NAME,Arcane -arcane_opt arcane_database)

# ----------------------------------------------------------------------------

arcane_add_test_sequential(standalone_subdomain1 dummy.arc "-A,StandaloneSubDomainMethod=Test1")
arcane_add_test_sequential(standalone_subdomain2 dummy.arc "-A,StandaloneSubDomainMethod=Test2")
arcane_add_test_sequential(standalone_subdomain3 dummy.arc "-A,StandaloneSubDomainMethod=Test3")
arcane_add_test_sequential(standalone_subdomain4 dummy.arc "-A,StandaloneSubDomainMethod=Test4")
arcane_add_test_parallel(standalone_subdomain2 dummy.arc 4 "-A,StandaloneSubDomainMethod=Test2")
arcane_add_test_parallel(standalone_subdomain2_legacy_partition_init dummy.arc 4 "-A,StandaloneSubDomainMethod=Test2" "-We,ARCANE_USE_LEGACY_INIT_LOADBALANCEMNG,1")

arcane_add_accelerator_test_all_policies(standalone_subdomain_accelerator dummy.arc 4 "-A,StandaloneSubDomainMethod=Test2")


# ----------------------------------------------------------------------------

# Macro to test message_passing
macro(add_test_message_passing test_name)
  set(_OPTS -We,MESSAGE_PASSING_TEST,${test_name} -We,ARCCORE_ALLOW_NULL_RANK_FOR_MPI_ANY_SOURCE,1 -arcane_opt direct_test ParallelMngTest null)
  set(_TEST_NAME parallelmng_${test_name})

  arcane_add_test_direct(NAME ${_TEST_NAME}_seq
    COMMAND ${ARCANE_TEST_DRIVER} launch ${_OPTS}
    WORKING_DIRECTORY ${ARCANE_TEST_WORKDIR})

  if (TARGET arcane_mpi)
    arcane_add_test_direct(NAME ${_TEST_NAME}_4proc
      COMMAND ${ARCANE_TEST_DRIVER} launch -n 4 ${_OPTS}
      WORKING_DIRECTORY ${ARCANE_TEST_WORKDIR})
    set_tests_properties(${_TEST_NAME}_4proc PROPERTIES PROCESSORS 4)
  endif ()

  arcane_add_test_direct(NAME ${_TEST_NAME}_4thread
    COMMAND ${ARCANE_TEST_DRIVER} launch -T 4 ${_OPTS}
    WORKING_DIRECTORY ${ARCANE_TEST_WORKDIR})
  set_tests_properties(${_TEST_NAME}_4thread PROPERTIES PROCESSORS 4)

  arcane_add_test_message_passing_hybrid(${_TEST_NAME} NB_MPI 3 NB_SHM 4 ARGS ${_OPTS})
endmacro()

add_test_message_passing(serialize)
add_test_message_passing(serialize_message_list)
add_test_message_passing(serializer_with_message_info)
add_test_message_passing(datatype)
add_test_message_passing(barrier)
add_test_message_passing(named_barrier)
add_test_message_passing(process_messages)
add_test_message_passing(send_receive_nb3)
add_test_message_passing(reduce2)
add_test_message_passing(topology)
add_test_message_passing(broadcast_serializer)
add_test_message_passing(machine_window)
add_test_message_passing(all)
add_test_message_passing(sub_all)

# For the test conversion, run the tests in hybrid mode but with only 4 cores
arcane_add_test_message_passing_hybrid(parallelmng_all NB_MPI 2 NB_SHM 2 ARGS -We,MESSAGE_PASSING_TEST,all -arcane_opt direct_test ParallelMngTest null)
arcane_add_test_message_passing_hybrid(parallelmng_sub_all NB_MPI 2 NB_SHM 2 ARGS -We,MESSAGE_PASSING_TEST,all -arcane_opt direct_test ParallelMngTest null)

# ----------------------------------------------------------------------------

arcane_add_test_parallel(parallel testParallel-1.arc 4)
arcane_add_accelerator_test_parallel(parallel testParallel-1.arc 4)
arcane_add_test_parallel(parallel2 testParallel-2.arc 4)
arcane_add_accelerator_test_parallel(parallel2 testParallel-2.arc 4)
arcane_add_test_parallel(parallel2_synchronize testParallel-synchronize1.arc 4)
arcane_add_test_parallel_thread(parallel2_synchronize testParallel-synchronize1.arc 4)
arcane_add_test_parallel(parallel2_synchronize_compare testParallel-synchronize1.arc 4 -We,ARCANE_AUTO_COMPARE_SYNCHRONIZE,3)
arcane_add_test_parallel(parallel2_synchronize_legacymulti testParallel-synchronize1.arc 4 -We,ARCANE_USE_LEGACY_MULTISYNCHRONIZE,1)
arcane_add_test_parallel(parallel2_synchronize_v1 testParallel-synchronize1.arc 4 -We,ARCANE_SYNCHRONIZE_VERSION,1)
arcane_add_test_parallel(parallel2_synchronize_v2 testParallel-synchronize1.arc 4 -We,ARCANE_SYNCHRONIZE_VERSION,2)
arcane_add_test_parallel(parallel2_synchronize_v3 testParallel-synchronize1.arc 4 -We,ARCANE_SYNCHRONIZE_VERSION,3 -We,ARCANE_CHECK_SYNCHRONIZE_COHERENCE,1)
arcane_add_test_parallel(parallel2_synchronize_v4 testParallel-synchronize1.arc 4 -We,ARCANE_SYNCHRONIZE_VERSION,4 -We,ARCANE_SYNCHRONIZE_NB_SEQUENCE,3)
arcane_add_test_parallel(parallel2_synchronize_v4_b1024 testParallel-synchronize1.arc 4 -We,ARCANE_SYNCHRONIZE_VERSION,4 -We,ARCANE_SYNCHRONIZE_BLOCK_SIZE,1024)
arcane_add_test_parallel(parallel2_synchronize testParallel-synchronize2.arc 8)
arcane_add_test_parallel(parallel2_synchronize_v1 testParallel-synchronize2.arc 8 -We,ARCANE_SYNCHRONIZE_VERSION,1)
arcane_add_test_parallel(parallel2_synchronize_v2 testParallel-synchronize2.arc 8 -We,ARCANE_SYNCHRONIZE_VERSION,2)
arcane_add_test_parallel(parallel2_synchronize_v3 testParallel-synchronize2.arc 8 -We,ARCANE_SYNCHRONIZE_VERSION,3)
arcane_add_test_parallel(parallel2_synchronize_v4 testParallel-synchronize2.arc 8 -We,ARCANE_SYNCHRONIZE_VERSION,4 -We,ARCANE_SYNCHRONIZE_NB_SEQUENCE,5)
arcane_add_test_parallel(parallel2_synchronize_v4_b1024 testParallel-synchronize2.arc 8 -We,ARCANE_SYNCHRONIZE_VERSION,4 -We,ARCANE_SYNCHRONIZE_BLOCK_SIZE,1024)
if (ARCANE_HAS_MPI_NEIGHBOR)
  arcane_add_test_parallel(parallel2_synchronize_v5 testParallel-synchronize1.arc 4 -We,ARCANE_SYNCHRONIZE_VERSION,5)
  arcane_add_test_parallel(parallel2_synchronize_v5 testParallel-synchronize2.arc 8 -We,ARCANE_SYNCHRONIZE_VERSION,5)
endif ()
arcane_add_test_parallel(parallel2_mpiprof_json testParallel-2.arc 4 -We,ARCANE_MESSAGE_PASSING_PROFILING,JSON)
if (Otf2_FOUND)
  arcane_add_test_parallel(parallel2_mpiprof_otf2 testParallel-2.arc 4 -We,ARCANE_MESSAGE_PASSING_PROFILING,OTF2)
endif ()
arcane_add_test_parallel(parallel2_2pe_rep3 testParallel-2.arc 6 -R 3)
arcane_add_test_parallel_thread(parallel2_thread testParallel-2.arc 4)
arcane_add_test_parallel(cell-submesh testSubMesh.arc 1)
arcane_add_test_parallel(cell-submesh testSubMesh.arc 12)
arcane_add_test_parallel(face-submesh testSubMesh2.arc 1)
arcane_add_test_parallel(face-submesh testSubMesh2.arc 12)

# The following test only works in hybrid mode if the
# default partitioner is ParMetis
if (ARCANE_DEFAULT_PARTITIONER_IS_METIS)
  arcane_add_test_parallel_all(face-submesh_2d testSubMesh2-2D.arc 2 2)
else ()
  arcane_add_test(face-submesh_2d testSubMesh2-2D.arc)
  arcane_add_test_parallel(face-submesh_2d testSubMesh2-2D.arc 2 2)
endif ()

arcane_add_test_parallel(meshcriterialoadbalancemng_meshpartitionertester1 testMeshCriteriaLoadBalanceMng-MeshPartitionerTester-1.arc 8 -m 10)
arcane_add_test_parallel(meshcriterialoadbalancemng_meshpartitionertester_4_1 testMeshCriteriaLoadBalanceMng-MeshPartitionerTester-4-1.arc 4 -m 10)

if (PARTITIONER_FOUND)
  arcane_add_test_parallel(loadbalance testLoadBalance-1.arc 4)
  arcane_add_test_parallel_thread(loadbalance testParticle.arc 4)
  arcane_add_test_parallel(loadbalance_rep3 testLoadBalance-1.arc 12 -R 3)
  arcane_add_test_parallel(loadbalance_collective testLoadBalance-1.arc 4 -We,ARCANE_MESH_EXCHANGE_USE_COLLECTIVE,1 -We,ARCANE_PRINT_CPUAFFINITY,1)

  arcane_add_test_parallel(meshcriterialoadbalancemng_defaultpartitioner1 testMeshCriteriaLoadBalanceMng-DefaultPartitioner-1.arc 8 -m 10)
  arcane_add_test_parallel(meshcriterialoadbalancemng_defaultpartitioner_4_1 testMeshCriteriaLoadBalanceMng-DefaultPartitioner-4-1.arc 4 -m 10)
  arcane_add_test_parallel(meshcriterialoadbalancemng_defaultpartitioner_meshpartitionertester1 testMeshCriteriaLoadBalanceMng-DefaultPartitioner-MeshPartitionerTester-1.arc 8 -m 10)
  arcane_add_test_parallel(meshcriterialoadbalancemng_defaultpartitioner_meshpartitionertester_4_1 testMeshCriteriaLoadBalanceMng-DefaultPartitioner-MeshPartitionerTester-4-1.arc 4 -m 10)

  if (Parmetis_FOUND)
    arcane_add_test_parallel(meshcriterialoadbalancemng_metis1 testMeshCriteriaLoadBalanceMng-Metis-1.arc 8 -m 10)
    arcane_add_test_parallel(meshcriterialoadbalancemng_metis_4_1 testMeshCriteriaLoadBalanceMng-Metis-4-1.arc 4 -m 10)
    if (PTScotch_FOUND)
      arcane_add_test_parallel(meshcriterialoadbalancemng_metis_ptscotch1 testMeshCriteriaLoadBalanceMng-Metis-PTScotch-1.arc 8 -m 10)
      arcane_add_test_parallel(meshcriterialoadbalancemng_metis_ptscotch_4_1 testMeshCriteriaLoadBalanceMng-Metis-PTScotch-4-1.arc 4 -m 10)
      arcane_add_test_parallel(meshcriterialoadbalancemng_metis_ptscotch2 testMeshCriteriaLoadBalanceMng-Metis-PTScotch-2.arc 8 -m 10)
      arcane_add_test_parallel(meshcriterialoadbalancemng_metis_ptscotch_4_2 testMeshCriteriaLoadBalanceMng-Metis-PTScotch-4-2.arc 4 -m 10)
    endif ()
    if (Zoltan_FOUND)
      arcane_add_test_parallel(meshcriterialoadbalancemng_metis_zoltan1 testMeshCriteriaLoadBalanceMng-Metis-Zoltan-1.arc 8 -m 10)
      arcane_add_test_parallel(meshcriterialoadbalancemng_metis_zoltan_4_1 testMeshCriteriaLoadBalanceMng-Metis-Zoltan-4-1.arc 4 -m 10)
      arcane_add_test_parallel(meshcriterialoadbalancemng_metis_zoltan2 testMeshCriteriaLoadBalanceMng-Metis-Zoltan-2.arc 8 -m 10)
      arcane_add_test_parallel(meshcriterialoadbalancemng_metis_zoltan_4_2 testMeshCriteriaLoadBalanceMng-Metis-Zoltan-4-2.arc 4 -m 10)
    endif ()
  endif ()

  if (PTScotch_FOUND)
    arcane_add_test_parallel(meshcriterialoadbalancemng_ptscotch1 testMeshCriteriaLoadBalanceMng-PTScotch-1.arc 8 -m 10)
    arcane_add_test_parallel(meshcriterialoadbalancemng_ptscotch_4_1 testMeshCriteriaLoadBalanceMng-PTScotch-4-1.arc 4 -m 10)
    if (Zoltan_FOUND)
      arcane_add_test_parallel(meshcriterialoadbalancemng_ptscotch_zoltan1 testMeshCriteriaLoadBalanceMng-PTScotch-Zoltan-1.arc 8 -m 10)
      arcane_add_test_parallel(meshcriterialoadbalancemng_ptscotch_zoltan_4_1 testMeshCriteriaLoadBalanceMng-PTScotch-Zoltan-4-1.arc 4 -m 10)
      arcane_add_test_parallel(meshcriterialoadbalancemng_ptscotch_zoltan2 testMeshCriteriaLoadBalanceMng-PTScotch-Zoltan-2.arc 8 -m 10)
      arcane_add_test_parallel(meshcriterialoadbalancemng_ptscotch_zoltan_4_2 testMeshCriteriaLoadBalanceMng-PTScotch-Zoltan-4-2.arc 4 -m 10)
    endif ()
  endif ()

  if (Zoltan_FOUND)
    arcane_add_test_parallel(meshcriterialoadbalancemng_zoltan1 testMeshCriteriaLoadBalanceMng-Zoltan-1.arc 8 -m 10)
    arcane_add_test_parallel(meshcriterialoadbalancemng_zoltan_4_1 testMeshCriteriaLoadBalanceMng-Zoltan-4-1.arc 4 -m 10)
  endif ()
endif ()

arcane_add_test_parallel_all(particle testParticle.arc 3 4)
arcane_add_test_parallel_all(particle_nonblocking testParticleNonBlocking.arc 3 4)
arcane_add_test_sequential(particle_async testParticleAsync.arc)
arcane_add_test_parallel(particle_async testParticleAsync.arc 4)
arcane_add_test_sequential(voronoi testVoronoi.arc -We,ARCANE_ITEM_TYPE_FILE,voronoi.format)
arcane_add_test_parallel(voronoi testVoronoi.arc 4 -We,ARCANE_ITEM_TYPE_FILE,voronoi.format)
arcane_add_test(mesh testMesh-1.arc -We,ARCANE_DEBUG_VARIABLESYNCHRONIZERCOMPUTELIST,1)
arcane_add_test_parallel_all(mesh_service testMeshService-1.arc 3 4)
arcane_add_test(mesh_2d testMesh-3.arc)
arcane_add_test_sequential(mesh_1d testMesh-4.arc)
arcane_add_test(multiple_mesh testMultipleMesh-1.arc -We,ARCANE_DUMP_VARIABLE_SYNCHRONIZER_TOPOLOGY,1)
arcane_add_test_sequential(dof testDoF.arc)
arcane_add_test_parallel(dof testDoF.arc 3)
arcane_add_test_sequential(dofnode testDoFNode.arc)
arcane_add_test_parallel(dofnode testDoFNode.arc 4)
arcane_add_test_sequential(graphdof_onecell testGraph-OneCell.arc -We,ARCANE_GRAPH_CONNECTIVITY_POLICY,1)
arcane_add_test_sequential(graphdof_twocells testGraph-TwoCells.arc -We,ARCANE_GRAPH_CONNECTIVITY_POLICY,1)
arcane_add_test_parallel(graphdof_fourcells testGraph-TwoCells2P.arc 2 -We,ARCANE_GRAPH_CONNECTIVITY_POLICY,1)
arcane_add_test_parallel(graphdof_fourcells testGraph-FourCells.arc 4 -We,ARCANE_GRAPH_CONNECTIVITY_POLICY,1)
arcane_add_test_sequential(inout testInOut.arc)
arcane_add_test_sequential(mesh_merge_nodes_2d testMeshMergeNodes-2D.arc)
arcane_add_test_sequential(mesh_merge_nodes_3d testMeshMergeNodes-3D.arc)
arcane_add_test_sequential(mesh_merge_boundaries testMeshMergeBoundaries-1.arc)
arcane_add_test_parallel(mesh_merge_boundaries testMeshMergeBoundaries-1.arc 4)
arcane_add_test_sequential(mesh_merge_boundaries2 testMeshMergeBoundaries-2.arc)
arcane_add_test_parallel(mesh_merge_boundaries2 testMeshMergeBoundaries-2.arc 4)
arcane_add_test_sequential(directed_graph testDirectedGraph.arc)
arcane_add_test_parallel(directed_graph testDirectedGraph.arc 3)
arcane_add_test_sequential(mesh_deallocate testMeshDeallocate.arc)
arcane_add_test_parallel(mesh_deallocate testMeshDeallocate.arc 4)
if (ARCANE_DEFAULT_PARTITIONER_IS_METIS)
  arcane_add_test_parallel_thread(mesh_deallocate testMeshDeallocate.arc 4)
endif ()
if (PARTITIONER_FOUND)
  arcane_add_test_parallel(anyitem testAnyItem.arc 4)
  # For now, remove the merge test because it doesn't work in parallel
  # (This would require adding constraints to the partitioning)
  #  arcane_add_test_parallel(mesh_merge_nodes_2d testMeshMergeNodes-2D.arc 4)
endif ()

arcane_add_test_sequential(mesh_modification-1D testMeshModificationTester-1D.arc)
arcane_add_test_sequential(mesh_modification-3D testMeshModificationTester-3D.arc)
arcane_add_test(mesh2 testMesh-2.arc "-We,ARCANE_METIS_INPUT_OUTPUT_DIGEST,1" "-We,ARCANE_METIS_DUMP_GRAPH,1")
if (Parmetis_FOUND)
  arcane_add_test_parallel_thread(mesh2_face_unique_id_v5 testMesh-2-face-unique-id-v5.arc 4)
endif ()
arcane_add_test(mesh2_generate_edge_face_uid testMesh-2-generate-edge-face-uid.arc "-We,ARCANE_DISTRIBUTED_FACE_NUMBERING,1")
arcane_add_test(mesh2_non_manifold testMesh-2-non-manifold.arc)
arcane_add_test(mesh2_non_manifold_use_rank testMesh-2-non-manifold.arc "-We,ARCANE_ITEMS_OWNER_BUILDER_USE_RANK,1")
arcane_add_test(mesh2_non_manifold_write_msh testMesh-2-non-manifold-write-msh.arc)
#arcane_add_test(mesh2_order2_misc_types testMesh-2-order2-misc-types.arc)
arcane_add_test(mesh2_order2_non_manifold testMesh-2-order2-non-manifold.arc)
if (ARCANE_DEFAULT_PARTITIONER_IS_METIS)
  arcane_add_test_parallel_thread(mesh2_non_manifold testMesh-2-non-manifold.arc 4)
endif ()
arcane_add_test(mesh2_triangles10 testMesh-2-triangles10.arc)
arcane_add_test(mesh2_generate_edge_face_uid_env testMesh-2-env-generate-edge-face-uid.arc "-We,ARCANE_GENERATE_UNIQUE_ID_FROM_NODES,1" "-We,ARCANE_EDGE_UNIQUE_ID_BUILDER_VERSION,0")
arcane_add_test_sequential(mesh2_sort_faces testMesh-2-sorted-faces.arc)
arcane_add_test(mesh2_compute_owners_direct testMesh-2-compute-owners-direct.arc)
arcane_add_test(mesh2_compute_owners_direct_non_manifold testMesh-2-compute-owners-direct-non-manifold.arc)
arcane_add_test_sequential(mesh2_init_nan testMesh-2.arc "-We,ARCANE_DATA_INIT_POLICY,NAN")
arcane_add_test_sequential(mesh2_init_default testMesh-2.arc "-We,ARCANE_DATA_INIT_POLICY,DEFAULT" "-We,ARCANE_ITEMFAMILY_SHRINK_AFTER_ALLOCATE,1")
arcane_add_test_sequential(mesh2_init_nan_and_default testMesh-2.arc "-We,ARCANE_DATA_INIT_POLICY,NAN_AND_DEFAULT")
arcane_add_test_sequential(mesh2_small testMesh-2-small-vtk.arc)
arcane_add_test_parallel(mesh2_5ghost testMesh-2-5ghost.arc 4)
arcane_add_test_sequential(matvec testMatVec-1.arc)
#arcane_add_test_sequential(amr2 testAMR-2.arc)
arcane_add_test(amr1_2d testAMR-2D-1.arc)
if (HDF5_FOUND)
  arcane_add_test(checkpoint testCheckpoint-1.arc -c 3 -m 5)
  arcane_add_test_parallel_thread(checkpoint testCheckpoint-1.arc 4 -c 3 -m 5)
  arcane_add_test_parallel_mpithread(checkpoint testCheckpoint-1.arc 2 2 -c 3 -m 5)
  arcane_add_test(checkpoint_hdf5_g1 testCheckpoint-2.arc -c 3 -m 5)
  arcane_add_test(checkpoint_hdf5_g2 testCheckpoint-4.arc -c 3 -m 5)
  arcane_add_test(checkpoint_hdf5_g4 testCheckpoint-5.arc -c 3 -m 5)
endif ()
if (${VTK_PACKAGE_PREFIX}IOXML_FOUND)
  arcane_add_test_sequential(vtk_vtu testMesh-format_vtu.arc)
  if (${VTK_PACKAGE_PREFIX}IOLegacy_FOUND AND Neo_FOUND)
    arcane_add_test(polyhedral_vtk1 testMeshPolyhedral-1.arc)
    arcane_add_test(polyhedral_vtk2 testMeshPolyhedral-2.arc)
    arcane_add_test(polyhedral_vtk3 testMeshPolyhedral-3.arc)
    arcane_add_test(polyhedral_vtk4 testMeshPolyhedral-4.arc)
    arcane_add_test(polyhedral_light_test1_vtk testMeshPolyhedral-light-1.arc)
    arcane_add_test(polyhedral_light_test2_vtk testMeshPolyhedral-light-2.arc)
    arcane_add_test(polyhedral_with_dofs testMeshPolyhedralWithDoFs.arc)
    arcane_add_test_parallel(polyhedral_exchange_item1 testExchangeItem-polyhedral-1.arc 3)
    arcane_add_test_parallel(polyhedral_exchange_item2 testExchangeItem-polyhedral-2.arc 3)
    arcane_add_test_parallel(polyhedral_light_test1_vtk testMeshPolyhedral-light-1.arc 3)
    arcane_add_test_parallel(polyhedral_light_test2_vtk testMeshPolyhedral-light-2.arc 3)
    if (HDF5_FOUND)
      arcane_add_test_sequential(polyhedral_light_test1_vtkhdfv2 testMeshPolyhedral-light-1-vtkhdfv2.arc)
      # GG: 10/2026. Disable this check because it does not seems to work in the CI with some versions
      # of OpenMpi (errors are MPI_ERR_TRUNCATE) but I was not able to reproduce the problem.
      # arcane_add_test_parallel(polyhedral_light_test1_vtkhdfv2 testMeshPolyhedral-light-1-vtkhdfv2.arc 3)
    endif ()
  endif ()
endif ()
if (MEDFile_FOUND)
  arcane_add_test_sequential(mesh1_med testMesh-med1.arc)
  arcane_add_test(mesh2_med testMesh-med2.arc)
  arcane_add_test(mesh2_med_meshservice testMesh-med2-meshservice.arc)
  arcane_add_test(mesh_hexa20_med testMesh-med3.arc)
  arcane_add_test(mesh_polygonal_med testMesh-med-polygonal.arc)
  arcane_add_test_sequential(mesh_polyhedral_med testMesh-med-polyhedral.arc)
endif ()
# Temporarily disables reading quadratic cells with VTK because
# the mesh is not correct.
arcane_add_test(mesh_quadratic3d_vtk testMesh-quadratic3d-vtk.arc "-We,ARCANE_METIS_INPUT_OUTPUT_DIGEST,1" "-We,ARCANE_METIS_DUMP_GRAPH,1")
arcane_add_test(mesh_tied_interface_2d_1_vtk42 testMesh-tied_interface_2d_1-vtk42.arc)
arcane_add_test(mesh_sphere_vtk42 testMesh-sphere-vtk42.arc)
arcane_add_test(mesh_sphere_vtk42_binary testMesh-sphere-vtk42-binary.arc)
arcane_add_test_sequential(mesh1_honeycomb2d testMesh-honeycomb2D-1.arc "-We,ARCANE_PRINT_APPLYSIMDPADDING,2")
arcane_add_test_sequential(mesh1_honeycomb3d testMesh-honeycomb3D-1.arc)
arcane_add_test_sequential(mesh1_onesphere_msh testMesh-onesphere-1.arc)
arcane_add_test_sequential(mesh1_periodic2d_msh testMesh-periodic2d-1.arc)
arcane_add_test_sequential(mesh1_onesphere_binary_msh testMesh-onesphere-binary-1.arc)
if (ARCANE_DEFAULT_PARTITIONER_IS_METIS)
  arcane_add_test_parallel_thread(mesh1_honeycomb2d testMesh-honeycomb2D-1.arc 4)
  arcane_add_test_parallel_thread(mesh1_honeycomb3d testMesh-honeycomb3D-1.arc 4)
  arcane_add_test_parallel_thread(mesh1_onesphere_msh testMesh-onesphere-1.arc 4)
  arcane_add_test_parallel_thread(mesh1_onesphere_binary_msh testMesh-onesphere-binary-1.arc 4)
endif ()
arcane_add_test_sequential(meshreader_onesphere_msh testMeshReader-generate-edge-face-uid.arc "-We,ARCANE_GMSH_VERBOSITY_LEVEL,2")
arcane_add_test_sequential(meshreader_onesphere_msh_swap_nodes_uid testMeshReader-swap-nodes-uid.arc)
arcane_add_test(meshreader_no_renumbering_onesphere_msh testMeshReader-generate-edge-face-uid-no-renumbering.arc)

##############
# UNIT TESTS #
##############

arcane_add_test(unittest testUnitTest.arc)
# Adds a test with a failure
arcane_add_test(unittest_fail testUnitTestFail.arc)
set_tests_properties(unittest_fail PROPERTIES WILL_FAIL TRUE)
if (TARGET arcane_mpi)
  set_tests_properties(unittest_fail_4proc PROPERTIES WILL_FAIL TRUE)
endif ()

#############
# IOS TESTS #
#############
set(_VTK_FOUND_BOOL false)
if (${VTK_PACKAGE_PREFIX}IOXML_FOUND)
  set(_VTK_FOUND_BOOL true)
endif ()
set(_XDMF_FOUND_BOOL false)
message(STATUS "VTK VERSION before .arc export" ${VTK_VERSION})
if (VTK_HAS_XDMF)
  set(_XDMF_FOUND_BOOL true)
endif ()
configure_file(${ARCANE_ARC_PATH}/testIos.cmake ${ARCANE_TEST_PATH}/testIos.arc @ONLY)
configure_file(${ARCANE_ARC_PATH}/matrix/hypre_small_poisson/IJ.out.A.00000
  ${ARCANE_TEST_PATH}/hypre_small_poisson/IJ.out.A.00000 COPYONLY)
configure_file(${ARCANE_ARC_PATH}/matrix/hypre_small_poisson/IJ.out.b.00000
  ${ARCANE_TEST_PATH}/hypre_small_poisson/IJ.out.b.00000 COPYONLY)
configure_file(${ARCANE_ARC_PATH}/matrix/hypre_small_poisson/IJ.out.x.00000
  ${ARCANE_TEST_PATH}/hypre_small_poisson/IJ.out.x.00000 COPYONLY)
arcane_add_test_sequential(ios ${ARCANE_TEST_PATH}/testIos.arc "-We,ARCANE_USE_PARALLEL_MSH_READER,0")
arcane_add_test_sequential(mesh_io_simple testMeshIO-simple.arc)
# Temporarily disables this test until the dimension is correctly detected
#arcane_add_test_sequential(ios_msh testIos-msh.arc)
arcane_add_test_sequential(ios_msh2 testIos-msh2.arc)
arcane_add_test_sequential(ios_msh3 testIos-msh3.arc)
arcane_add_test_sequential(ios_msh4 testIos-msh4.arc)
arcane_add_test_sequential(ios_msh5 testIos-msh5.arc "-We,ARCANE_USE_PARALLEL_MSH_READER,0")
arcane_add_test_sequential(ios_msh5_parallel testIos-msh5.arc)
arcane_add_test_sequential(ios_msh6_parallel testIos-msh6.arc "-We,ARCANE_FACE_UNIQUE_ID_BUILDER_VERSION,5")
arcane_add_test_sequential(ios_msh7 testIos-msh7.arc)
arcane_add_test_sequential(ios_msh_binary1 testIos-msh-binary-1.arc)
if (ARCANE_DEFAULT_PARTITIONER_IS_METIS)
  arcane_add_test_parallel_thread(ios_msh4 testIos-msh4.arc 4)
  arcane_add_test_parallel_thread(ios_msh5 testIos-msh5.arc 5 "-We,ARCANE_USE_PARALLEL_MSH_READER,0")
  arcane_add_test_parallel(ios_msh5_parallel testIos-msh5.arc 4)
  arcane_add_test_parallel(ios_msh6_parallel testIos-msh6.arc 4)
  arcane_add_test_parallel_thread(ios_msh_binary1 testIos-msh-binary-1.arc 4)
  arcane_add_test_parallel(ios_msh_binary1 testIos-msh-binary-1.arc 4)
  # Not working yet
  # arcane_add_test_parallel(ios_msh6_parallel_face5 testIos-msh6.arc 4 "-We,ARCANE_FACE_UNIQUE_ID_BUILDER_VERSION,5")
endif ()
if (${VTK_PACKAGE_PREFIX}IOXML_FOUND)
  arcane_add_test_sequential(ios_vtu testIos-vtu.arc)
endif ()
if (MEDFile_FOUND)
  arcane_add_test_sequential(ios_med_polygon testIos-med-polygon.arc)
endif ()

###############
# HYODA TESTS #
###############
arcane_add_test_parallel(hyoda testHyoda.arc 1)

arcane_add_test(checkpoint_basic testCheckpoint-3.arc -c 3 -m 5)
arcane_add_test(checkpoint_basic_hash_v2 testCheckpoint-3.arc -c 3 -m 5 "-We,ARCANE_VARIABLEMNG_HASHV2,1" "-We,ARCANE_USE_JSON_METADATA,1")
arcane_add_test(checkpoint_basic2-v1 testCheckpoint-basic2-v1.arc -c 3 -m 5)
arcane_add_test(checkpoint_basic2 testCheckpoint-basic2.arc -c 3 -m 5)
arcane_add_test(checkpoint_basic2-v3 testCheckpoint-basic2-v3.arc -c 3 -m 5)
arcane_add_test(checkpoint_basic2-v3_json_metadata testCheckpoint-basic2-v3.arc -c 3 -m 5 -We,ARCANE_USE_JSON_METADATA,1)
arcane_add_test(checkpoint_basic2-v3_xml_metadata testCheckpoint-basic2-v3.arc -c 3 -m 5 -We,ARCANE_USE_JSON_METADATA,0)
arcane_add_test(checkpoint_basic_hash_file testCheckpoint-basic2-v3.arc -c 3 -m 5 -We,ARCANE_HASHDATABASE_DIRECTORY,${CMAKE_CURRENT_BINARY_DIR}/hashdb)

if (ARCANE_ENABLE_REDIS_TEST)
  arcane_add_test(checkpoint_basic_hash_redis testCheckpoint-basic2-v3.arc -c 3 -m 5 "-We,ARCANE_HASHDATABASE_REDIS,127.0.0.1")
endif ()
if (LZ4_FOUND)
  arcane_add_test_sequential(checkpoint_basic2-v3-lz4 testCheckpoint-basic2-v3-lz4.arc -c 3 -m 5 -We,ARCANE_OUTPUT_LEVEL,5)
  arcane_add_test_sequential(checkpoint_basic_hash_lz4 testCheckpoint-basic2-v3-lz4.arc -c 3 -m 5 -We,ARCANE_HASHALGORITHM,SHA3_512 -We,ARCANE_HASHDATABASE_DIRECTORY,${CMAKE_CURRENT_BINARY_DIR}/hashdb2)
endif ()
if (zstd_FOUND)
  arcane_add_test_sequential(checkpoint_basic2-v3-zstd testCheckpoint-basic2-v3-zstd.arc -c 3 -m 5 -We,ARCANE_OUTPUT_LEVEL,5)
  arcane_add_test_sequential(checkpoint_basic_hash_zstd testCheckpoint-basic2-v3-zstd.arc -c 3 -m 5 -We,ARCANE_HASHALGORITHM,SHA3_512 -We,ARCANE_HASHDATABASE_DIRECTORY,${CMAKE_CURRENT_BINARY_DIR}/hashdb2)
endif ()
if (BZip2_FOUND)
  arcane_add_test_sequential(checkpoint_basic2-v3-bzip2 testCheckpoint-basic2-v3-bzip2.arc -c 3 -m 5 -We,ARCANE_OUTPUT_LEVEL,5)
endif ()
arcane_add_test(checkpoint_basic_ghost5 testCheckpoint-6.arc -c 3 -m 5)

arcane_add_test_parallel_all(amr2 testAMR-2.arc 3 4)
arcane_add_test_parallel_all(amr2_checkpoint testAMR-2-checkpoint.arc 3 4 -c 2)
arcane_add_test(hllc_sod testHllcScheme-Sod.arc "-m 200")
arcane_add_test_parallel_thread(hllc_sod testHllcScheme-Sod.arc 4 "-m 200")
arcane_add_accelerator_test_all_policies(hllc_sod_accelerator testHllcScheme-Sod.arc "-m 200")
arcane_add_test(hllc_obstacle2d testHllcScheme-Obstacle2D.arc "-m 50")
arcane_add_test(hllc_obstacle3d testHllcScheme-Obstacle3D.arc "-m 50")
arcane_add_accelerator_test_all_policies(hllc_obstacle2d_accelerator testHllcScheme-Obstacle2D.arc "-m 50")
arcane_add_test(hydro3 testHydro-3.arc -m 50)
arcane_add_test_sequential(hydro3_cartesian testHydro-3-cartesian.arc -m 50)
arcane_add_test_sequential(hydro3_cartesian_small testHydro-3-cartesian-small.arc -m 10)
arcane_add_test_parallel_thread(hydro3_cartesian_small testHydro-3-cartesian-small.arc 4 -m 10 "-We,ARCANE_USE_ACTIVE_SHM_QUEUE,1")
arcane_add_test_parallel_thread(hydro3_cartesian_small_gl0_opt testHydro-3-cartesian-small.arc 4 -m 10 "-We,ARCANE_GHOSTLAYER_USE_OPTIMIZED_LAYER,0")
arcane_add_test_parallel_thread(hydro3_cartesian_small_gl2_opt testHydro-3-cartesian-small.arc 4 -m 10 "-We,ARCANE_GHOSTLAYER_USE_OPTIMIZED_LAYER,2")
arcane_add_test_parallel_thread(hydro3_cartesian_small_gl3_opt testHydro-3-cartesian-small.arc 4 -m 10 "-We,ARCANE_GHOSTLAYER_USE_OPTIMIZED_LAYER,3")
arcane_add_test_script(continue_hydro3_cartesian_small continue_hydro3_cartesian_small.xml)
# TODO: To be reactivated.
#arcane_add_test_script(continue_hydro3_cartesian_small_4shm continue_hydro3_cartesian_small_4shm.xml)
arcane_add_test_parallel(hydro3_cartesian_8proc testHydro-3-cartesian.arc 8 "-m 50")

arcane_add_test(meshservice-subdivide1-hydro testHydro-3-meshservice-subdivide1.arc)
arcane_add_test(basicmeshsubdividerservice1-subdivide1 testArcaneBasicMeshSubdividerService1-subdivide1.arc -m 1)
arcane_add_test_parallel_thread(basicmeshsubdividerservice1-subdivide1 testArcaneBasicMeshSubdividerService1-subdivide1.arc 4 -m 1)

arcane_add_test_sequential(basicmeshsubdividerservidetriangle-subdivide-1 testArcaneBasicMeshSubdividerServiceTriangle.arc -m 1 "-A,//meshes/mesh/subdivider/different-element-type-output=1")

arcane_add_test(basicmeshsubdividerservidetriangle-subdivide testArcaneBasicMeshSubdividerServiceTriangle.arc -m 1)
arcane_add_test(basicmeshsubdividerservidequadrilateral-subdivide testArcaneBasicMeshSubdividerServiceQuadrilateral.arc -m 1)


if (Parmetis_FOUND)
  arcane_add_test_parallel_thread(basicmeshsubdividerservice1-subdivide1-parmetis testArcaneBasicMeshSubdividerService1-subdivide1-parmetis.arc 4 -m 1)
endif ()

arcane_add_test_parallel_all(hydro3_checkpoint_meshservice testHydro-3-checkpoint-meshservice.arc 3 4 -c 3 -m 10
  "-We,ARCANE_BULK_ADD_CELLS,1"
  "-We,ARCANE_LAZY_CONNECTIVITY,1"
)
arcane_add_test(hydro5 testHydro-5.arc -m 50 "-We,ARCANE_MASTER_HAS_OUTPUT_FILE,1" "-We,ARCANE_USE_GLIB_DYNAMICLIBRARY_LOADER,0")
arcane_add_test_parallel_all(hydro5_thread_itemgroup testHydro-5.arc 3 4 -m 50 -We,ARCANE_USE_LOCK_FOR_ITEMGROUP_UPDATE,1)

arcane_add_test_parallel(hydro5_checksync testHydro-5.arc 4 "-m 50" "-We,STDENV_VERIF,CHECKSYNC")
arcane_add_test(hydro5_message_passing_prof testHydro-5.arc -m 50 -We,ARCANE_MESSAGE_PASSING_PROFILING,JSON)
arcane_add_test(hydrosimd5 testHydroSimd-5.arc -m 50)
if (NOT ARCANE_DISABLE_PERFCOUNTER_TESTS)
  if (ARCANE_HAS_LINUX_PERF_COUNTERS)
    arcane_add_test(hydro5_perf_trace testHydro-5.arc -m 50 -We,ARCANE_TRACE_ENUMERATOR,1)
  endif ()
  if (Papi_FOUND)
    arcane_add_test(hydro5_papi_trace testHydro-5.arc -m 50 -We,ARCANE_TRACE_ENUMERATOR,1 -We,ARCANE_PERFORMANCE_COUNTER_SERVICE,Papi)
  endif ()
  arcane_add_test(hydrosimd5_trace testHydroSimd-5.arc -m 50 -We,ARCANE_TRACE_ENUMERATOR,1)
endif ()

arcane_add_test_sequential_task(hydrosimd5 testHydroSimd-5.arc 4 -m 50)
arcane_add_test_parallel(hydro5-3proc_replica4 testHydro-5.arc 12 -m 50 -R 4)
arcane_add_test_parallel(hydro5-checkreplica_2proc_replica2 testHydro-5.arc 4 -m 10 -R 2 "-We,STDENV_VERIF,CHECKREPLICA")
arcane_add_test_parallel(hydro5-1proc_replica4 testHydro-5.arc 4 -m 50 -R 4)
arcane_add_test(hydro5-listing testHydro-listing.arc -m 50)
arcane_add_test_parallel(hydro5_4proc_3sd testHydro-5.arc 4 -m 50 -A,P=3 -arcane_opt idle_service ParallelTestIdleService)
arcane_add_test(hydro_backward testHydro-back.arc -m 25)
arcane_add_test_parallel_thread(hydro5 testHydro-5.arc 4 -m 50)
arcane_add_test_parallel_mpithread(hydro5 testHydro-5.arc 3 4 -m 50)

if (NOT ARCANE_DISABLE_PERFCOUNTER_TESTS)
  if (Papi_FOUND)
    arcane_add_test_sequential(hydro5_papi testHydro-5.arc -m 50 -We,ARCANE_PROFILING,Papi)
    arcane_add_test_sequential(hydro5_papi_init testHydro-5.arc -m 50 -We,ARCANE_PROFILING,Papi -We,ARCANE_PROFILE_INIT,1)
    arcane_add_test_sequential(hydro5_papi_mesh testHydro-5.arc -m 50 -We,ARCANE_PROFILING,Papi -We,ARCANE_PROFILE_CREATE_MESH,1)
    arcane_add_test_sequential_task(hydro5_papi testHydro-5.arc 4 -m 50 -We,ARCANE_PROFILING,Papi)
  endif ()
endif ()

if (LibUnwind_FOUND)
  arcane_add_test_sequential(hydro5_prof testHydro-5.arc -m 50 -We,ARCANE_PROFILING,Prof)
  arcane_add_test_sequential(hydro5_prof_init testHydro-5.arc -m 50 -We,ARCANE_PROFILING,Prof -We,ARCANE_PROFILE_INIT,1)
  arcane_add_test_sequential(hydro5_prof_mesh testHydro-5.arc -m 50 -We,ARCANE_PROFILING,Prof -We,ARCANE_PROFILE_CREATE_MESH,1)
  arcane_add_test_sequential_task(hydro5_prof testHydro-5.arc 4 -m 50 -We,ARCANE_PROFILING,Prof)
  arcane_add_test_sequential(hydro5_papi_backtrace testHydro-5.arc -m 50 -We,ARCANE_PROFILING,Prof -We,ARCANE_PROFILING_STACKUNWINDING,backtrace)
endif ()
if (ARCANE_USE_MPC)
  arcane_add_test_parallel(hydro5_mpc_pthread testHydro-5.arc 4 -P -m=pthread -m 50)
  arcane_add_test_parallel(hydro5_mpc_2p testHydro-5.arc 8 -p=2 -m 50)
endif (ARCANE_USE_MPC)
arcane_add_test(hydro1 testHydro-1.arc "-m 25")
arcane_add_test_sequential(hydro1_ucd testHydro-1-UCD.arc "-m 25")
if (HDF5_FOUND)
  arcane_add_test_generic(hydro1_vtkhdf CASE_FILE testHydro-1-vtkhdf.arc ARGS "-m 50")
  # The following test only runs in 'shared memory' mode if Metis is used
  # as the default partitioner
  if (ARCANE_DEFAULT_PARTITIONER_IS_METIS)
    arcane_add_test_generic(hydro1_vtkhdfv2 CASE_FILE testHydro-1-vtkhdfv2.arc ARGS "-m 50")
  else ()
    arcane_add_test_generic(hydro1_vtkhdfv2 CASE_FILE testHydro-1-vtkhdfv2.arc ARGS "-m 50" MP_SEQUENTIAL MP_MPI MP_HYBRID)
  endif ()
  arcane_add_test_generic(hydro1_vtkhdfv2_not_collective CASE_FILE testHydro-1-vtkhdfv2-not-collective.arc MP_MPI ARGS "-m 50")
  arcane_add_test_generic(hydro1_vtkhdfv2_backward CASE_FILE testHydro-1-vtkhdfv2-backward.arc ARGS "-m 58")
endif ()

if (ARCANE_HAS_KDI)
  arcane_add_test_generic(hydro1_kdi MP_SEQUENTIAL CASE_FILE testHydro-1-kdi.arc ARGS "-m 50")
endif ()

arcane_add_test(hydro_depend1 testHydroDepend-1.arc "-m 25")
arcane_add_test(hydro2 testHydro-2.arc "-m 25")

if (HDF5_FOUND)
  arcane_add_test(hydro1_checkpoint testHydro-1-checkpoint.arc -c 2 -m 25)
  arcane_add_test_sequential(hydro6_checkpoint testHydro-6.arc -c 2 -m 25)
  arcane_add_test_parallel(hydro1_checkpoint_3proc_rep4 testHydro-1-checkpoint.arc 12 -c 2 -m 25 -R 4)
endif ()

arcane_add_test_sequential(pdes_random_number_generator_service testPDESRandomNumberGenerator.arc)
arcane_add_test_sequential(simple_csv_output_service testSimpleCsvOutputService.arc)
arcane_add_test_sequential(simple_csv_comparator_service testSimpleCsvComparatorService.arc)

if (ARCANE_HAS_SOLVERS)
  arcane_add_test_parallel(solver testSolver.arc 1)
  arcane_add_test_parallel(solver testSolver.arc 4)
endif ()

if (ARCANE_HAS_DOTNET_TESTS)
  if (MONO_EXEC)
    # TODO: also do these dotnet_core tests
    arcane_add_test_sequential(direct_exec1_cs none.arc -We,ARCANE_SIMPLE_EXECUTOR,1 -Z)
    arcane_add_test_sequential(direct_exec2_cs none.arc --dotnet-assembly=${ARCANE_TEST_DOTNET_ASSEMBLY} -We,ARCANE_USE_DOTNET_WRAPPER,1 -A,DotNetExecuteClassName=TestClass -A,DotNetExecuteMethodName=Test1 -Z)
    arcane_add_test_sequential(direct_exec3_cs none.arc -A,DotNetExecuteClassName=TestClass -A,DotNetExecuteMethodName=Test1 -Z)
  endif ()
  arcane_add_csharp_test_sequential(mesh_modification1_cs testMeshModification-1.arc -m 15)
  if (MONO_EXEC)
    arcane_add_test_sequential(mesh_modification2_cs testMeshModification-1.arc -A,DotNetExecuteClassName=TestClass -A,DotNetExecuteMethodName=Test2 -Z)
  endif ()
  arcane_add_csharp_test_parallel(hydro_cs testSimpleHydroCS-1.arc 4 -m 15 -A,MessagePassingService=Mpi)
  arcane_add_csharp_test_sequential(hydro_cs testSimpleHydroCS-1.arc -m 15 "-We,ARCANE_DOTNET_USE_LEGACY_DESTROY,0")
  if (ARCANE_HAS_TASKS)
    arcane_add_csharp_test_sequential(hydro_cs_task testSimpleHydroCS-1.arc -m 15 -K 4)
  endif ()
  arcane_add_csharp_test_sequential(casefunction_cs1 testCaseFunctionModule-1.arc "-We,ARCANE_DOTNET_USE_LEGACY_DESTROY,0")
  arcane_add_csharp_test_sequential_external_assembly(casefunction_cs2 testCaseFunctionModule-2.arc.in ExternalDotNetFunction1)
endif ()

arcane_add_test_parallel(loadbalance_test1 testLoadBalanceHydro-MeshPartitionerTester.arc 4 -m 30)
arcane_add_test_parallel(loadbalance_test1_d2 testLoadBalanceHydro-MeshPartitionerTester2.arc 4 -m 30)
arcane_add_test_parallel(loadbalance_test1_checkpoint testLoadBalanceHydro-MeshPartitionerTester3.arc 4 -c 3 -m 15)
arcane_add_test_parallel(loadbalance_test1 testLoadBalanceHydro-MeshPartitionerTester.arc 12 -m 30)
arcane_add_test_parallel(loadbalance_test1_3exchange_v1 testLoadBalanceHydro-MeshPartitionerTester.arc 6 -We,ARCANE_NB_EXCHANGE=3 -m 30)
arcane_add_test_parallel(loadbalance_test1_3exchange_v2 testLoadBalanceHydro-MeshPartitionerTester.arc 6 -We,ARCANE_NB_EXCHANGE,3 -We,ARCANE_MESH_EXCHANGE_VERSION,2 -m 30)
if (Parmetis_FOUND)
  arcane_add_test_parallel(loadbalance_metis1 testLoadBalanceHydro-Metis.arc 4 -m 30)
  arcane_add_test_parallel_thread(loadbalance_metis3 testLoadBalanceHydro-Metis3.arc 4 -m 30)
  arcane_add_test_parallel(loadbalance_metis3 testLoadBalanceHydro-Metis3.arc 4 -m 30)
  arcane_add_test_parallel(loadbalance_metis1_no_node testLoadBalanceHydro-Metis2.arc 4 -m 30)
  arcane_add_test_parallel(loadbalance_metis1_rep3 testLoadBalanceHydro-Metis.arc 12 -m 30 -R 3)
endif ()
if (Zoltan_FOUND)
  arcane_add_test_parallel(zoltan1 testPartition-zoltan.arc 4)
  arcane_add_test_parallel(zoltan1_legacy_partition_init testPartition-zoltan.arc 4 "-We,ARCANE_USE_LEGACY_INIT_LOADBALANCEMNG,1")
  arcane_add_test_parallel(loadbalance_zoltanH testLoadBalanceHydro-Zoltan-hypergraphe.arc 4 -m 30)
  arcane_add_test_parallel(loadbalance_zoltanG testLoadBalanceHydro-Zoltan-geometric.arc 4 -m 30)
endif ()
if (PTScotch_FOUND)
  arcane_add_test_parallel(ptscotch1_legacy_partition_init testPartition-ptscotch.arc 4 "-We,ARCANE_USE_LEGACY_INIT_LOADBALANCEMNG,1")
  arcane_add_test_parallel(ptscotch1 testPartition-ptscotch.arc 4)
  arcane_add_test_parallel(loadbalance_ptscotch1 testLoadBalanceHydro-PTScotch.arc 4 -m 80)
endif ()

arcane_add_test_parallel_thread(thread1 testThread-1.arc 1 -m 15)
arcane_add_test_sequential(task1_0 testTask-1.arc 1 -m 5)
arcane_add_test_sequential_task(task1 testTask-1.arc 1 -m 5)
arcane_add_test_sequential_task(task1 testTask-1.arc 4 -m 5)
arcane_add_test_sequential_task(task1_cppstd testTask-1.arc 4 -m 5 -A,ThreadService=Std)
if (TBB_FOUND)
  arcane_add_test_sequential_task(task1_thread_tbb testTask-1.arc 4 -m 5 -A,ThreadService=TBB)
endif ()
arcane_add_test_sequential_task(task1_glib testTask-1.arc 4 -m 5 -A,ThreadService=Glib)
arcane_add_test_sequential_task(task1_setoptions testTask-1.arc 4 -m 5 -A,ParallelLoopGrainSize=4 -A,ParallelLoopPartitioner=static)
arcane_add_test_sequential_task(task1_loop_profile testTask-1.arc 4 -m 5 -We,ARCANE_LOOP_PROFILING_LEVEL,2)
if (HWLoc_FOUND)
  arcane_add_test_sequential_task(task1_bind testTask-1.arc 4 -m 5 -A,ThreadBindingStrategy=Simple)
endif ()
arcane_add_test_sequential_task(task1 testTask-1.arc 8 -m 5)
arcane_add_test_sequential_task(task1 testTask-1.arc 0 -m 5)
if (ARCANE_HAS_DOTNET_TESTS)
  if (ARCANE_HAS_TASKS)
    arcane_add_csharp_test_sequential(task2_cs testTask-2.arc -m 5 -K 4)
  endif ()
endif ()
arcane_add_test_sequential_task(hydro5 testHydro-5.arc 0 -m 50)
arcane_add_test_sequential_task(hydro5 testHydro-5.arc 4 -m 50)

if (GEOMETRYKERNEL_FOUND)
  arcane_add_test_parallel(corefinement testParallelCorefinement.arc 1)
  arcane_add_test_parallel(corefinement testParallelCorefinement.arc 4)
endif ()
arcane_add_test(mesh2_basic_geometric_partitioner testMesh-2-basic-geometric-partitioner.arc)
arcane_add_test_parallel(mesh2_basic_geometric_partitioner testMesh-2-basic-geometric-partitioner.arc 2)
arcane_add_test_parallel_thread(mesh2_basic_geometric_partitioner_3d testMesh-2-basic-geometric-partitioner-3d.arc 5)
arcane_add_test_parallel(mesh2_basic_geometric_partitioner_3d testMesh-2-basic-geometric-partitioner-3d.arc 8)
arcane_add_test_parallel(mesh2_basic_geometric_partitioner_3d_v1 testMesh-2-basic-geometric-partitioner-3d.arc 5 "-We,GEOMETRIC_PARTITIONER_IMPL,1")

# TODO: Indicate that these test cases should not be run simultaneously
if (UNIX AND MPI_FOUND)
  set(CASE_PART_ARGS "-n 2 -p 4 --writer MshMeshWriter tube5x5x100.vtk")
  set(CASE_PART_TEST_FILE "${TEST_PATH}/testHydro-5-msh.arc")
  configure_file(test-CasePart.sh.in ${ARCANE_TEST_PATH}/test-CasePart1.sh)
  add_test(NAME partition_mesh_msh
    COMMAND ${ARCANE_TEST_PATH}/test-CasePart1.sh
    WORKING_DIRECTORY "${ARCANE_TEST_WORKDIR}"
  )
  set_tests_properties(partition_mesh_msh PROPERTIES RUN_SERIAL ON)

  set(CASE_PART_ARGS "-n 2 -p 4 --writer MshMeshWriter tube5x5x100.vtk")
  set(CASE_PART_TEST_FILE "${TEST_PATH}/testHydro-5-meshservice-msh.arc")
  configure_file(test-CasePart.sh.in ${ARCANE_TEST_PATH}/test-CasePart2.sh)
  add_test(NAME partition_mesh_meshservice_msh
    COMMAND ${ARCANE_TEST_PATH}/test-CasePart2.sh
    WORKING_DIRECTORY "${ARCANE_TEST_WORKDIR}"
  )
  set_tests_properties(partition_mesh_meshservice_msh PROPERTIES RUN_SERIAL ON)

  set(CASE_PART_ARGS "-n 2 -p 4 --writer MshMeshWriter --manifold- mesh_with_loose_items.msh")
  set(CASE_PART_TEST_FILE "${TEST_PATH}/testMesh-2-non-manifold-external-cut.arc")
  configure_file(test-CasePart.sh.in ${ARCANE_TEST_PATH}/test-CasePart3.sh)
  add_test(NAME partition_mesh_nonmanifold_msh
    COMMAND ${ARCANE_TEST_PATH}/test-CasePart3.sh
    WORKING_DIRECTORY "${ARCANE_TEST_WORKDIR}"
  )
  set_tests_properties(partition_mesh_nonmanifold_msh PROPERTIES RUN_SERIAL ON)

  set(CASE_PART_ARGS "-n 2 -p 4 --writer MshMeshWriter onesphere.msh")
  set(CASE_PART_TEST_FILE "${TEST_PATH}/testMesh-onesphere-external-cut-1.arc")
  configure_file(test-CasePart.sh.in ${ARCANE_TEST_PATH}/test-CasePart4.sh)
  add_test(NAME partition_mesh_onesphere_msh
    COMMAND ${ARCANE_TEST_PATH}/test-CasePart4.sh
    WORKING_DIRECTORY "${ARCANE_TEST_WORKDIR}"
  )
  set_tests_properties(partition_mesh_onesphere_msh PROPERTIES RUN_SERIAL ON)
endif ()

add_test(convert_mesh1_vtk ${ARCANE_CONVERT_MESH_COMMAND} -f convert_out_mesh.vtk --writer VtkLegacyMeshWriter ${ARCANE_TEST_PATH}/plan.vtk)
add_test(convert_mesh1_msh ${ARCANE_CONVERT_MESH_COMMAND} -f convert_out_mesh1.msh --writer MshMeshWriter ${ARCANE_TEST_PATH}/tube5x5x100.vtk)
add_test(convert_mesh2_msh ${ARCANE_CONVERT_MESH_COMMAND} -f convert_out_mesh2.msh --writer MshMeshWriter ${ARCANE_TEST_PATH}/onesphere.msh)
add_test(convert_mesh3_msh ${ARCANE_CONVERT_MESH_COMMAND} -f convert_out_mesh3.msh --writer MshMeshWriter ${ARCANE_TEST_PATH}/onesphere.binary.msh)
add_test(convert_mesh4_msh ${ARCANE_CONVERT_MESH_COMMAND} -f convert_out_mesh4.msh --writer MshMeshWriter --manifold- ${ARCANE_TEST_PATH}/mesh_with_loose_items.msh)
add_test(convert_mesh5_vtk ${ARCANE_CONVERT_MESH_COMMAND} -f convert_out_mesh5.vtk --writer VtkLegacyMeshWriter ${ARCANE_TEST_PATH}/onesphere.msh)
add_test(convert_mesh_msh_quadratic3d_vtk ${ARCANE_CONVERT_MESH_COMMAND} -f convert_mesh_msh_quadratic3d.msh --writer MshMeshWriter ${ARCANE_TEST_PATH}/quadratic3d.vtk)
add_test(convert_mesh_vtk_quadratic3d_msh ${ARCANE_CONVERT_MESH_COMMAND} -f convert_mesh_msh_quadratic3d.vtk --writer VtkLegacyMeshWriter ${ARCANE_TEST_PATH}/quadratic3d.msh)
add_test(convert_mesh_msh_quadratic3d_msh ${ARCANE_CONVERT_MESH_COMMAND} -f convert_mesh_msh_quadratic3d.msh --writer MshMeshWriter ${ARCANE_TEST_PATH}/quadratic3d.msh)
add_test(convert_mesh_msh_onesphere2_msh ${ARCANE_CONVERT_MESH_COMMAND} -f convert_mesh_msh_onesphere2.msh --writer MshMeshWriter ${ARCANE_TEST_PATH}/onesphere.order2.msh)
arcane_add_test(tied_interface1 testTiedInterface-1.arc "-m 10")
arcane_add_test(tied_interface2 testTiedInterface-2.arc "-m 10")
arcane_add_test(tied_interface1_2D testTiedInterface2D-1.arc "-m 10")

######################################################
# ALEPH STD TEST                                     #
######################################################

if (TARGET arcane_aleph_hypre)
  arcane_add_test_parallel(aleph testAleph.arc 1)
  arcane_add_test_parallel(aleph testAleph.arc 2)
  arcane_add_test_parallel(aleph testAleph.arc 4)
  arcane_add_test_parallel(aleph_hypre testAlephHypre.arc 1)
  arcane_add_test_parallel(aleph_hypre testAlephHypre.arc 2)
  arcane_add_test_parallel(aleph_hypre testAlephHypre.arc 4)
endif ()

if (TARGET arcane_aleph_trilinos)
  arcane_add_test_parallel(aleph_trilinos testAlephTrilinos.arc 1)
  arcane_add_test_parallel(aleph_trilinos testAlephTrilinos.arc 2)
  arcane_add_test_parallel(aleph_trilinos testAlephTrilinos.arc 4)
endif ()

if (TARGET arcane_aleph_petsc)
  arcane_add_test_parallel(aleph_petsc testAlephPETSc.arc 1)
  arcane_add_test_parallel(aleph_petsc testAlephPETSc.arc 2)
  arcane_add_test_parallel(aleph_petsc testAlephPETSc.arc 4)
endif ()

######################################################
# ALEPH ODD TEST                                     #
######################################################

if (TARGET arcane_aleph_hypre)
  arcane_add_test_parallel(aleph_hypre_odd testAlephHypreOdd.arc 3)
  arcane_add_test_parallel(aleph_hypre_odd testAlephHypreOdd.arc 4)
  arcane_add_test_parallel(aleph_hypre_odd testAlephHypreOdd.arc 7)
  arcane_add_test_parallel(aleph_hypre_odd testAlephHypreOdd.arc 8)
endif ()

if (TARGET arcane_aleph_trilinos)
  arcane_add_test_parallel(aleph_trilinos_odd testAlephTrilinosOdd.arc 3)
  arcane_add_test_parallel(aleph_trilinos_odd testAlephTrilinosOdd.arc 4)
  arcane_add_test_parallel(aleph_trilinos_odd testAlephTrilinosOdd.arc 7)
  arcane_add_test_parallel(aleph_trilinos_odd testAlephTrilinosOdd.arc 8)
endif ()

if (TARGET arcane_aleph_petsc)
  arcane_add_test_parallel(aleph_petsc_odd testAlephPETScOdd.arc 3)
  arcane_add_test_parallel(aleph_petsc_odd testAlephPETScOdd.arc 4)
  arcane_add_test_parallel(aleph_petsc_odd testAlephPETScOdd.arc 7)
  arcane_add_test_parallel(aleph_petsc_odd testAlephPETScOdd.arc 8)
endif ()


#################################################################
# ALEPH DELETE TEST                                             #
#################################################################

if (TARGET arcane_aleph_hypre)
  arcane_add_test_parallel(aleph_delete_hypre testAlephHypreDelete.arc 1)
  arcane_add_test_parallel(aleph_delete_hypre testAlephHypreDelete.arc 2)
  arcane_add_test_parallel(aleph_delete_hypre testAlephHypreDelete.arc 4)
endif ()

if (TARGET arcane_aleph_trilinos)
  arcane_add_test_parallel(aleph_delete_trilinos testAlephTrilinosDelete.arc 1)
  arcane_add_test_parallel(aleph_delete_trilinos testAlephTrilinosDelete.arc 2)
  arcane_add_test_parallel(aleph_delete_trilinos testAlephTrilinosDelete.arc 4)
endif ()

if (TARGET arcane_aleph_petsc)
  arcane_add_test_parallel(aleph_delete_petsc testAlephPETScDelete.arc 1)
endif ()

#################################################################
# ALEPH KAPPA TEST                                              #
#################################################################

if (TARGET arcane_aleph_hypre)
  arcane_add_test_parallel(aleph_kappa testAleph.arc 2 -arcane_opt nb_sub_domain 1 -arcane_opt idle_service AlephKappa)
  arcane_add_test_parallel(aleph_kappa_hypre testAlephHypre.arc 2 -arcane_opt nb_sub_domain 1 -arcane_opt idle_service AlephKappa)
  arcane_add_test_parallel(aleph_kappa testAleph.arc 4 -arcane_opt nb_sub_domain 2 -arcane_opt idle_service AlephKappa)
  arcane_add_test_parallel(aleph_kappa_hypre testAlephHypre.arc 4 -arcane_opt nb_sub_domain 2 -arcane_opt idle_service AlephKappa)
  arcane_add_test_parallel(aleph_kappa_hypre_odd testAlephHypreOdd.arc 4 -arcane_opt nb_sub_domain 2 -arcane_opt idle_service AlephKappa)
endif ()

if (TARGET arcane_aleph_trilinos)
  arcane_add_test_parallel(aleph_kappa_trilinos testAlephTrilinos.arc 2 -arcane_opt nb_sub_domain 1 -arcane_opt idle_service AlephKappa)
  arcane_add_test_parallel(aleph_kappa_trilinos testAlephTrilinos.arc 4 -arcane_opt nb_sub_domain 2 -arcane_opt idle_service AlephKappa)
endif ()

if (TARGET arcane_aleph_petsc)
  arcane_add_test_parallel(aleph_kappa_petsc testAlephPETSc.arc 2 -arcane_opt nb_sub_domain 1 -arcane_opt idle_service AlephKappa)
  arcane_add_test_parallel(aleph_kappa_petsc testAlephPETSc.arc 4 -arcane_opt nb_sub_domain 2 -arcane_opt idle_service AlephKappa)
endif ()

####################
# ALEPH+INDEX TEST #
####################
if (TARGET arcane_aleph_hypre)
  arcane_add_test_parallel(aleph_index testAlephIndex.arc 1)
  arcane_add_test_parallel(aleph_index_parallel testAlephIndex.arc 2)
  arcane_add_test_parallel(aleph_index_parallel testAlephIndex.arc 4)
endif ()

####################
# MULTI ALEPH TEST #
####################
if (TARGET arcane_aleph_tests)
  arcane_add_test_parallel(aleph_multi testAlephMulti.arc 1)
  arcane_add_test_parallel(aleph_multi testAlephMulti.arc 2)
  arcane_add_test_parallel(aleph_multi testAlephMulti.arc 4)
  arcane_add_test_parallel(aleph_multi testAlephMulti.arc 6)
  arcane_add_test_parallel(aleph_multi testAlephMulti.arc 8)
endif ()

#################################################################
#################################################################

# Test bit-by-bit comparisons between two runs
arcane_add_test_script(compare_seq_seq compare_seq_seq.xml)
arcane_add_test_script(compare_seq_seq_v3 compare_seq_seq_v3.xml)
arcane_add_test_script(compare_seq_seq_localnormmax compare_seq_seq_localnormmax.xml)
arcane_add_test_script(compare_seq_seq_hash_only compare_seq_seq_hash_only.xml)
arcane_add_test_script(compare_seq_par_hash_only compare_seq_par_hash_only.xml)
arcane_add_test_script(compare_par_par_hash_only compare_par_par_hash_only.xml)
if (LZ4_FOUND)
  arcane_add_test_script(compare_seq_seq_lz4 compare_seq_seq_lz4.xml)
  arcane_add_test_script(compare_seq_seq_lz4_v3 compare_seq_seq_lz4_v3.xml)
endif ()
if (zstd_FOUND)
  # Not yet supported in VariableComparer.
  #arcane_add_test_script(compare_seq_seq_zstd compare_seq_seq_zstd.xml)
  #arcane_add_test_script(compare_seq_seq_zstd_v3 compare_seq_seq_zstd_v3.xml)
endif ()
if (BZip2_FOUND)
  arcane_add_test_script(compare_seq_seq_bzip2 compare_seq_seq_bzip2.xml)
  arcane_add_test_script(compare_seq_seq_bzip2_v3 compare_seq_seq_bzip2_v3.xml)
endif ()
if (TARGET arcane_mpi)
  arcane_add_test_script(compare_seq_par compare_seq_par.xml)
  arcane_add_test_script(compare_par_par compare_par_par.xml)
  arcane_add_test_script(compare_seq_par_v3 compare_seq_par_v3.xml)
  arcane_add_test_script(compare_par_par_v3 compare_par_par_v3.xml)
endif ()
arcane_add_test_script(checkpoint_verifier_seq_v3 checkpoint_verifier_seq_v3.xml)
arcane_add_test_script(checkpoint_verifier_seq_4pe_v3 checkpoint_verifier_seq_4pe_v3.xml)
arcane_add_test_script(checkpoint_verifier_4pe_v3 checkpoint_verifier_4pe_v3.xml)

#################################################################
#################################################################

# Test restarts by changing the number of subdomains
if (ARCANE_DEFAULT_PARTITIONER_IS_METIS)
  arcane_add_test_script(checkpoint_change_n8_n5_thread checkpoint_change_n8_n5_thread.xml)
endif ()
if (TARGET arcane_mpi)
  arcane_add_test_script(checkpoint_change_n4_n2 checkpoint_change_n4_n2.xml)
  arcane_add_test_script(checkpoint_change_n8_n5 checkpoint_change_n8_n5.xml)
  arcane_add_test_script(checkpoint_change_n7_n4 checkpoint_change_n7_n4.xml)
endif ()

#################################################################
#################################################################

# Test for the StringVariableReplace part.
arcane_add_test_sequential(string_variable_replace testStringVariableReplace.arc
  "-We,ARCANE_REPLACE_SYMBOLS_IN_DATASET,1"
  "-A,aa=bb"
)

#################################################################
#################################################################

# Test for the ParameterOption part.
arcane_add_test_sequential(parameter_option testParameterOption.arc)

#################################################################
#################################################################

# Test for the TimeHistoryAdder implementations.
arcane_add_test(time_history_adder_1 testTimeHistoryAdder-1.arc -c 2 -m 5 -We,ARCANE_ENABLE_NON_IO_MASTER_CURVES,1)
arcane_add_test_parallel(time_history_adder_1_replication testTimeHistoryAdder-1.arc 4 -c 2 -m 5
  -We,ARCANE_ENABLE_NON_IO_MASTER_CURVES,1
  -A,R=2
  -A,//meshes/mesh[]/generator/nb-part-y=1
  -A,//meshes/mesh[]/generator/y/n=2
  -A,//meshes/mesh[]/generator/y/length=2.0
)

#################################################################
function(arcane_add_python_test_sequential test_name script_name case_file)
  arcane_add_test_sequential(${test_name} "${ARCANE_TEST_PATH}/testPython-${script_name}.arc" -A,UsingDotNet=1 ${ARGN})
  set_property(TEST ${test_name} APPEND PROPERTY ENVIRONMENT "PYTHONNET_PYDLL=${Python_LIBRARIES}")
  set_property(TEST ${test_name} APPEND PROPERTY ENVIRONMENT "PYTHONPATH=${Arcane_SOURCE_DIR}/python:${Python_SITEARCH}")
  set(ARCANE_TEST_PYTHON_SCRIPT ${script_name})
  configure_file(${ARCANE_ARC_PATH}/${case_file}.in "${ARCANE_TEST_PATH}/testPython-${script_name}.arc")
endfunction()

#################################################################
# Python wrapper test in embedded mode
message(STATUS "Check add tests for python wrapper (is_active?=${ARCANE_ENABLE_DOTNET_PYTHON_WRAPPER})")
if (ARCANE_ENABLE_DOTNET_PYTHON_WRAPPER)
  message(STATUS "Try to find 'Python' embedded component for tests")
  # We must find the path of 'libpython.so' and position
  # the PYTHONNET_PYDLL environment variable for embedded mode.
  # TODO: Directly position the C# Python.Runtime.PythonDLL property during compilation
  set(Python_USE_STATIC_LIBS FALSE)
  find_package(Python COMPONENTS Interpreter Development NumPy)
  message(STATUS "Python FOUND=${Python_FOUND}")

  if (Python_FOUND)
    message(STATUS "Python NumPy FOUND=${Python_NumPy_FOUND}")
    message(STATUS "PythonLibraries=${Python_LIBRARIES}")
    message(STATUS "Python Python_RUNTIME_LIBRARY_DIRS=${Python_RUNTIME_LIBRARY_DIRS}")
    message(STATUS "Python_SITEARCH=${Python_SITEARCH}")
    arcane_add_python_test_sequential(python_test_embed1 script1 "testExternalPlugin-1.arc")
    arcane_add_python_test_sequential(python_test_embed2 script2 "testExternalPlugin-2.arc")
    arcane_add_python_test_sequential(python_test_embed3 script3 "testExternalPlugin-3.arc")
    arcane_add_python_test_sequential(python_test_embed4 script4 "testExternalPlugin-4.arc")
  endif ()
  #arcane_add_test_sequential(python_wrapping_test1 testSimplePythonCall-1.arc -Z --dotnet-runtime=coreclr -m 5)
endif ()

#################################
# VariableInShMemUnitTest :
#################################

arcane_add_test(variable-in-shmem-1 testVariableInShMem-1.arc "-m 10")
arcane_add_test_parallel_thread(variable-in-shmem-1 testVariableInShMem-1.arc 4 "-m 10")
arcane_add_test_parallel_mpithread(variable-in-shmem-1 testVariableInShMem-1.arc 2 2 "-m 10")

arcane_add_test_checkpoint_sequential(variable-in-shmem-1-checkpoint testVariableInShMem-1.arc 1 1)
arcane_add_test_checkpoint_parallel(variable-in-shmem-1-checkpoint testVariableInShMem-1.arc 4 1 1)

# ----------------------------------------------------------------------------

if (Lima_FOUND)
  arcane_add_test(raymesh_intersection_1 testRayMeshIntersection-1.arc "-m 2")

  arcane_add_test(lima_mesh_mli testLima-1.arc "-m 10")
  arcane_add_test(lima_mesh_unf testLima-2.arc "-m 10")
  arcane_add_test(lima_hydro testLima-hydro.arc "-m 10")
  arcane_add_test(lima_hydro_meshservice testLima-hydro-meshservice.arc "-m 10")

  arcane_add_test_parallel(lima_mesh_mli_1proc_rep4 testLima-1.arc 4 -m 10 -R 4)
  arcane_add_test_parallel(lima_mesh_mli_3proc_rep4 testLima-1.arc 12 -m 10 -R 4)

  arcane_add_test_parallel(lima_mesh_unf_1proc_rep4 testLima-2.arc 4 -m 10 -R 4)
  arcane_add_test_parallel(lima_mesh_unf_3proc_rep4 testLima-2.arc 12 -m 10 -R 4)

  arcane_add_test_parallel(lima_hydro-1proc_rep4 testLima-hydro.arc 4 -m 10 -R 4)
  arcane_add_test_parallel(lima_hydro-3proc_rep4 testLima-hydro.arc 12 -m 10 -R 4)

  #  arcane_add_test(lima_ev6 testLima-3.arc "-m 10")
  #  arcane_add_test(lima_ev6_mli2 testLima-4.arc "-m 10")
endif ()

# ----------------------------------------------------------------------------

# For now, ties are not compatible
# with parallel partitioning when using internal partitioning
if (Lima_FOUND AND ARCANE_ADDITIONAL_MESHES_PATH)
  arcane_add_test(tied_interface3 testTiedInterface-3.arc "-m 10")
  arcane_add_test(tied_interface_multi1 testTiedInterface-4.arc "-m 2")
  arcane_add_test_parallel(tied_interface3_lb testLoadBalance-tiedinterface-1.arc 4 "-m 10")
endif ()

arcane_add_test_parallel(splitsd1 testPartition-SplitSD.arc 4)
arcane_add_test_parallel(splitsd1_legacy_partition_init testPartition-SplitSD.arc 4 "-We,ARCANE_USE_LEGACY_INIT_LOADBALANCEMNG,1")
arcane_add_test_parallel(loadbalance_splitsd1 testLoadBalanceHydro-SplitSD.arc 4 "-m 30")

if (Parmetis_FOUND AND Lima_FOUND)
  arcane_add_test_parallel(case_part_metis_mli testCasePart-1.arc 4)
  arcane_add_test_parallel(case_part_metis_2_mli testCasePart-2.arc 4)
endif ()

if (SLOOP_FOUND)
  # ALEPH STD TEST
  arcane_add_test_parallel(aleph_sloop testAlephSloop.arc 1)
  arcane_add_test_parallel(aleph_sloop testAlephSloop.arc 2)
  arcane_add_test_parallel(aleph_sloop testAlephSloop.arc 4)
  # ALEPH ODD TEST
  arcane_add_test_parallel(aleph_sloop_odd testAlephSloopOdd.arc 3)
  arcane_add_test_parallel(aleph_sloop_odd testAlephSloopOdd.arc 4)
  arcane_add_test_parallel(aleph_sloop_odd testAlephSloopOdd.arc 7)
  arcane_add_test_parallel(aleph_sloop_odd testAlephSloopOdd.arc 8)
  # ALEPH DELETE TEST
  arcane_add_test_parallel(aleph_delete_sloop testAlephSloopDelete.arc 1)
  arcane_add_test_parallel(aleph_delete_sloop testAlephSloopDelete.arc 2)
  arcane_add_test_parallel(aleph_delete_sloop testAlephSloopDelete.arc 4)
  # ALEPH KAPPA TEST
  arcane_add_test_parallel(aleph_kappa_sloop testAlephSloop.arc 2 -arcane_opt nb_sub_domain 1 -arcane_opt idle_service AlephKappa)
  arcane_add_test_parallel(aleph_kappa_sloop testAlephSloop.arc 4 -arcane_opt nb_sub_domain 2 -arcane_opt idle_service AlephKappa)
endif ()
if (TARGET Arccore::arccore_alina)
  arcane_add_test_parallel_all(arcane_alina_poisson testAlina-1.arc 2 3)
endif()

arcane_add_test(simple_heat_3d testSimpleHeat3D.arc)
if (MEDFile_FOUND)
  arcane_add_test(simple_heat_med_polygonal testSimpleHeat-med-polygonal.arc)
  arcane_add_test_sequential(simple_heat_med_polyhedral testSimpleHeat-med-polyhedral.arc)
  # Need VtkHdf but because MED also depends on HDF5 it is always available
  arcane_add_test_sequential(simple_heat_med_polyhedral_vtkhdfv2 testSimpleHeat-med-polyhedral-vtkhdfv2.arc)
  arcane_add_test(simple_heat_med_polygonal_animal testSimpleHeat-med-polygonal-animal.arc)
endif ()

arcane_add_test_sequential(mesh-builder-customiser testMeshBuilderCustomiser-1.arc)
arcane_add_test_parallel(mesh-builder-customiser testMeshBuilderCustomiser-1.arc 8)
arcane_add_test_parallel_thread(mesh-builder-customiser testMeshBuilderCustomiser-1.arc 8)
arcane_add_test_parallel_mpithread(mesh-builder-customiser testMeshBuilderCustomiser-1.arc 4 2)

# ----------------------------------------------------------------------------

#####################
# HyODA Mixed Cells #
#####################
if (ARCANE_HAS_ACCELERATOR_API)
  arcane_add_test_sequential(hyoda_mixed_cells testHyodaMixedCells.arc)
endif ()

# ----------------------------------------------------------------------------

arcane_add_test(meshcut1 testMeshCut-1.arc "-m 1")
arcane_add_test(meshcut2 testMeshCut-2.arc "-m 20")
arcane_add_test(meshsection1 testMeshSection-1.arc)

# ----------------------------------------------------------------------------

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
