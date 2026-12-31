# Opt-in development targets. An explicit matvec object satisfies the same
# symbols before the linker searches the normal static ae_core archive.
function(ae_bunny_local_hc unroll)
  set(group ae_bunny_hc${unroll})
  add_library(${group}_matvec OBJECT EXCLUDE_FROM_ALL src/codec/matvec.cu)
  target_link_libraries(${group}_matvec PRIVATE ae_core)
  target_compile_definitions(${group}_matvec PRIVATE AE_BUNNY_HC_LOCAL=${unroll})
  set_target_properties(${group}_matvec PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)

  foreach(base IN ITEMS ae ae_opbench)
    set(target ${group}_${base})
    get_target_property(sources ${base} SOURCES)
    get_target_property(libraries ${base} LINK_LIBRARIES)
    add_executable(${target} EXCLUDE_FROM_ALL ${sources} $<TARGET_OBJECTS:${group}_matvec>)
    target_compile_definitions(${target} PRIVATE "$<TARGET_PROPERTY:${base},COMPILE_DEFINITIONS>")
    target_link_libraries(${target} PRIVATE ${libraries})
    set_target_properties(${target} PROPERTIES OUTPUT_NAME ${base}
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bunny_local/$<CONFIG>/hc${unroll}")
  endforeach()
  add_custom_target(${group} DEPENDS ${group}_ae ${group}_ae_opbench)
endfunction()

ae_bunny_local_hc(4)
ae_bunny_local_hc(8)
