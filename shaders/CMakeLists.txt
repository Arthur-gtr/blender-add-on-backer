set(TB_SHADER_SOURCES
    test_gradient.comp
    bake_maps.comp
    jfa_init.comp
    jfa_step.comp
    jfa_resolve.comp
)

set(TB_SHADER_OUTPUTS)

if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(TB_GLSLC_FLAGS -g --target-env=vulkan1.2)
else()
    set(TB_GLSLC_FLAGS -O --target-env=vulkan1.2)
endif()

foreach(SHADER_NAME IN LISTS TB_SHADER_SOURCES)
    set(SHADER_SRC "${CMAKE_CURRENT_SOURCE_DIR}/${SHADER_NAME}")
    set(SHADER_SPV "${TB_SHADER_OUTPUT_DIR}/${SHADER_NAME}.spv")

    add_custom_command(
        OUTPUT "${SHADER_SPV}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${TB_SHADER_OUTPUT_DIR}"
        COMMAND "${GLSLC_EXECUTABLE}" ${TB_GLSLC_FLAGS} "${SHADER_SRC}" -o "${SHADER_SPV}"
        DEPENDS "${SHADER_SRC}"
        COMMENT "Compiling GLSL shader ${SHADER_NAME} -> ${SHADER_NAME}.spv"
        VERBATIM
    )

    list(APPEND TB_SHADER_OUTPUTS "${SHADER_SPV}")
endforeach()

add_custom_target(turbobake_shaders ALL
    DEPENDS ${TB_SHADER_OUTPUTS}
)
