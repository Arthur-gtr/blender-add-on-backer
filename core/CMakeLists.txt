add_library(turbobake SHARED
    src/turbobake_c.cpp
    src/vk_compute_test.cpp
    src/vk_context.cpp
    src/vk_deps.cpp
)

target_include_directories(turbobake
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_compile_definitions(turbobake
    PRIVATE
        TURBOBAKE_EXPORTS
        VMA_STATIC_VULKAN_FUNCTIONS=0
        VMA_DYNAMIC_VULKAN_FUNCTIONS=1
)

set_target_properties(turbobake PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    C_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)

target_link_libraries(turbobake
    PRIVATE
        volk::volk_headers
        Vulkan::Headers
        GPUOpen::VulkanMemoryAllocator
        $<$<PLATFORM_ID:Linux>:${CMAKE_DL_LIBS}>
)

add_dependencies(turbobake turbobake_shaders)

if(MSVC)
    target_compile_options(turbobake PRIVATE /W4 /permissive-)
    if(TB_WARNINGS_AS_ERRORS)
        target_compile_options(turbobake PRIVATE /WX)
    endif()
    set_source_files_properties(src/vk_deps.cpp PROPERTIES COMPILE_OPTIONS "/W0")
else()
    target_compile_options(turbobake PRIVATE -Wall -Wextra -Wpedantic)
    if(TB_WARNINGS_AS_ERRORS)
        target_compile_options(turbobake PRIVATE -Werror)
    endif()
    set_source_files_properties(src/vk_deps.cpp PROPERTIES COMPILE_OPTIONS "-w")
endif()
