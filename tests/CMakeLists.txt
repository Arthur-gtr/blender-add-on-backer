find_package(Catch2 3 CONFIG REQUIRED)

add_executable(turbobake_tests
    test_vulkan_compute.cpp
)

target_link_libraries(turbobake_tests
    PRIVATE
        turbobake
        Catch2::Catch2WithMain
)

target_compile_definitions(turbobake_tests
    PRIVATE
        TB_TEST_SHADER_DIR="${TB_SHADER_OUTPUT_DIR}"
)

add_dependencies(turbobake_tests turbobake_shaders)

if(MSVC)
    target_compile_options(turbobake_tests PRIVATE /W4 /permissive-)
else()
    target_compile_options(turbobake_tests PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(WIN32)
    add_custom_command(TARGET turbobake_tests POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "$<TARGET_FILE:turbobake>"
            "$<TARGET_FILE_DIR:turbobake_tests>"
        COMMENT "Copying turbobake.dll next to turbobake_tests.exe"
    )
endif()

include(Catch)
catch_discover_tests(turbobake_tests)
