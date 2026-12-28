#include "turbobake_c.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

bool env_flag_enabled(const char* name) {
#if defined(_MSC_VER)
    char* raw = nullptr;
    size_t len = 0;
    if (_dupenv_s(&raw, &len, name) != 0 || raw == nullptr) {
        return false;
    }
    const bool enabled = (raw[0] != '\0' && std::strcmp(raw, "0") != 0);
    std::free(raw);
    return enabled;
#else
    const char* raw = std::getenv(name);
    return raw != nullptr && raw[0] != '\0' && std::strcmp(raw, "0") != 0;
#endif
}

struct ContextGuard {
    tb_context* ctx = nullptr;
    ~ContextGuard() { tb_shutdown_vulkan(ctx); }
};

} // namespace

TEST_CASE("C API version and result strings", "[api]") {
    const tb_version ver = tb_get_version();
    REQUIRE(ver.major == TB_VERSION_MAJOR);
    REQUIRE(ver.minor == TB_VERSION_MINOR);
    REQUIRE(ver.patch == TB_VERSION_PATCH);

    REQUIRE(std::string(tb_result_to_string(TB_OK)) == "TB_OK");
    REQUIRE(std::string(tb_result_to_string(TB_ERR_INVALID_ARG)) == "TB_ERR_INVALID_ARG");
    REQUIRE(std::string(tb_result_to_string(TB_ERR_SHADER_LOAD)) == "TB_ERR_SHADER_LOAD");
    REQUIRE(tb_result_to_string(static_cast<tb_result>(-12345)) != nullptr);
}

TEST_CASE("C API argument validation", "[api]") {
    tb_context* ctx = nullptr;
    REQUIRE(tb_init_vulkan(nullptr, &ctx) == TB_ERR_INVALID_ARG);
    REQUIRE(ctx == nullptr);

    tb_init_desc desc{};
    desc.shader_dir = TB_TEST_SHADER_DIR;
    REQUIRE(tb_init_vulkan(&desc, nullptr) == TB_ERR_INVALID_ARG);

    tb_device_info info{};
    REQUIRE(tb_get_device_info(nullptr, &info) == TB_ERR_INVALID_ARG);

    float dummy[4] = {};
    REQUIRE(tb_test_compute(nullptr, 16, 16, dummy, nullptr) == TB_ERR_INVALID_ARG);

    // Shutdown with null must be a safe no-op
    tb_shutdown_vulkan(nullptr);
    REQUIRE(std::string(tb_get_last_error(nullptr)).empty());
}

TEST_CASE("Headless Vulkan compute shader test", "[vulkan][compute]") {
    const bool prefer_cpu = env_flag_enabled("TB_TEST_PREFER_CPU");
    const bool allow_no_gpu_skip = env_flag_enabled("TB_ALLOW_NO_GPU_SKIP");

    tb_init_desc desc{};
    desc.shader_dir = TB_TEST_SHADER_DIR;
    desc.enable_validation = 1;
    desc.prefer_cpu_device = prefer_cpu ? 1u : 0u;

    ContextGuard guard;
    const tb_result init_res = tb_init_vulkan(&desc, &guard.ctx);
    if (allow_no_gpu_skip && (init_res == TB_ERR_NO_GPU || init_res == TB_ERR_VULKAN_LOAD)) {
        SKIP("No Vulkan ICD available in this CI environment (" << tb_result_to_string(init_res)
                                                                 << ")");
    }
    REQUIRE(init_res == TB_OK);
    REQUIRE(guard.ctx != nullptr);

    tb_device_info info{};
    REQUIRE(tb_get_device_info(guard.ctx, &info) == TB_OK);
    REQUIRE(std::strlen(info.device_name) > 0);
    REQUIRE(info.api_version_major >= 1);
    REQUIRE((info.api_version_major > 1 || info.api_version_minor >= 2));

    // Validate bad dimensions on a valid context
    float small_buf[4] = {};
    REQUIRE(tb_test_compute(guard.ctx, 0, 16, small_buf, nullptr) == TB_ERR_INVALID_ARG);
    REQUIRE(tb_test_compute(guard.ctx, 16, 0, small_buf, nullptr) == TB_ERR_INVALID_ARG);
    REQUIRE(tb_test_compute(guard.ctx, 16, 16, nullptr, nullptr) == TB_ERR_INVALID_ARG);

    // Non-square dimensions to exercise workgroup bounds checking
    constexpr uint32_t kWidth = 256;
    constexpr uint32_t kHeight = 128;
    std::vector<float> pixels(static_cast<size_t>(kWidth) * kHeight * 4u, -1.0f);
    double elapsed_ms = -1.0;

    const tb_result run_res =
        tb_test_compute(guard.ctx, kWidth, kHeight, pixels.data(), &elapsed_ms);
    INFO("Last error: " << tb_get_last_error(guard.ctx));
    REQUIRE(run_res == TB_OK);
    REQUIRE(elapsed_ms >= 0.0);

    auto check_pixel = [&](uint32_t x, uint32_t y) {
        const size_t idx = (static_cast<size_t>(y) * kWidth + x) * 4u;
        const float expected_r = (static_cast<float>(x) + 0.5f) / static_cast<float>(kWidth);
        const float expected_g = (static_cast<float>(y) + 0.5f) / static_cast<float>(kHeight);
        const uint32_t checker = ((x / 16u) + (y / 16u)) & 1u;
        const float expected_b = (checker == 0u) ? 0.25f : 0.75f;

        REQUIRE(pixels[idx + 0] == Catch::Approx(expected_r).margin(1e-5f));
        REQUIRE(pixels[idx + 1] == Catch::Approx(expected_g).margin(1e-5f));
        REQUIRE(pixels[idx + 2] == Catch::Approx(expected_b).margin(1e-5f));
        REQUIRE(pixels[idx + 3] == Catch::Approx(1.0f).margin(1e-5f));
    };

    // Check corners, center, and checkerboard transitions
    check_pixel(0, 0);
    check_pixel(15, 0);
    check_pixel(16, 0);
    check_pixel(16, 16);
    check_pixel(kWidth / 2, kHeight / 2);
    check_pixel(kWidth - 1, kHeight - 1);
}

TEST_CASE("Missing shader directory reports TB_ERR_SHADER_LOAD", "[vulkan][errors]") {
    const bool prefer_cpu = env_flag_enabled("TB_TEST_PREFER_CPU");
    const bool allow_no_gpu_skip = env_flag_enabled("TB_ALLOW_NO_GPU_SKIP");

    tb_init_desc desc{};
    desc.shader_dir = "/nonexistent/turbobake/shaders";
    desc.enable_validation = 0;
    desc.prefer_cpu_device = prefer_cpu ? 1u : 0u;

    ContextGuard guard;
    const tb_result init_res = tb_init_vulkan(&desc, &guard.ctx);
    if (allow_no_gpu_skip && (init_res == TB_ERR_NO_GPU || init_res == TB_ERR_VULKAN_LOAD)) {
        SKIP("No Vulkan ICD available in this CI environment");
    }
    REQUIRE(init_res == TB_OK);

    std::vector<float> pixels(16u * 16u * 4u, 0.0f);
    const tb_result res = tb_test_compute(guard.ctx, 16, 16, pixels.data(), nullptr);
    REQUIRE(res == TB_ERR_SHADER_LOAD);
    REQUIRE(std::strlen(tb_get_last_error(guard.ctx)) > 0);
}
