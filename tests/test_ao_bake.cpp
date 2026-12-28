#include "turbobake_c.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <lodepng.h>

#include <cstdlib>
#include <cstring>
#include <filesystem>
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

struct JobGuard {
    tb_bake_job* job = nullptr;
    ~JobGuard() { tb_bake_destroy(job); }
};

struct TestMesh {
    std::vector<float> positions;
    std::vector<float> normals;
    std::vector<float> uvs;
    std::vector<uint32_t> indices;

    void add_quad(float x0,
                  float y0,
                  float x1,
                  float y1,
                  float z,
                  float nz,
                  float u0,
                  float v0,
                  float u1,
                  float v1) {
        const uint32_t base = static_cast<uint32_t>(positions.size() / 3u);
        const float pts[4][3] = {
            {x0, y0, z},
            {x1, y0, z},
            {x1, y1, z},
            {x0, y1, z},
        };
        const float uv_pts[4][2] = {
            {u0, v0},
            {u1, v0},
            {u1, v1},
            {u0, v1},
        };
        for (int i = 0; i < 4; ++i) {
            positions.push_back(pts[i][0]);
            positions.push_back(pts[i][1]);
            positions.push_back(pts[i][2]);
            normals.push_back(0.0f);
            normals.push_back(0.0f);
            normals.push_back(nz);
            uvs.push_back(uv_pts[i][0]);
            uvs.push_back(uv_pts[i][1]);
        }
        indices.push_back(base + 0u);
        indices.push_back(base + 1u);
        indices.push_back(base + 2u);
        indices.push_back(base + 0u);
        indices.push_back(base + 2u);
        indices.push_back(base + 3u);
    }

    tb_mesh_desc desc(bool include_uvs = true) const {
        tb_mesh_desc d{};
        d.positions = positions.data();
        d.normals = normals.data();
        d.uvs = include_uvs ? uvs.data() : nullptr;
        d.indices = indices.data();
        d.vertex_count = static_cast<uint32_t>(positions.size() / 3u);
        d.index_count = static_cast<uint32_t>(indices.size());
        return d;
    }
};

bool init_test_context(ContextGuard& guard) {
    const bool prefer_cpu = env_flag_enabled("TB_TEST_PREFER_CPU");
    const bool allow_no_gpu_skip = env_flag_enabled("TB_ALLOW_NO_GPU_SKIP");

    tb_init_desc desc{};
    desc.shader_dir = TB_TEST_SHADER_DIR;
    desc.enable_validation = 1;
    desc.prefer_cpu_device = prefer_cpu ? 1u : 0u;

    const tb_result res = tb_init_vulkan(&desc, &guard.ctx);
    if (allow_no_gpu_skip && (res == TB_ERR_NO_GPU || res == TB_ERR_VULKAN_LOAD)) {
        return false;
    }
    REQUIRE(res == TB_OK);
    REQUIRE(guard.ctx != nullptr);
    return true;
}

} // namespace

TEST_CASE("Bake API argument and empty mesh validation", "[bake][api]") {
    ContextGuard ctx;
    if (!init_test_context(ctx)) {
        SKIP("No Vulkan ICD available in this CI environment");
    }

    tb_mesh_desc empty_mesh{};
    tb_bake_desc desc{};
    desc.map_type = TB_MAP_AMBIENT_OCCLUSION;
    desc.width = 64;
    desc.height = 64;
    desc.samples_per_texel = 16;
    desc.msaa_samples = 4;

    tb_bake_job* job = nullptr;
    REQUIRE(tb_bake_start(nullptr, &empty_mesh, nullptr, &desc, &job) == TB_ERR_INVALID_ARG);
    REQUIRE(tb_bake_start(ctx.ctx, nullptr, nullptr, &desc, &job) == TB_ERR_INVALID_ARG);
    REQUIRE(tb_bake_start(ctx.ctx, &empty_mesh, nullptr, &desc, &job) == TB_ERR_EMPTY_MESH);
    REQUIRE(job == nullptr);

    TestMesh quad;
    quad.add_quad(0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.1f, 0.1f, 0.9f, 0.9f);
    const tb_mesh_desc low = quad.desc(true);

    desc.msaa_samples = 3; // Invalid MSAA count
    REQUIRE(tb_bake_start(ctx.ctx, &low, nullptr, &desc, &job) == TB_ERR_INVALID_ARG);
}

TEST_CASE("Headless AO bake on open plane with JFA padding and PNG 16-bit output",
          "[bake][vulkan][ao]") {
    ContextGuard ctx;
    if (!init_test_context(ctx)) {
        SKIP("No Vulkan ICD available in this CI environment");
    }

    // Plane covering UV [0.15, 0.85]^2 -> leaves clear UV gutter around all edges
    TestMesh plane;
    plane.add_quad(0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.15f, 0.15f, 0.85f, 0.85f);
    const tb_mesh_desc low = plane.desc(true);

    const std::filesystem::path png_path =
        std::filesystem::temp_directory_path() / "turbobake_test_open_ao16.png";
    std::error_code ec;
    std::filesystem::remove(png_path, ec);

    const std::string png_str = png_path.string();

    tb_bake_desc desc{};
    desc.map_type = TB_MAP_AMBIENT_OCCLUSION;
    desc.width = 128;
    desc.height = 128;
    desc.samples_per_texel = 32;
    desc.msaa_samples = 4;
    desc.max_distance = 1.0f;
    desc.padding_pixels = 16;
    desc.output_format = TB_FORMAT_PNG_16;
    desc.output_path = png_str.c_str();

    JobGuard job;
    REQUIRE(tb_bake_start(ctx.ctx, &low, nullptr, &desc, &job.job) == TB_OK);
    REQUIRE(tb_bake_wait(job.job) == TB_OK);

    tb_job_status status{};
    REQUIRE(tb_bake_get_status(job.job, &status) == TB_OK);
    INFO("Error: " << status.error_message);
    REQUIRE(status.state == TB_JOB_COMPLETED);
    REQUIRE(status.error_code == TB_OK);
    REQUIRE(status.progress == Catch::Approx(1.0f));

    std::vector<float> pixels(static_cast<size_t>(desc.width) * desc.height * 4u, -1.0f);
    REQUIRE(tb_bake_get_pixels(job.job, pixels.data(), pixels.size()) == TB_OK);

    // Center pixel inside UV island must be fully unoccluded (AO ~ 1.0)
    const size_t center_idx = (64u * desc.width + 64u) * 4u;
    REQUIRE(pixels[center_idx + 0] >= 0.98f);
    REQUIRE(pixels[center_idx + 3] == Catch::Approx(1.0f));

    // Gutter pixel 6px outside UV island (u=0.15 -> x~19, so x=13 is 6px outside, within 16px JFA pad)
    const size_t pad_idx = (64u * desc.width + 13u) * 4u;
    REQUIRE(pixels[pad_idx + 0] >= 0.95f);
    REQUIRE(pixels[pad_idx + 3] == Catch::Approx(1.0f));

    // Verify 16-bit PNG file on disk
    REQUIRE(std::filesystem::exists(png_path));
    std::vector<unsigned char> decoded;
    unsigned png_w = 0;
    unsigned png_h = 0;
    const unsigned err = lodepng::decode(decoded, png_w, png_h, png_str, LCT_RGBA, 16);
    REQUIRE(err == 0);
    REQUIRE(png_w == desc.width);
    REQUIRE(png_h == desc.height);
    REQUIRE(decoded.size() == static_cast<size_t>(desc.width) * desc.height * 8u);

    // Check center pixel in 16-bit big-endian PNG is near 65535
    const size_t png_center = (64u * desc.width + 64u) * 8u;
    const uint16_t r16 =
        static_cast<uint16_t>((static_cast<uint16_t>(decoded[png_center]) << 8u) |
                              static_cast<uint16_t>(decoded[png_center + 1u]));
    REQUIRE(r16 >= 64000u);

    std::filesystem::remove(png_path, ec);
}

TEST_CASE("Headless AO bake detects real occlusion under a blocker", "[bake][vulkan][ao]") {
    ContextGuard ctx;
    if (!init_test_context(ctx)) {
        SKIP("No Vulkan ICD available in this CI environment");
    }

    // Ground plane on [0, 1]^2 mapped to UV [0.05, 0.95]^2
    TestMesh low_mesh;
    low_mesh.add_quad(0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.05f, 0.05f, 0.95f, 0.95f);

    // Scene mesh = ground plane + low roof covering right half (x in [0.5, 1.2], z = 0.05)
    TestMesh high_mesh = low_mesh;
    high_mesh.add_quad(0.5f, -0.2f, 1.2f, 1.2f, 0.05f, -1.0f, 0.0f, 0.0f, 0.0f, 0.0f);

    const tb_mesh_desc low = low_mesh.desc(true);
    const tb_mesh_desc high = high_mesh.desc(false);

    tb_bake_desc desc{};
    desc.map_type = TB_MAP_AMBIENT_OCCLUSION;
    desc.width = 128;
    desc.height = 128;
    desc.samples_per_texel = 64;
    desc.msaa_samples = 4;
    desc.max_distance = 1.0f;
    desc.cage_extrusion = 0.02f;
    desc.max_ray_distance = 0.2f;
    desc.padding_pixels = 8;

    JobGuard job;
    REQUIRE(tb_bake_start(ctx.ctx, &low, &high, &desc, &job.job) == TB_OK);
    REQUIRE(tb_bake_wait(job.job) == TB_OK);

    tb_job_status status{};
    REQUIRE(tb_bake_get_status(job.job, &status) == TB_OK);
    INFO("Error: " << status.error_message);
    REQUIRE(status.state == TB_JOB_COMPLETED);

    std::vector<float> pixels(static_cast<size_t>(desc.width) * desc.height * 4u, 0.0f);
    REQUIRE(tb_bake_get_pixels(job.job, pixels.data(), pixels.size()) == TB_OK);

    // Open left side (x ~ 0.15 -> u ~ 0.185 -> px ~ 24, py = 64)
    const float open_ao = pixels[(64u * desc.width + 24u) * 4u];
    // Covered right side (x ~ 0.85 -> u ~ 0.815 -> px ~ 104, py = 64)
    const float covered_ao = pixels[(64u * desc.width + 104u) * 4u];

    INFO("open_ao = " << open_ao << ", covered_ao = " << covered_ao);
    REQUIRE(open_ao > 0.75f);
    REQUIRE(covered_ao < 0.35f);
    REQUIRE(open_ao > covered_ao + 0.4f);
}

TEST_CASE("Asynchronous bake job cancellation is clean and safe", "[bake][vulkan][async]") {
    ContextGuard ctx;
    if (!init_test_context(ctx)) {
        SKIP("No Vulkan ICD available in this CI environment");
    }

    TestMesh plane;
    plane.add_quad(0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.05f, 0.05f, 0.95f, 0.95f);
    const tb_mesh_desc low = plane.desc(true);

    tb_bake_desc desc{};
    desc.map_type = TB_MAP_AMBIENT_OCCLUSION;
    desc.width = 512;
    desc.height = 512;
    desc.samples_per_texel = 64;
    desc.msaa_samples = 4;
    desc.max_distance = 1.0f;
    desc.padding_pixels = 16;

    JobGuard job;
    REQUIRE(tb_bake_start(ctx.ctx, &low, nullptr, &desc, &job.job) == TB_OK);
    REQUIRE(tb_bake_cancel(job.job) == TB_OK);
    REQUIRE(tb_bake_wait(job.job) == TB_OK);

    tb_job_status status{};
    REQUIRE(tb_bake_get_status(job.job, &status) == TB_OK);
    REQUIRE((status.state == TB_JOB_CANCELLED || status.state == TB_JOB_COMPLETED));
}
