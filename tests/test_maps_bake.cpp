#include "turbobake_c.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <tinyexr.h>

#include <cmath>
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

struct RichTestMesh {
    std::vector<float> positions;
    std::vector<float> normals;
    std::vector<float> uvs;
    std::vector<uint32_t> indices;
    std::vector<uint32_t> face_material_ids;
    std::vector<uint32_t> face_group_ids;
    std::vector<float> material_colors;

    void add_quad(float x0,
                  float y0,
                  float x1,
                  float y1,
                  float z,
                  float nx,
                  float ny,
                  float nz,
                  float u0,
                  float v0,
                  float u1,
                  float v1,
                  uint32_t mat_id = 0,
                  uint32_t group_id = 0) {
        const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
        nx /= len;
        ny /= len;
        nz /= len;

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
            normals.push_back(nx);
            normals.push_back(ny);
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

        face_material_ids.push_back(mat_id);
        face_material_ids.push_back(mat_id);
        face_group_ids.push_back(group_id);
        face_group_ids.push_back(group_id);
    }

    void add_tri(const float p0[3],
                 const float p1[3],
                 const float p2[3],
                 const float n0[3],
                 const float n1[3],
                 const float n2[3],
                 const float uv0[2],
                 const float uv1[2],
                 const float uv2[2],
                 uint32_t mat_id = 0,
                 uint32_t group_id = 0) {
        const uint32_t base = static_cast<uint32_t>(positions.size() / 3u);
        const float* ps[3] = {p0, p1, p2};
        const float* ns[3] = {n0, n1, n2};
        const float* uvs_in[3] = {uv0, uv1, uv2};
        for (int i = 0; i < 3; ++i) {
            positions.insert(positions.end(), ps[i], ps[i] + 3);
            normals.insert(normals.end(), ns[i], ns[i] + 3);
            uvs.insert(uvs.end(), uvs_in[i], uvs_in[i] + 2);
        }
        indices.push_back(base + 0u);
        indices.push_back(base + 1u);
        indices.push_back(base + 2u);
        face_material_ids.push_back(mat_id);
        face_group_ids.push_back(group_id);
    }

    tb_mesh_desc desc(bool include_uvs = true) const {
        tb_mesh_desc d{};
        d.positions = positions.data();
        d.normals = normals.data();
        d.uvs = include_uvs ? uvs.data() : nullptr;
        d.indices = indices.data();
        d.vertex_count = static_cast<uint32_t>(positions.size() / 3u);
        d.index_count = static_cast<uint32_t>(indices.size());
        d.face_material_ids = face_material_ids.empty() ? nullptr : face_material_ids.data();
        d.face_group_ids = face_group_ids.empty() ? nullptr : face_group_ids.data();
        d.material_colors = material_colors.empty() ? nullptr : material_colors.data();
        d.material_color_count = static_cast<uint32_t>(material_colors.size() / 3u);
        return d;
    }
};

} // namespace

TEST_CASE("MikkTSpace Normal Map: OpenGL (+Y) vs DirectX (-Y) and EXR 32-bit export",
          "[bake][vulkan][normal][exr]") {
    ContextGuard ctx;
    if (!init_test_context(ctx)) {
        SKIP("No Vulkan ICD available in this CI environment");
    }

    // Flat low-poly quad on XY plane (N = +Z, +U = +X, +V = +Y)
    RichTestMesh low_mesh;
    low_mesh.add_quad(0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.1f, 0.1f, 0.9f, 0.9f);

    // High-poly quad tilted toward +Y: normal = normalize(0, 0.5, 1.0)
    RichTestMesh high_mesh;
    high_mesh.add_quad(-0.1f, -0.1f, 1.1f, 1.1f, 0.01f, 0.0f, 0.5f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f);

    const tb_mesh_desc low = low_mesh.desc(true);
    const tb_mesh_desc high = high_mesh.desc(false);

    const std::filesystem::path exr_path =
        std::filesystem::temp_directory_path() / "turbobake_test_normal32.exr";
    std::error_code ec;
    std::filesystem::remove(exr_path, ec);
    const std::string exr_str = exr_path.string();

    // 1. OpenGL (+Y) + EXR 32-bit save
    tb_bake_desc desc{};
    desc.map_type = TB_MAP_NORMAL_TANGENT;
    desc.width = 64;
    desc.height = 64;
    desc.samples_per_texel = 1;
    desc.msaa_samples = 4;
    desc.cage_extrusion = 0.05f;
    desc.max_ray_distance = 0.2f;
    desc.padding_pixels = 8;
    desc.normal_space = TB_NORMAL_OPENGL;
    desc.output_format = TB_FORMAT_EXR_32;
    desc.output_path = exr_str.c_str();

    std::vector<float> gl_pixels(64u * 64u * 4u, 0.0f);
    {
        JobGuard job;
        REQUIRE(tb_bake_start(ctx.ctx, &low, &high, &desc, &job.job) == TB_OK);
        REQUIRE(tb_bake_wait(job.job) == TB_OK);
        tb_job_status st{};
        REQUIRE(tb_bake_get_status(job.job, &st) == TB_OK);
        INFO("Error: " << st.error_message);
        REQUIRE(st.state == TB_JOB_COMPLETED);
        REQUIRE(tb_bake_get_pixels(job.job, gl_pixels.data(), gl_pixels.size()) == TB_OK);
    }

    // 2. DirectX (-Y)
    desc.normal_space = TB_NORMAL_DIRECTX;
    desc.output_path = nullptr;
    std::vector<float> dx_pixels(64u * 64u * 4u, 0.0f);
    {
        JobGuard job;
        REQUIRE(tb_bake_start(ctx.ctx, &low, &high, &desc, &job.job) == TB_OK);
        REQUIRE(tb_bake_wait(job.job) == TB_OK);
        tb_job_status st{};
        REQUIRE(tb_bake_get_status(job.job, &st) == TB_OK);
        REQUIRE(st.state == TB_JOB_COMPLETED);
        REQUIRE(tb_bake_get_pixels(job.job, dx_pixels.data(), dx_pixels.size()) == TB_OK);
    }

    const size_t cidx = (32u * 64u + 32u) * 4u;
    const float gl_r = gl_pixels[cidx + 0];
    const float gl_g = gl_pixels[cidx + 1];
    const float gl_b = gl_pixels[cidx + 2];
    const float dx_r = dx_pixels[cidx + 0];
    const float dx_g = dx_pixels[cidx + 1];
    const float dx_b = dx_pixels[cidx + 2];

    INFO("OpenGL RGB = (" << gl_r << ", " << gl_g << ", " << gl_b << ")");
    INFO("DirectX RGB = (" << dx_r << ", " << dx_g << ", " << dx_b << ")");

    REQUIRE(gl_r == Catch::Approx(0.5f).margin(0.02f));
    REQUIRE(gl_g > 0.65f);
    REQUIRE(gl_b > 0.85f);

    REQUIRE(dx_r == Catch::Approx(0.5f).margin(0.02f));
    REQUIRE(dx_g < 0.35f);
    REQUIRE(dx_b == Catch::Approx(gl_b).margin(0.01f));
    REQUIRE(dx_g == Catch::Approx(1.0f - gl_g).margin(0.01f));

    // Verify 32-bit EXR file on disk
    REQUIRE(std::filesystem::exists(exr_path));
    float* exr_rgba = nullptr;
    int exr_w = 0;
    int exr_h = 0;
    const char* exr_err = nullptr;
    const int load_ret = LoadEXR(&exr_rgba, &exr_w, &exr_h, exr_str.c_str(), &exr_err);
    REQUIRE(load_ret == TINYEXR_SUCCESS);
    REQUIRE(exr_w == 64);
    REQUIRE(exr_h == 64);
    REQUIRE(exr_rgba != nullptr);
    const size_t exr_cidx = (32u * 64u + 32u) * 4u;
    REQUIRE(exr_rgba[exr_cidx + 1] == Catch::Approx(gl_g).margin(1e-4f));
    std::free(exr_rgba);
    std::filesystem::remove(exr_path, ec);
}

TEST_CASE("Curvature Map distinguishes convex ridge from concave valley",
          "[bake][vulkan][curvature]") {
    ContextGuard ctx;
    if (!init_test_context(ctx)) {
        SKIP("No Vulkan ICD available in this CI environment");
    }

    // Flat low-poly strip x in [0, 2], y in [0, 1], UV [0.05, 0.95]
    RichTestMesh low_mesh;
    low_mesh.add_quad(0.0f, 0.0f, 2.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.05f, 0.05f, 0.95f, 0.95f);

    // High-poly: convex ridge at x=0.5 (z peaks at +0.15), concave valley at x=1.5 (z dips at -0.15)
    RichTestMesh high_mesh;
    auto add_slope_quad = [&](float xa, float za, float xb, float zb) {
        const float dx = xb - xa;
        const float dz = zb - za;
        // Outward normal for slope (dx, 0, dz) crossed with (0, 1, 0) -> (-dz, 0, dx)
        const float len = std::sqrt(dz * dz + dx * dx);
        const float n[3] = {-dz / len, 0.0f, dx / len};
        const float p0[3] = {xa, -0.2f, za};
        const float p1[3] = {xb, -0.2f, zb};
        const float p2[3] = {xb, 1.2f, zb};
        const float p3[3] = {xa, 1.2f, za};
        const float uv0[2] = {0.0f, 0.0f};
        high_mesh.add_tri(p0, p1, p2, n, n, n, uv0, uv0, uv0);
        high_mesh.add_tri(p0, p2, p3, n, n, n, uv0, uv0, uv0);
    };
    add_slope_quad(0.0f, 0.0f, 0.5f, 0.15f);   // rising to ridge
    add_slope_quad(0.5f, 0.15f, 1.0f, 0.0f);   // falling from ridge
    add_slope_quad(1.0f, 0.0f, 1.5f, -0.15f);  // falling into valley
    add_slope_quad(1.5f, -0.15f, 2.0f, 0.0f);  // rising out of valley

    const tb_mesh_desc low = low_mesh.desc(true);
    const tb_mesh_desc high = high_mesh.desc(false);

    tb_bake_desc desc{};
    desc.map_type = TB_MAP_CURVATURE;
    desc.width = 128;
    desc.height = 64;
    desc.samples_per_texel = 1;
    desc.msaa_samples = 4;
    desc.cage_extrusion = 0.25f;
    desc.max_ray_distance = 0.6f;
    desc.curvature_radius = 0.08f;
    desc.curvature_strength = 2.0f;
    desc.padding_pixels = 4;

    JobGuard job;
    REQUIRE(tb_bake_start(ctx.ctx, &low, &high, &desc, &job.job) == TB_OK);
    REQUIRE(tb_bake_wait(job.job) == TB_OK);

    tb_job_status st{};
    REQUIRE(tb_bake_get_status(job.job, &st) == TB_OK);
    INFO("Error: " << st.error_message);
    REQUIRE(st.state == TB_JOB_COMPLETED);

    std::vector<float> pixels(128u * 64u * 4u, 0.0f);
    REQUIRE(tb_bake_get_pixels(job.job, pixels.data(), pixels.size()) == TB_OK);

    // Ridge at x = 0.5 -> u = 0.05 + 0.9 * 0.25 = 0.275 -> px ~ 35
    // Valley at x = 1.5 -> u = 0.05 + 0.9 * 0.75 = 0.725 -> px ~ 93
    const float ridge_val = pixels[(32u * 128u + 35u) * 4u];
    const float valley_val = pixels[(32u * 128u + 93u) * 4u];

    INFO("ridge_val = " << ridge_val << ", valley_val = " << valley_val);
    REQUIRE(ridge_val > 0.55f);
    REQUIRE(valley_val < 0.45f);
}

TEST_CASE("Material ID Map and Match by Mesh Name (group isolation)",
          "[bake][vulkan][material_id][groups]") {
    ContextGuard ctx;
    if (!init_test_context(ctx)) {
        SKIP("No Vulkan ICD available in this CI environment");
    }

    // Low-poly quad belongs to group 0
    RichTestMesh low_mesh;
    low_mesh.add_quad(0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.1f, 0.1f, 0.9f, 0.9f, 0, 0);

    // High-poly has:
    // - Group 0 at z = 0.01 (Material 0 = RED)
    // - Group 1 blocker closer to cage at z = 0.03 (Material 1 = GREEN)
    RichTestMesh high_mesh;
    high_mesh.material_colors = {
        1.0f, 0.0f, 0.0f, // mat 0 = Red
        0.0f, 1.0f, 0.0f, // mat 1 = Green
    };
    high_mesh.add_quad(-0.1f, -0.1f, 1.1f, 1.1f, 0.01f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f,
                       0 /*mat*/, 0 /*group*/);
    high_mesh.add_quad(-0.1f, -0.1f, 1.1f, 1.1f, 0.03f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f,
                       1 /*mat*/, 1 /*group*/);

    const tb_mesh_desc low = low_mesh.desc(true);
    const tb_mesh_desc high = high_mesh.desc(false);

    tb_bake_desc desc{};
    desc.map_type = TB_MAP_MATERIAL_ID;
    desc.width = 64;
    desc.height = 64;
    desc.samples_per_texel = 1;
    desc.msaa_samples = 1;
    desc.cage_extrusion = 0.06f;
    desc.max_ray_distance = 0.2f;
    desc.padding_pixels = 4;

    // 1. match_by_group = 0 -> hits closer Group 1 (GREEN)
    desc.match_by_group = 0;
    std::vector<float> pix_unmatched(64u * 64u * 4u, 0.0f);
    {
        JobGuard job;
        REQUIRE(tb_bake_start(ctx.ctx, &low, &high, &desc, &job.job) == TB_OK);
        REQUIRE(tb_bake_wait(job.job) == TB_OK);
        REQUIRE(tb_bake_get_pixels(job.job, pix_unmatched.data(), pix_unmatched.size()) == TB_OK);
    }

    // 2. match_by_group = 1 -> ignores Group 1 and hits Group 0 (RED)
    desc.match_by_group = 1;
    std::vector<float> pix_matched(64u * 64u * 4u, 0.0f);
    {
        JobGuard job;
        REQUIRE(tb_bake_start(ctx.ctx, &low, &high, &desc, &job.job) == TB_OK);
        REQUIRE(tb_bake_wait(job.job) == TB_OK);
        REQUIRE(tb_bake_get_pixels(job.job, pix_matched.data(), pix_matched.size()) == TB_OK);
    }

    const size_t cidx = (32u * 64u + 32u) * 4u;
    // Unmatched -> Green (0, 1, 0)
    REQUIRE(pix_unmatched[cidx + 0] == Catch::Approx(0.0f).margin(0.01f));
    REQUIRE(pix_unmatched[cidx + 1] == Catch::Approx(1.0f).margin(0.01f));
    REQUIRE(pix_unmatched[cidx + 2] == Catch::Approx(0.0f).margin(0.01f));

    // Matched -> Red (1, 0, 0)
    REQUIRE(pix_matched[cidx + 0] == Catch::Approx(1.0f).margin(0.01f));
    REQUIRE(pix_matched[cidx + 1] == Catch::Approx(0.0f).margin(0.01f));
    REQUIRE(pix_matched[cidx + 2] == Catch::Approx(0.0f).margin(0.01f));
}
