#include "turbobake_c.h"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstdlib>
#include <cstring>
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

struct SceneGuard {
    tb_bake_scene* scene = nullptr;
    ~SceneGuard() { tb_scene_destroy(scene); }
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

struct ProTestMesh {
    std::vector<float> positions;
    std::vector<float> normals;
    std::vector<float> uvs;
    std::vector<uint32_t> indices;
    std::vector<uint32_t> face_material_ids;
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
                  uint32_t mat_id = 0) {
        const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
        nx /= len;
        ny /= len;
        nz /= len;
        const uint32_t base = static_cast<uint32_t>(positions.size() / 3u);
        const float pts[4][3] = {{x0, y0, z}, {x1, y0, z}, {x1, y1, z}, {x0, y1, z}};
        const float uv_pts[4][2] = {{u0, v0}, {u1, v0}, {u1, v1}, {u0, v1}};
        for (int i = 0; i < 4; ++i) {
            positions.insert(positions.end(), pts[i], pts[i] + 3);
            normals.push_back(nx);
            normals.push_back(ny);
            normals.push_back(nz);
            uvs.insert(uvs.end(), uv_pts[i], uv_pts[i] + 2);
        }
        indices.push_back(base + 0u);
        indices.push_back(base + 1u);
        indices.push_back(base + 2u);
        indices.push_back(base + 0u);
        indices.push_back(base + 2u);
        indices.push_back(base + 3u);
        face_material_ids.push_back(mat_id);
        face_material_ids.push_back(mat_id);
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
        d.material_colors = material_colors.empty() ? nullptr : material_colors.data();
        d.material_color_count = static_cast<uint32_t>(material_colors.size() / 3u);
        return d;
    }
};

} // namespace

TEST_CASE("Persistent GPU BakeScene renders multiple fast previews without rebuilding BVH",
          "[bake][vulkan][preview]") {
    ContextGuard ctx;
    if (!init_test_context(ctx)) {
        SKIP("No Vulkan ICD available in this CI environment");
    }

    ProTestMesh low_mesh;
    low_mesh.add_quad(0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.1f, 0.1f, 0.9f, 0.9f);

    ProTestMesh high_mesh;
    high_mesh.add_quad(-0.1f, -0.1f, 1.1f, 1.1f, 0.025f, 0.0f, 0.5f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f);

    const tb_mesh_desc low = low_mesh.desc(true);
    const tb_mesh_desc high = high_mesh.desc(false);

    SceneGuard scene;
    REQUIRE(tb_scene_create(ctx.ctx, &low, &high, &scene.scene) == TB_OK);

    tb_bake_desc desc{};
    desc.width = 64;
    desc.height = 64;
    desc.samples_per_texel = 8;
    desc.msaa_samples = 1;
    desc.cage_extrusion = 0.05f;
    desc.max_ray_distance = 0.2f;
    desc.padding_pixels = 4;

    std::vector<float> buf(64u * 64u * 4u, 0.0f);
    double ms = -1.0;

    // 1. OpenGL Normal preview
    desc.map_type = TB_MAP_NORMAL_TANGENT;
    desc.normal_space = TB_NORMAL_OPENGL;
    REQUIRE(tb_scene_render_preview(scene.scene, &desc, buf.data(), buf.size(), &ms) == TB_OK);
    REQUIRE(ms >= 0.0);
    const float gl_g = buf[(32u * 64u + 32u) * 4u + 1u];
    REQUIRE(gl_g > 0.65f);

    // 2. DirectX Normal preview on SAME cached scene
    desc.normal_space = TB_NORMAL_DIRECTX;
    REQUIRE(tb_scene_render_preview(scene.scene, &desc, buf.data(), buf.size(), &ms) == TB_OK);
    const float dx_g = buf[(32u * 64u + 32u) * 4u + 1u];
    REQUIRE(dx_g == Catch::Approx(1.0f - gl_g).margin(0.01f));

    // 3. Height Map preview on SAME cached scene (z = +0.025 with cage = 0.05 -> height = 0.5 + 0.5 * 0.5 = 0.75)
    desc.map_type = TB_MAP_HEIGHT;
    REQUIRE(tb_scene_render_preview(scene.scene, &desc, buf.data(), buf.size(), &ms) == TB_OK);
    const float h_val = buf[(32u * 64u + 32u) * 4u + 0u];
    REQUIRE(h_val == Catch::Approx(0.75f).margin(0.02f));
}

TEST_CASE("Channel Packing (ORM / ACH) and per-channel invert mask with JFA alpha preservation",
          "[bake][vulkan][pack]") {
    ContextGuard ctx;
    if (!init_test_context(ctx)) {
        SKIP("No Vulkan ICD available in this CI environment");
    }

    ProTestMesh low_mesh;
    low_mesh.add_quad(0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.15f, 0.15f, 0.85f, 0.85f);

    ProTestMesh high_mesh;
    high_mesh.material_colors = {0.2f, 0.8f, 0.4f};
    high_mesh.add_quad(-0.1f, -0.1f, 1.1f, 1.1f, 0.025f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f,
                       0);

    const tb_mesh_desc low = low_mesh.desc(true);
    const tb_mesh_desc high = high_mesh.desc(false);

    SceneGuard scene;
    REQUIRE(tb_scene_create(ctx.ctx, &low, &high, &scene.scene) == TB_OK);

    // Pack: R = AO (~1.0), G = Material ID G (0.8), B = Height (0.75), A = Material ID R (0.2)
    tb_bake_desc desc{};
    desc.map_type = TB_MAP_CHANNEL_PACK;
    desc.width = 64;
    desc.height = 64;
    desc.samples_per_texel = 16;
    desc.msaa_samples = 4;
    desc.max_distance = 1.0f;
    desc.cage_extrusion = 0.05f;
    desc.max_ray_distance = 0.2f;
    desc.padding_pixels = 8;
    desc.channel_r = TB_CHAN_AMBIENT_OCCLUSION;
    desc.channel_g = TB_CHAN_MATERIAL_ID_G;
    desc.channel_b = TB_CHAN_HEIGHT;
    desc.channel_a = TB_CHAN_MATERIAL_ID_R;
    desc.channel_invert_mask = 0u;

    std::vector<float> pix(64u * 64u * 4u, 0.0f);
    {
        JobGuard job;
        REQUIRE(tb_scene_bake_start(scene.scene, &desc, &job.job) == TB_OK);
        REQUIRE(tb_bake_wait(job.job) == TB_OK);
        REQUIRE(tb_bake_get_pixels(job.job, pix.data(), pix.size()) == TB_OK);
    }

    const size_t cidx = (32u * 64u + 32u) * 4u;
    REQUIRE(pix[cidx + 0] >= 0.95f);
    REQUIRE(pix[cidx + 1] == Catch::Approx(0.8f).margin(0.02f));
    REQUIRE(pix[cidx + 2] == Catch::Approx(0.75f).margin(0.02f));
    REQUIRE(pix[cidx + 3] == Catch::Approx(0.2f).margin(0.02f));

    // Verify JFA padded gutter pixel preserves Alpha = 0.2 (not overwritten with 1.0!)
    const size_t pad_idx = (32u * 64u + 5u) * 4u;
    REQUIRE(pix[pad_idx + 1] == Catch::Approx(0.8f).margin(0.02f));
    REQUIRE(pix[pad_idx + 3] == Catch::Approx(0.2f).margin(0.02f));

    // Re-run with R and B inverted (mask = 0b0101 = 5)
    desc.channel_invert_mask = 5u;
    std::vector<float> pix_inv(64u * 64u * 4u, 0.0f);
    REQUIRE(tb_scene_render_preview(scene.scene, &desc, pix_inv.data(), pix_inv.size(), nullptr) ==
            TB_OK);
    REQUIRE(pix_inv[cidx + 0] == Catch::Approx(1.0f - pix[cidx + 0]).margin(0.05f));
    REQUIRE(pix_inv[cidx + 2] == Catch::Approx(0.25f).margin(0.02f));
}

TEST_CASE("Paint Offset modulates cage extrusion locally per texel", "[bake][vulkan][offset]") {
    ContextGuard ctx;
    if (!init_test_context(ctx)) {
        SKIP("No Vulkan ICD available in this CI environment");
    }

    // Low-poly at z = 0 with BLUE self-color
    ProTestMesh low_mesh;
    low_mesh.material_colors = {0.0f, 0.0f, 1.0f};
    low_mesh.add_quad(0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.05f, 0.05f, 0.95f, 0.95f,
                      0);

    // High-poly at z = 0.08 with RED color
    ProTestMesh high_mesh;
    high_mesh.material_colors = {1.0f, 0.0f, 0.0f};
    high_mesh.add_quad(-0.1f, -0.1f, 1.1f, 1.1f, 0.08f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f,
                       0);

    const tb_mesh_desc low = low_mesh.desc(true);
    const tb_mesh_desc high = high_mesh.desc(false);

    SceneGuard scene;
    REQUIRE(tb_scene_create(ctx.ctx, &low, &high, &scene.scene) == TB_OK);

    // Offset mask (32x32): left half = 0.2 (0.4x * 0.05 = 0.02 < 0.08 -> miss -> BLUE),
    //                      right half = 1.0 (2.0x * 0.05 = 0.10 > 0.08 -> hit -> RED)
    std::vector<float> offset_mask(32u * 32u, 0.2f);
    for (uint32_t y = 0; y < 32u; ++y) {
        for (uint32_t x = 16u; x < 32u; ++x) {
            offset_mask[y * 32u + x] = 1.0f;
        }
    }

    tb_bake_desc desc{};
    desc.map_type = TB_MAP_MATERIAL_ID;
    desc.width = 64;
    desc.height = 64;
    desc.samples_per_texel = 1;
    desc.msaa_samples = 1;
    desc.cage_extrusion = 0.05f;
    desc.max_ray_distance = 0.02f;
    desc.offset_map = offset_mask.data();
    desc.offset_width = 32;
    desc.offset_height = 32;

    std::vector<float> pix(64u * 64u * 4u, 0.0f);
    REQUIRE(tb_scene_render_preview(scene.scene, &desc, pix.data(), pix.size(), nullptr) == TB_OK);

    // Left pixel (x = 16, y = 32): missed high-poly -> Blue self-color (0, 0, 1)
    const size_t left_idx = (32u * 64u + 16u) * 4u;
    REQUIRE(pix[left_idx + 0] < 0.1f);
    REQUIRE(pix[left_idx + 2] > 0.9f);

    // Right pixel (x = 48, y = 32): hit high-poly -> Red (1, 0, 0)
    const size_t right_idx = (32u * 64u + 48u) * 4u;
    REQUIRE(pix[right_idx + 0] > 0.9f);
    REQUIRE(pix[right_idx + 2] < 0.1f);
}

TEST_CASE("Paint Skew blends projection direction between cage normal and orthogonal normal",
          "[bake][vulkan][skew]") {
    ContextGuard ctx;
    if (!init_test_context(ctx)) {
        SKIP("No Vulkan ICD available in this CI environment");
    }

    // Low-poly L-corner: top face (z=0, x in [0,1], normal +Z) + vertical wall (x=1, z in [-1,0], normal +X)
    // At x=1 edge, averaged cage_n tilts toward +X/+Z (~45 deg), while top face n_low is strictly +Z!
    ProTestMesh low_mesh;
    low_mesh.material_colors = {0.5f, 0.5f, 0.5f};
    // Top quad mapped to UV [0.05, 0.95]^2
    low_mesh.add_quad(0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.05f, 0.05f, 0.95f, 0.95f,
                      0);
    // Vertical wall at x=1 mapped outside [0,1] UV (so it only influences averaged cage_n at x=1!)
    {
        const uint32_t base = static_cast<uint32_t>(low_mesh.positions.size() / 3u);
        const float pts[4][3] = {
            {1.0f, 0.0f, -1.0f},
            {1.0f, 1.0f, -1.0f},
            {1.0f, 1.0f, 0.0f},
            {1.0f, 0.0f, 0.0f},
        };
        for (int i = 0; i < 4; ++i) {
            low_mesh.positions.insert(low_mesh.positions.end(), pts[i], pts[i] + 3);
            low_mesh.normals.push_back(1.0f);
            low_mesh.normals.push_back(0.0f);
            low_mesh.normals.push_back(0.0f);
            low_mesh.uvs.push_back(2.0f);
            low_mesh.uvs.push_back(2.0f);
        }
        low_mesh.indices.push_back(base + 0u);
        low_mesh.indices.push_back(base + 1u);
        low_mesh.indices.push_back(base + 2u);
        low_mesh.indices.push_back(base + 0u);
        low_mesh.indices.push_back(base + 2u);
        low_mesh.indices.push_back(base + 3u);
        low_mesh.face_material_ids.push_back(0u);
        low_mesh.face_material_ids.push_back(0u);
    }

    // High-poly at z = 0.2:
    //   x in [0.0, 1.0] -> BLUE (hit by straight +Z orthogonal ray from x=0.95)
    //   x in [1.02, 2.0] -> RED (hit by skewed +X/+Z cage ray from x=0.95!)
    ProTestMesh high_mesh;
    high_mesh.material_colors = {
        0.0f, 0.0f, 1.0f, // mat 0 = Blue (orthogonal)
        1.0f, 0.0f, 0.0f, // mat 1 = Red (skewed)
    };
    high_mesh.add_quad(0.0f, -0.2f, 1.0f, 1.2f, 0.2f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0);
    high_mesh.add_quad(1.02f, -0.2f, 2.0f, 1.2f, 0.2f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1);

    const tb_mesh_desc low = low_mesh.desc(true);
    const tb_mesh_desc high = high_mesh.desc(false);

    SceneGuard scene;
    REQUIRE(tb_scene_create(ctx.ctx, &low, &high, &scene.scene) == TB_OK);

    // Test pixel near x=0.95 edge: u = 0.05 + 0.9 * 0.95 = 0.905 -> px = 58
    const size_t edge_idx = (32u * 64u + 58u) * 4u;

    tb_bake_desc desc{};
    desc.map_type = TB_MAP_MATERIAL_ID;
    desc.width = 64;
    desc.height = 64;
    desc.samples_per_texel = 1;
    desc.msaa_samples = 1;
    desc.cage_extrusion = 0.4f;
    desc.max_ray_distance = 0.6f;

    // 1. skew = 0.0 (cage normal) -> ray skews into x > 1.02 -> RED
    std::vector<float> skew_zero(16u * 16u, 0.0f);
    desc.skew_map = skew_zero.data();
    desc.skew_width = 16;
    desc.skew_height = 16;
    std::vector<float> pix_cage(64u * 64u * 4u, 0.0f);
    REQUIRE(tb_scene_render_preview(scene.scene, &desc, pix_cage.data(), pix_cage.size(), nullptr) ==
            TB_OK);
    REQUIRE(pix_cage[edge_idx + 0] > 0.9f); // Red

    // 2. skew = 1.0 (orthogonal normal) -> ray goes straight +Z -> BLUE
    std::vector<float> skew_one(16u * 16u, 1.0f);
    desc.skew_map = skew_one.data();
    std::vector<float> pix_ortho(64u * 64u * 4u, 0.0f);
    REQUIRE(tb_scene_render_preview(scene.scene, &desc, pix_ortho.data(), pix_ortho.size(),
                                    nullptr) == TB_OK);
    REQUIRE(pix_ortho[edge_idx + 2] > 0.9f); // Blue
}
