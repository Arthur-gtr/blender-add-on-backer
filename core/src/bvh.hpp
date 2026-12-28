#pragma once

#include "turbobake_c.h"

#include <glm/vec3.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace tb {

struct OwnedMesh {
    std::vector<float> positions;          // vertex_count * 3
    std::vector<float> normals;            // vertex_count * 3
    std::vector<float> uvs;                // vertex_count * 2 (optional for high-poly)
    std::vector<uint32_t> indices;         // tri_count * 3
    std::vector<uint32_t> face_material_ids; // optional: tri_count
    std::vector<uint32_t> face_group_ids;    // optional: tri_count
    std::vector<float> material_colors;      // optional: mat_count * 3 RGB
    uint32_t vertex_count = 0;

    [[nodiscard]] bool empty() const noexcept {
        return vertex_count == 0 || indices.size() < 3;
    }
};

tb_result copy_mesh_desc(const tb_mesh_desc& desc,
                         bool require_uvs,
                         OwnedMesh& out_mesh,
                         std::string& out_error);

struct GpuBvhNode {
    float aabb_min[3];
    uint32_t left_or_first;
    float aabb_max[3];
    uint32_t tri_count;
};
static_assert(sizeof(GpuBvhNode) == 32, "GpuBvhNode must match std430 layout (32 bytes)");

struct GpuSceneTri {
    float v0[4]; // xyz = v0, w = uint bits group_id
    float e1[4];
    float e2[4];
};
static_assert(sizeof(GpuSceneTri) == 48, "GpuSceneTri must match std430 layout (48 bytes)");

struct GpuSceneTriNormals {
    float n0[4]; // xyz = n0, w = material color R
    float n1[4]; // xyz = n1, w = material color G
    float n2[4]; // xyz = n2, w = material color B
};
static_assert(sizeof(GpuSceneTriNormals) == 48,
              "GpuSceneTriNormals must match std430 layout (48 bytes)");

struct GpuLowPolyTri {
    float uv0_uv1[4];       // xy = uv0, zw = uv1
    float uv2_group_pad[4]; // xy = uv2, z = uint bits group_id, w = 0
    float p0[4];            // xyz = p0, w = self material color R
    float p1[4];            // xyz = p1, w = self material color G
    float p2[4];            // xyz = p2, w = self material color B
    float n0[4];            // shading normal 0
    float n1[4];            // shading normal 1
    float n2[4];            // shading normal 2
    float cage_n0[4];       // watertight averaged cage normal 0
    float cage_n1[4];       // watertight averaged cage normal 1
    float cage_n2[4];       // watertight averaged cage normal 2
    float t0[4];            // MikkTSpace tangent 0 (xyz, sign)
    float t1[4];            // MikkTSpace tangent 1 (xyz, sign)
    float t2[4];            // MikkTSpace tangent 2 (xyz, sign)
};
static_assert(sizeof(GpuLowPolyTri) == 224, "GpuLowPolyTri must match std430 layout (224 bytes)");

struct SceneBvhResult {
    std::vector<GpuBvhNode> nodes;
    std::vector<GpuSceneTri> tris;
    std::vector<GpuSceneTriNormals> tri_normals;
    glm::vec3 bbox_min{0.0f};
    glm::vec3 bbox_max{0.0f};
    float bbox_diag = 1.0f;
};

struct UvBvhResult {
    std::vector<GpuBvhNode> nodes;
    std::vector<GpuLowPolyTri> low_tris;
};

SceneBvhResult build_scene_bvh(const OwnedMesh& mesh);
UvBvhResult build_uv_bvh(const OwnedMesh& low_poly);

} // namespace tb
