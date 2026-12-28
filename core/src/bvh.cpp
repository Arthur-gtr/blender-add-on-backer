#include "bvh.hpp"
#include "tangents.hpp"

#include <glm/geometric.hpp>
#include <glm/vec2.hpp>
#include <glm/vec4.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>

namespace tb {

namespace {

constexpr uint32_t kNumBins = 16;
constexpr uint32_t kMaxLeafTris = 4;
constexpr uint32_t kMaxBvhDepth = 56;

struct Aabb {
    glm::vec3 bmin{std::numeric_limits<float>::max()};
    glm::vec3 bmax{std::numeric_limits<float>::lowest()};

    void grow(const glm::vec3& p) {
        bmin = glm::min(bmin, p);
        bmax = glm::max(bmax, p);
    }

    void grow(const Aabb& other) {
        bmin = glm::min(bmin, other.bmin);
        bmax = glm::max(bmax, other.bmax);
    }

    [[nodiscard]] float half_area() const {
        const glm::vec3 e = glm::max(bmax - bmin, glm::vec3(0.0f));
        return e.x * e.y + e.y * e.z + e.z * e.x;
    }

    [[nodiscard]] float area_2d() const {
        const glm::vec3 e = glm::max(bmax - bmin, glm::vec3(0.0f));
        return e.x * e.y;
    }
};

struct PrimInfo {
    Aabb bounds;
    glm::vec3 centroid{0.0f};
    uint32_t src_index = 0;
};

struct Bin {
    Aabb bounds;
    uint32_t count = 0;
};

glm::vec3 hsv_to_rgb(float h, float s, float v) {
    const float hh = std::fmod(h, 1.0f) * 6.0f;
    const int i = static_cast<int>(std::floor(hh)) % 6;
    const float f = hh - std::floor(hh);
    const float p = v * (1.0f - s);
    const float q = v * (1.0f - s * f);
    const float t = v * (1.0f - s * (1.0f - f));
    switch (i) {
        case 0: return glm::vec3(v, t, p);
        case 1: return glm::vec3(q, v, p);
        case 2: return glm::vec3(p, v, t);
        case 3: return glm::vec3(p, q, v);
        case 4: return glm::vec3(t, p, v);
        default: return glm::vec3(v, p, q);
    }
}

glm::vec3 resolve_material_color(const OwnedMesh& mesh, uint32_t mat_id) {
    const size_t color_count = mesh.material_colors.size() / 3u;
    if (mat_id < color_count) {
        const size_t base = static_cast<size_t>(mat_id) * 3u;
        return glm::vec3(mesh.material_colors[base + 0], mesh.material_colors[base + 1],
                         mesh.material_colors[base + 2]);
    }
    // Deterministic high-contrast Golden Ratio palette
    const float hue = std::fmod(0.11f + static_cast<float>(mat_id) * 0.61803398875f, 1.0f);
    return hsv_to_rgb(hue, 0.78f, 0.92f);
}

void build_bvh_recursive(std::vector<GpuBvhNode>& nodes,
                         std::vector<PrimInfo>& prims,
                         uint32_t node_idx,
                         uint32_t first,
                         uint32_t count,
                         uint32_t depth,
                         bool is_2d) {
    Aabb node_bounds;
    Aabb centroid_bounds;
    for (uint32_t i = 0; i < count; ++i) {
        node_bounds.grow(prims[first + i].bounds);
        centroid_bounds.grow(prims[first + i].centroid);
    }

    GpuBvhNode& node = nodes[node_idx];
    node.aabb_min[0] = node_bounds.bmin.x;
    node.aabb_min[1] = node_bounds.bmin.y;
    node.aabb_min[2] = node_bounds.bmin.z;
    node.aabb_max[0] = node_bounds.bmax.x;
    node.aabb_max[1] = node_bounds.bmax.y;
    node.aabb_max[2] = node_bounds.bmax.z;

    if (count <= kMaxLeafTris || depth >= kMaxBvhDepth) {
        node.left_or_first = first;
        node.tri_count = count;
        return;
    }

    const int num_axes = is_2d ? 2 : 3;
    const float parent_area = is_2d ? node_bounds.area_2d() : node_bounds.half_area();
    const float leaf_cost = static_cast<float>(count) * parent_area;

    int best_axis = -1;
    float best_split_pos = 0.0f;
    float best_cost = std::numeric_limits<float>::max();

    for (int axis = 0; axis < num_axes; ++axis) {
        const float cmin = centroid_bounds.bmin[axis];
        const float cmax = centroid_bounds.bmax[axis];
        const float extent = cmax - cmin;
        if (extent < 1e-7f) {
            continue;
        }

        std::array<Bin, kNumBins> bins{};
        const float scale = static_cast<float>(kNumBins) / extent;
        for (uint32_t i = 0; i < count; ++i) {
            const float c = prims[first + i].centroid[axis];
            uint32_t b = static_cast<uint32_t>((c - cmin) * scale);
            if (b >= kNumBins) {
                b = kNumBins - 1;
            }
            bins[b].count += 1;
            bins[b].bounds.grow(prims[first + i].bounds);
        }

        std::array<float, kNumBins - 1> left_area{};
        std::array<uint32_t, kNumBins - 1> left_count{};
        Aabb lbox;
        uint32_t lsum = 0;
        for (uint32_t i = 0; i < kNumBins - 1; ++i) {
            lsum += bins[i].count;
            if (bins[i].count > 0) {
                lbox.grow(bins[i].bounds);
            }
            left_count[i] = lsum;
            left_area[i] = (lsum > 0) ? (is_2d ? lbox.area_2d() : lbox.half_area()) : 0.0f;
        }

        Aabb rbox;
        uint32_t rsum = 0;
        for (int i = static_cast<int>(kNumBins) - 2; i >= 0; --i) {
            const uint32_t ui = static_cast<uint32_t>(i);
            rsum += bins[ui + 1].count;
            if (bins[ui + 1].count > 0) {
                rbox.grow(bins[ui + 1].bounds);
            }
            const float rarea = (rsum > 0) ? (is_2d ? rbox.area_2d() : rbox.half_area()) : 0.0f;
            if (left_count[ui] > 0 && rsum > 0) {
                const float cost =
                    static_cast<float>(left_count[ui]) * left_area[ui] +
                    static_cast<float>(rsum) * rarea;
                if (cost < best_cost) {
                    best_cost = cost;
                    best_axis = axis;
                    best_split_pos =
                        cmin + extent * (static_cast<float>(ui + 1) / static_cast<float>(kNumBins));
                }
            }
        }
    }

    if (best_axis < 0 || (parent_area > 0.0f && best_cost >= leaf_cost)) {
        if (count <= kMaxLeafTris * 2u) {
            node.left_or_first = first;
            node.tri_count = count;
            return;
        }
        int fallback_axis = 0;
        float max_ext = -1.0f;
        for (int axis = 0; axis < num_axes; ++axis) {
            const float ext = centroid_bounds.bmax[axis] - centroid_bounds.bmin[axis];
            if (ext > max_ext) {
                max_ext = ext;
                fallback_axis = axis;
            }
        }
        if (max_ext < 1e-7f) {
            node.left_or_first = first;
            node.tri_count = count;
            return;
        }
        best_axis = fallback_axis;
        best_split_pos = 0.5f * (centroid_bounds.bmin[best_axis] + centroid_bounds.bmax[best_axis]);
    }

    auto mid_it = std::partition(
        prims.begin() + static_cast<std::ptrdiff_t>(first),
        prims.begin() + static_cast<std::ptrdiff_t>(first + count),
        [best_axis, best_split_pos](const PrimInfo& p) {
            return p.centroid[best_axis] < best_split_pos;
        });

    uint32_t left_count =
        static_cast<uint32_t>(mid_it - (prims.begin() + static_cast<std::ptrdiff_t>(first)));
    if (left_count == 0 || left_count == count) {
        left_count = count / 2;
    }

    const uint32_t left_child = static_cast<uint32_t>(nodes.size());
    nodes.emplace_back();
    nodes.emplace_back();

    nodes[node_idx].left_or_first = left_child;
    nodes[node_idx].tri_count = 0;

    build_bvh_recursive(nodes, prims, left_child, first, left_count, depth + 1, is_2d);
    build_bvh_recursive(nodes, prims, left_child + 1, first + left_count, count - left_count,
                        depth + 1, is_2d);
}

glm::vec3 safe_normalize(const glm::vec3& v, const glm::vec3& fallback) {
    const float len = glm::length(v);
    if (len > 1e-7f) {
        return v / len;
    }
    return fallback;
}

} // namespace

tb_result copy_mesh_desc(const tb_mesh_desc& desc,
                         bool require_uvs,
                         OwnedMesh& out_mesh,
                         std::string& out_error) {
    if (desc.vertex_count == 0 || desc.index_count < 3 || (desc.index_count % 3) != 0) {
        out_error = "Mesh must have vertex_count > 0 and index_count >= 3 (multiple of 3).";
        return TB_ERR_EMPTY_MESH;
    }
    if (desc.positions == nullptr || desc.normals == nullptr || desc.indices == nullptr) {
        out_error = "Mesh positions, normals, and indices must be non-null.";
        return TB_ERR_INVALID_ARG;
    }
    if (require_uvs && desc.uvs == nullptr) {
        out_error = "Low-poly mesh requires non-null UVs.";
        return TB_ERR_INVALID_ARG;
    }

    for (uint32_t i = 0; i < desc.index_count; ++i) {
        if (desc.indices[i] >= desc.vertex_count) {
            out_error = "Mesh index out of bounds (" + std::to_string(desc.indices[i]) +
                        " >= " + std::to_string(desc.vertex_count) + ").";
            return TB_ERR_INVALID_ARG;
        }
    }

    const size_t tri_count = desc.index_count / 3u;
    out_mesh.vertex_count = desc.vertex_count;
    out_mesh.positions.assign(desc.positions,
                              desc.positions + static_cast<size_t>(desc.vertex_count) * 3u);
    out_mesh.normals.assign(desc.normals,
                            desc.normals + static_cast<size_t>(desc.vertex_count) * 3u);
    if (desc.uvs != nullptr) {
        out_mesh.uvs.assign(desc.uvs, desc.uvs + static_cast<size_t>(desc.vertex_count) * 2u);
    } else {
        out_mesh.uvs.clear();
    }
    out_mesh.indices.assign(desc.indices, desc.indices + desc.index_count);

    if (desc.face_material_ids != nullptr) {
        out_mesh.face_material_ids.assign(desc.face_material_ids,
                                          desc.face_material_ids + tri_count);
    } else {
        out_mesh.face_material_ids.clear();
    }

    if (desc.face_group_ids != nullptr) {
        out_mesh.face_group_ids.assign(desc.face_group_ids, desc.face_group_ids + tri_count);
    } else {
        out_mesh.face_group_ids.clear();
    }

    if (desc.material_colors != nullptr && desc.material_color_count > 0) {
        out_mesh.material_colors.assign(
            desc.material_colors,
            desc.material_colors + static_cast<size_t>(desc.material_color_count) * 3u);
    } else {
        out_mesh.material_colors.clear();
    }

    return TB_OK;
}

SceneBvhResult build_scene_bvh(const OwnedMesh& mesh) {
    SceneBvhResult result;
    const uint32_t tri_count = static_cast<uint32_t>(mesh.indices.size() / 3u);
    if (tri_count == 0) {
        return result;
    }

    std::vector<PrimInfo> prims;
    prims.reserve(tri_count);

    Aabb global_bounds;

    auto read_pos = [&](uint32_t vi) -> glm::vec3 {
        const size_t base = static_cast<size_t>(vi) * 3u;
        return glm::vec3(mesh.positions[base + 0], mesh.positions[base + 1],
                         mesh.positions[base + 2]);
    };

    for (uint32_t t = 0; t < tri_count; ++t) {
        const uint32_t i0 = mesh.indices[t * 3u + 0u];
        const uint32_t i1 = mesh.indices[t * 3u + 1u];
        const uint32_t i2 = mesh.indices[t * 3u + 2u];
        const glm::vec3 v0 = read_pos(i0);
        const glm::vec3 v1 = read_pos(i1);
        const glm::vec3 v2 = read_pos(i2);

        const glm::vec3 cross_e = glm::cross(v1 - v0, v2 - v0);
        if (glm::dot(cross_e, cross_e) < 1e-20f) {
            continue;
        }

        PrimInfo p;
        p.bounds.grow(v0);
        p.bounds.grow(v1);
        p.bounds.grow(v2);
        p.centroid = (v0 + v1 + v2) * (1.0f / 3.0f);
        p.src_index = t;
        prims.push_back(p);
        global_bounds.grow(p.bounds);
    }

    if (prims.empty()) {
        return result;
    }

    result.bbox_min = global_bounds.bmin;
    result.bbox_max = global_bounds.bmax;
    result.bbox_diag = std::max(glm::length(global_bounds.bmax - global_bounds.bmin), 1e-4f);

    result.nodes.reserve(prims.size() * 2u);
    result.nodes.emplace_back();
    build_bvh_recursive(result.nodes, prims, 0u, 0u, static_cast<uint32_t>(prims.size()), 0u,
                        false);

    result.tris.resize(prims.size());
    result.tri_normals.resize(prims.size());

    auto read_nrm = [&](uint32_t vi, const glm::vec3& fallback) -> glm::vec3 {
        const size_t base = static_cast<size_t>(vi) * 3u;
        return safe_normalize(
            glm::vec3(mesh.normals[base + 0], mesh.normals[base + 1], mesh.normals[base + 2]),
            fallback);
    };

    for (size_t i = 0; i < prims.size(); ++i) {
        const uint32_t t = prims[i].src_index;
        const uint32_t i0 = mesh.indices[t * 3u + 0u];
        const uint32_t i1 = mesh.indices[t * 3u + 1u];
        const uint32_t i2 = mesh.indices[t * 3u + 2u];
        const glm::vec3 v0 = read_pos(i0);
        const glm::vec3 v1 = read_pos(i1);
        const glm::vec3 v2 = read_pos(i2);
        const glm::vec3 e1 = v1 - v0;
        const glm::vec3 e2 = v2 - v0;
        const glm::vec3 geom_n = safe_normalize(glm::cross(e1, e2), glm::vec3(0.0f, 0.0f, 1.0f));

        const uint32_t group_id =
            (t < mesh.face_group_ids.size()) ? mesh.face_group_ids[t] : 0u;
        const uint32_t mat_id =
            (t < mesh.face_material_ids.size()) ? mesh.face_material_ids[t] : 0u;
        const glm::vec3 mat_color = resolve_material_color(mesh, mat_id);

        GpuSceneTri& gt = result.tris[i];
        gt.v0[0] = v0.x;
        gt.v0[1] = v0.y;
        gt.v0[2] = v0.z;
        gt.v0[3] = std::bit_cast<float>(group_id);
        gt.e1[0] = e1.x; gt.e1[1] = e1.y; gt.e1[2] = e1.z; gt.e1[3] = 0.0f;
        gt.e2[0] = e2.x; gt.e2[1] = e2.y; gt.e2[2] = e2.z; gt.e2[3] = 0.0f;

        const glm::vec3 n0 = read_nrm(i0, geom_n);
        const glm::vec3 n1 = read_nrm(i1, geom_n);
        const glm::vec3 n2 = read_nrm(i2, geom_n);

        GpuSceneTriNormals& gn = result.tri_normals[i];
        gn.n0[0] = n0.x; gn.n0[1] = n0.y; gn.n0[2] = n0.z; gn.n0[3] = mat_color.r;
        gn.n1[0] = n1.x; gn.n1[1] = n1.y; gn.n1[2] = n1.z; gn.n1[3] = mat_color.g;
        gn.n2[0] = n2.x; gn.n2[1] = n2.y; gn.n2[2] = n2.z; gn.n2[3] = mat_color.b;
    }

    return result;
}

UvBvhResult build_uv_bvh(const OwnedMesh& low_poly) {
    UvBvhResult result;
    const uint32_t tri_count = static_cast<uint32_t>(low_poly.indices.size() / 3u);
    if (tri_count == 0 || low_poly.uvs.empty()) {
        return result;
    }

    const std::vector<glm::vec4> tangents = compute_mikktspace_tangents(low_poly);
    const std::vector<glm::vec3> cage_normals = compute_cage_normals(low_poly);

    auto read_uv = [&](uint32_t vi) -> glm::vec2 {
        const size_t base = static_cast<size_t>(vi) * 2u;
        return glm::vec2(low_poly.uvs[base + 0], low_poly.uvs[base + 1]);
    };
    auto read_pos = [&](uint32_t vi) -> glm::vec3 {
        const size_t base = static_cast<size_t>(vi) * 3u;
        return glm::vec3(low_poly.positions[base + 0], low_poly.positions[base + 1],
                         low_poly.positions[base + 2]);
    };
    auto read_nrm = [&](uint32_t vi, const glm::vec3& fallback) -> glm::vec3 {
        const size_t base = static_cast<size_t>(vi) * 3u;
        return safe_normalize(glm::vec3(low_poly.normals[base + 0], low_poly.normals[base + 1],
                                        low_poly.normals[base + 2]),
                              fallback);
    };

    std::vector<PrimInfo> prims;
    prims.reserve(tri_count);

    for (uint32_t t = 0; t < tri_count; ++t) {
        const uint32_t i0 = low_poly.indices[t * 3u + 0u];
        const uint32_t i1 = low_poly.indices[t * 3u + 1u];
        const uint32_t i2 = low_poly.indices[t * 3u + 2u];
        const glm::vec2 uv0 = read_uv(i0);
        const glm::vec2 uv1 = read_uv(i1);
        const glm::vec2 uv2 = read_uv(i2);

        const glm::vec2 d1 = uv1 - uv0;
        const glm::vec2 d2 = uv2 - uv0;
        const float uv_area2 = std::abs(d1.x * d2.y - d1.y * d2.x);
        if (uv_area2 < 1e-12f) {
            continue;
        }

        Aabb uv_box;
        uv_box.grow(glm::vec3(uv0.x, uv0.y, 0.0f));
        uv_box.grow(glm::vec3(uv1.x, uv1.y, 0.0f));
        uv_box.grow(glm::vec3(uv2.x, uv2.y, 0.0f));

        if (uv_box.bmax.x < 0.0f || uv_box.bmin.x > 1.0f ||
            uv_box.bmax.y < 0.0f || uv_box.bmin.y > 1.0f) {
            continue;
        }

        PrimInfo p;
        p.bounds = uv_box;
        p.centroid = glm::vec3((uv0 + uv1 + uv2) * (1.0f / 3.0f), 0.0f);
        p.src_index = t;
        prims.push_back(p);
    }

    if (prims.empty()) {
        return result;
    }

    result.nodes.reserve(prims.size() * 2u);
    result.nodes.emplace_back();
    build_bvh_recursive(result.nodes, prims, 0u, 0u, static_cast<uint32_t>(prims.size()), 0u, true);

    result.low_tris.resize(prims.size());
    for (size_t i = 0; i < prims.size(); ++i) {
        const uint32_t t = prims[i].src_index;
        const uint32_t i0 = low_poly.indices[t * 3u + 0u];
        const uint32_t i1 = low_poly.indices[t * 3u + 1u];
        const uint32_t i2 = low_poly.indices[t * 3u + 2u];

        const glm::vec2 uv0 = read_uv(i0);
        const glm::vec2 uv1 = read_uv(i1);
        const glm::vec2 uv2 = read_uv(i2);
        const glm::vec3 p0 = read_pos(i0);
        const glm::vec3 p1 = read_pos(i1);
        const glm::vec3 p2 = read_pos(i2);
        const glm::vec3 geom_n =
            safe_normalize(glm::cross(p1 - p0, p2 - p0), glm::vec3(0.0f, 0.0f, 1.0f));
        const glm::vec3 n0 = read_nrm(i0, geom_n);
        const glm::vec3 n1 = read_nrm(i1, geom_n);
        const glm::vec3 n2 = read_nrm(i2, geom_n);

        const glm::vec3 cn0 = cage_normals[i0];
        const glm::vec3 cn1 = cage_normals[i1];
        const glm::vec3 cn2 = cage_normals[i2];

        const glm::vec4 t0 = tangents[static_cast<size_t>(t) * 3u + 0u];
        const glm::vec4 t1 = tangents[static_cast<size_t>(t) * 3u + 1u];
        const glm::vec4 t2 = tangents[static_cast<size_t>(t) * 3u + 2u];

        const uint32_t group_id =
            (t < low_poly.face_group_ids.size()) ? low_poly.face_group_ids[t] : 0u;
        const uint32_t mat_id =
            (t < low_poly.face_material_ids.size()) ? low_poly.face_material_ids[t] : 0u;
        const glm::vec3 mat_color = resolve_material_color(low_poly, mat_id);

        GpuLowPolyTri& lt = result.low_tris[i];
        lt.uv0_uv1[0] = uv0.x; lt.uv0_uv1[1] = uv0.y; lt.uv0_uv1[2] = uv1.x; lt.uv0_uv1[3] = uv1.y;
        lt.uv2_group_pad[0] = uv2.x;
        lt.uv2_group_pad[1] = uv2.y;
        lt.uv2_group_pad[2] = std::bit_cast<float>(group_id);
        lt.uv2_group_pad[3] = 0.0f;

        lt.p0[0] = p0.x; lt.p0[1] = p0.y; lt.p0[2] = p0.z; lt.p0[3] = mat_color.r;
        lt.p1[0] = p1.x; lt.p1[1] = p1.y; lt.p1[2] = p1.z; lt.p1[3] = mat_color.g;
        lt.p2[0] = p2.x; lt.p2[1] = p2.y; lt.p2[2] = p2.z; lt.p2[3] = mat_color.b;

        lt.n0[0] = n0.x; lt.n0[1] = n0.y; lt.n0[2] = n0.z; lt.n0[3] = 0.0f;
        lt.n1[0] = n1.x; lt.n1[1] = n1.y; lt.n1[2] = n1.z; lt.n1[3] = 0.0f;
        lt.n2[0] = n2.x; lt.n2[1] = n2.y; lt.n2[2] = n2.z; lt.n2[3] = 0.0f;

        lt.cage_n0[0] = cn0.x; lt.cage_n0[1] = cn0.y; lt.cage_n0[2] = cn0.z; lt.cage_n0[3] = 0.0f;
        lt.cage_n1[0] = cn1.x; lt.cage_n1[1] = cn1.y; lt.cage_n1[2] = cn1.z; lt.cage_n1[3] = 0.0f;
        lt.cage_n2[0] = cn2.x; lt.cage_n2[1] = cn2.y; lt.cage_n2[2] = cn2.z; lt.cage_n2[3] = 0.0f;

        lt.t0[0] = t0.x; lt.t0[1] = t0.y; lt.t0[2] = t0.z; lt.t0[3] = t0.w;
        lt.t1[0] = t1.x; lt.t1[1] = t1.y; lt.t1[2] = t1.z; lt.t1[3] = t1.w;
        lt.t2[0] = t2.x; lt.t2[1] = t2.y; lt.t2[2] = t2.z; lt.t2[3] = t2.w;
    }

    return result;
}

} // namespace tb
