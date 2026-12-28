#include "tangents.hpp"

#include <glm/geometric.hpp>
#include <mikktspace.h>

#include <cmath>
#include <cstdint>
#include <unordered_map>

namespace tb {

namespace {

struct MikkUserData {
    const OwnedMesh* mesh = nullptr;
    std::vector<glm::vec4>* out_tangents = nullptr;
};

int mikk_get_num_faces(const SMikkTSpaceContext* ctx) {
    const auto* ud = static_cast<const MikkUserData*>(ctx->m_pUserData);
    return static_cast<int>(ud->mesh->indices.size() / 3u);
}

int mikk_get_num_vertices_of_face(const SMikkTSpaceContext* /*ctx*/, const int /*iFace*/) {
    return 3;
}

void mikk_get_position(const SMikkTSpaceContext* ctx,
                       float fvPosOut[],
                       const int iFace,
                       const int iVert) {
    const auto* ud = static_cast<const MikkUserData*>(ctx->m_pUserData);
    const uint32_t vi = ud->mesh->indices[static_cast<size_t>(iFace) * 3u + static_cast<size_t>(iVert)];
    const size_t base = static_cast<size_t>(vi) * 3u;
    fvPosOut[0] = ud->mesh->positions[base + 0];
    fvPosOut[1] = ud->mesh->positions[base + 1];
    fvPosOut[2] = ud->mesh->positions[base + 2];
}

void mikk_get_normal(const SMikkTSpaceContext* ctx,
                     float fvNormOut[],
                     const int iFace,
                     const int iVert) {
    const auto* ud = static_cast<const MikkUserData*>(ctx->m_pUserData);
    const uint32_t vi = ud->mesh->indices[static_cast<size_t>(iFace) * 3u + static_cast<size_t>(iVert)];
    const size_t base = static_cast<size_t>(vi) * 3u;
    fvNormOut[0] = ud->mesh->normals[base + 0];
    fvNormOut[1] = ud->mesh->normals[base + 1];
    fvNormOut[2] = ud->mesh->normals[base + 2];
}

void mikk_get_texcoord(const SMikkTSpaceContext* ctx,
                       float fvTexcOut[],
                       const int iFace,
                       const int iVert) {
    const auto* ud = static_cast<const MikkUserData*>(ctx->m_pUserData);
    const uint32_t vi = ud->mesh->indices[static_cast<size_t>(iFace) * 3u + static_cast<size_t>(iVert)];
    const size_t base = static_cast<size_t>(vi) * 2u;
    fvTexcOut[0] = ud->mesh->uvs[base + 0];
    fvTexcOut[1] = ud->mesh->uvs[base + 1];
}

void mikk_set_tspace_basic(const SMikkTSpaceContext* ctx,
                           const float fvTangent[],
                           const float fSign,
                           const int iFace,
                           const int iVert) {
    auto* ud = static_cast<MikkUserData*>(ctx->m_pUserData);
    const size_t corner = static_cast<size_t>(iFace) * 3u + static_cast<size_t>(iVert);
    (*ud->out_tangents)[corner] = glm::vec4(fvTangent[0], fvTangent[1], fvTangent[2], fSign);
}

struct PosKey {
    int64_t x;
    int64_t y;
    int64_t z;

    bool operator==(const PosKey& other) const noexcept {
        return x == other.x && y == other.y && z == other.z;
    }
};

struct PosKeyHash {
    size_t operator()(const PosKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.x) * 73856093ull;
        h ^= static_cast<uint64_t>(k.y) * 19349663ull;
        h ^= static_cast<uint64_t>(k.z) * 83492791ull;
        return static_cast<size_t>(h);
    }
};

PosKey quantize_pos(const glm::vec3& p) {
    constexpr double kScale = 100000.0; // 1e-5 welding tolerance
    return PosKey{
        static_cast<int64_t>(std::llround(static_cast<double>(p.x) * kScale)),
        static_cast<int64_t>(std::llround(static_cast<double>(p.y) * kScale)),
        static_cast<int64_t>(std::llround(static_cast<double>(p.z) * kScale)),
    };
}

} // namespace

std::vector<glm::vec4> compute_mikktspace_tangents(const OwnedMesh& mesh) {
    const size_t corner_count = mesh.indices.size();
    std::vector<glm::vec4> tangents(corner_count, glm::vec4(1.0f, 0.0f, 0.0f, 1.0f));
    if (corner_count < 3 || mesh.uvs.empty()) {
        return tangents;
    }

    SMikkTSpaceInterface iface{};
    iface.m_getNumFaces = mikk_get_num_faces;
    iface.m_getNumVerticesOfFace = mikk_get_num_vertices_of_face;
    iface.m_getPosition = mikk_get_position;
    iface.m_getNormal = mikk_get_normal;
    iface.m_getTexCoord = mikk_get_texcoord;
    iface.m_setTSpaceBasic = mikk_set_tspace_basic;

    MikkUserData ud{&mesh, &tangents};
    SMikkTSpaceContext ctx{};
    ctx.m_pInterface = &iface;
    ctx.m_pUserData = &ud;

    genTangSpaceDefault(&ctx);
    return tangents;
}

std::vector<glm::vec3> compute_cage_normals(const OwnedMesh& mesh) {
    std::vector<glm::vec3> cage_n(mesh.vertex_count, glm::vec3(0.0f, 0.0f, 1.0f));
    if (mesh.vertex_count == 0 || mesh.indices.size() < 3) {
        return cage_n;
    }

    auto read_pos = [&](uint32_t vi) -> glm::vec3 {
        const size_t b = static_cast<size_t>(vi) * 3u;
        return glm::vec3(mesh.positions[b + 0], mesh.positions[b + 1], mesh.positions[b + 2]);
    };

    std::unordered_map<PosKey, glm::vec3, PosKeyHash> accum;
    accum.reserve(mesh.vertex_count);

    const size_t tri_count = mesh.indices.size() / 3u;
    for (size_t t = 0; t < tri_count; ++t) {
        const uint32_t i0 = mesh.indices[t * 3u + 0u];
        const uint32_t i1 = mesh.indices[t * 3u + 1u];
        const uint32_t i2 = mesh.indices[t * 3u + 2u];
        const glm::vec3 p0 = read_pos(i0);
        const glm::vec3 p1 = read_pos(i1);
        const glm::vec3 p2 = read_pos(i2);
        // Area-weighted face normal (2 * area * unit_normal)
        const glm::vec3 fn = glm::cross(p1 - p0, p2 - p0);
        accum[quantize_pos(p0)] += fn;
        accum[quantize_pos(p1)] += fn;
        accum[quantize_pos(p2)] += fn;
    }

    for (uint32_t vi = 0; vi < mesh.vertex_count; ++vi) {
        const glm::vec3 p = read_pos(vi);
        const auto it = accum.find(quantize_pos(p));
        if (it != accum.end()) {
            const float len = glm::length(it->second);
            if (len > 1e-8f) {
                cage_n[vi] = it->second / len;
                continue;
            }
        }
        const size_t b = static_cast<size_t>(vi) * 3u;
        const glm::vec3 vn(mesh.normals[b + 0], mesh.normals[b + 1], mesh.normals[b + 2]);
        const float vlen = glm::length(vn);
        cage_n[vi] = (vlen > 1e-8f) ? (vn / vlen) : glm::vec3(0.0f, 0.0f, 1.0f);
    }

    return cage_n;
}

} // namespace tb
