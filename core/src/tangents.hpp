#pragma once

#include "bvh.hpp"

#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

#include <vector>

namespace tb {

/*
 * Computes MikkTSpace tangents (xyz = tangent, w = sign) per triangle corner
 * (returns tri_count * 3 entries).
 */
std::vector<glm::vec4> compute_mikktspace_tangents(const OwnedMesh& mesh);

/*
 * Computes watertight averaged cage normals per vertex by welding vertices at
 * identical 3D positions and summing area-weighted face normals.
 */
std::vector<glm::vec3> compute_cage_normals(const OwnedMesh& mesh);

} // namespace tb
