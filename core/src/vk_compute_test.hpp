#pragma once

#include "turbobake_c.h"
#include "vk_context.hpp"

#include <cstdint>

namespace tb {

tb_result run_compute_test(VkContext& ctx,
                           uint32_t width,
                           uint32_t height,
                           float* out_rgba_f32,
                           double* out_elapsed_ms);

} // namespace tb
