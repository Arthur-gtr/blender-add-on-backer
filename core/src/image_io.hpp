#pragma once

#include "turbobake_c.h"

#include <cstdint>
#include <filesystem>
#include <string>

namespace tb {

/*
 * Saves a bottom-to-top float32 RGBA image (width * height * 4 floats) to disk
 * (PNG 16-bit, PNG 8-bit dithered, or OpenEXR 32-bit float), flipping vertically
 * to standard top-to-bottom image row order.
 */
bool save_image(const std::filesystem::path& path,
                uint32_t width,
                uint32_t height,
                const float* rgba_f32,
                tb_output_format format,
                std::string& out_error);

} // namespace tb
