#include "image_io.hpp"

#include <lodepng.h>
#include <tinyexr.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <system_error>
#include <vector>

namespace tb {

namespace {

uint32_t pcg_hash(uint32_t v) {
    const uint32_t state = v * 747796405u + 2891336453u;
    const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Triangular Probability Density Function (TPDF) noise in [-1.0, +1.0]
float tpdf_noise(uint32_t x, uint32_t y, uint32_t channel) {
    const uint32_t h1 = pcg_hash(x * 1973u ^ y * 9277u ^ (channel + 1u) * 26699u);
    const uint32_t h2 = pcg_hash(h1 ^ 0x9E3779B9u);
    const float u1 = static_cast<float>(h1) * (1.0f / 4294967296.0f);
    const float u2 = static_cast<float>(h2) * (1.0f / 4294967296.0f);
    return u1 - u2;
}

} // namespace

bool save_image(const std::filesystem::path& path,
                uint32_t width,
                uint32_t height,
                const float* rgba_f32,
                tb_output_format format,
                std::string& out_error) {
    if (width == 0 || height == 0 || rgba_f32 == nullptr || path.empty()) {
        out_error = "Invalid arguments to save_image.";
        return false;
    }

    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            out_error = "Failed to create output directory '" + path.parent_path().string() +
                        "': " + ec.message();
            return false;
        }
    }

    if (format == TB_FORMAT_EXR_32) {
        std::vector<float> flipped(static_cast<size_t>(width) * height * 4u);
        const size_t row_floats = static_cast<size_t>(width) * 4u;
        for (uint32_t dst_y = 0; dst_y < height; ++dst_y) {
            const uint32_t src_y = height - 1u - dst_y;
            std::memcpy(flipped.data() + static_cast<size_t>(dst_y) * row_floats,
                        rgba_f32 + static_cast<size_t>(src_y) * row_floats,
                        row_floats * sizeof(float));
        }

        const char* exr_err = nullptr;
        const int ret = SaveEXR(flipped.data(), static_cast<int>(width), static_cast<int>(height),
                                4, 0 /* save as 32-bit float */, path.string().c_str(), &exr_err);
        if (ret != TINYEXR_SUCCESS) {
            out_error = "SaveEXR failed for '" + path.string() + "'";
            if (exr_err != nullptr) {
                out_error += ": ";
                out_error += exr_err;
                FreeEXRErrorMessage(exr_err);
            }
            return false;
        }
        return true;
    }

    unsigned encode_err = 0;

    if (format == TB_FORMAT_PNG_16) {
        std::vector<unsigned char> raw(static_cast<size_t>(width) * height * 8u);
        for (uint32_t dst_y = 0; dst_y < height; ++dst_y) {
            const uint32_t src_y = height - 1u - dst_y;
            for (uint32_t x = 0; x < width; ++x) {
                const size_t src_idx = (static_cast<size_t>(src_y) * width + x) * 4u;
                const size_t dst_idx = (static_cast<size_t>(dst_y) * width + x) * 8u;
                for (uint32_t c = 0; c < 4u; ++c) {
                    const float clamped = std::clamp(rgba_f32[src_idx + c], 0.0f, 1.0f);
                    const uint16_t v = static_cast<uint16_t>(std::lround(clamped * 65535.0f));
                    raw[dst_idx + c * 2u + 0u] = static_cast<unsigned char>((v >> 8u) & 0xFFu);
                    raw[dst_idx + c * 2u + 1u] = static_cast<unsigned char>(v & 0xFFu);
                }
            }
        }
        encode_err = lodepng::encode(path.string(), raw, width, height, LCT_RGBA, 16);
    } else {
        std::vector<unsigned char> raw(static_cast<size_t>(width) * height * 4u);
        for (uint32_t dst_y = 0; dst_y < height; ++dst_y) {
            const uint32_t src_y = height - 1u - dst_y;
            for (uint32_t x = 0; x < width; ++x) {
                const size_t src_idx = (static_cast<size_t>(src_y) * width + x) * 4u;
                const size_t dst_idx = (static_cast<size_t>(dst_y) * width + x) * 4u;
                for (uint32_t c = 0; c < 4u; ++c) {
                    const float clamped = std::clamp(rgba_f32[src_idx + c], 0.0f, 1.0f);
                    const float dither = (c < 3u) ? (tpdf_noise(x, dst_y, c) / 255.0f) : 0.0f;
                    const float scaled = std::clamp(clamped + dither, 0.0f, 1.0f) * 255.0f;
                    raw[dst_idx + c] = static_cast<unsigned char>(std::lround(scaled));
                }
            }
        }
        encode_err = lodepng::encode(path.string(), raw, width, height, LCT_RGBA, 8);
    }

    if (encode_err != 0) {
        out_error = "lodepng failed to save '" + path.string() +
                    "': " + lodepng_error_text(encode_err);
        return false;
    }

    return true;
}

} // namespace tb
