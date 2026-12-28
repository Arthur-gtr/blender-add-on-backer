#include "turbobake_c.h"
#include "vk_compute_test.hpp"
#include "vk_context.hpp"

#include <exception>
#include <memory>
#include <new>
#include <string>

struct tb_context {
    std::unique_ptr<tb::VkContext> vk;
    std::string fallback_error;
};

extern "C" {

TB_API tb_version tb_get_version(void) {
    return tb_version{TB_VERSION_MAJOR, TB_VERSION_MINOR, TB_VERSION_PATCH};
}

TB_API const char* tb_result_to_string(tb_result result) {
    switch (result) {
        case TB_OK:
            return "TB_OK";
        case TB_ERR_INVALID_ARG:
            return "TB_ERR_INVALID_ARG";
        case TB_ERR_VULKAN_LOAD:
            return "TB_ERR_VULKAN_LOAD";
        case TB_ERR_NO_GPU:
            return "TB_ERR_NO_GPU";
        case TB_ERR_VULKAN_INIT:
            return "TB_ERR_VULKAN_INIT";
        case TB_ERR_SHADER_LOAD:
            return "TB_ERR_SHADER_LOAD";
        case TB_ERR_COMPUTE_FAILED:
            return "TB_ERR_COMPUTE_FAILED";
        case TB_ERR_OUT_OF_MEMORY:
            return "TB_ERR_OUT_OF_MEMORY";
        case TB_ERR_INTERNAL:
            return "TB_ERR_INTERNAL";
        default:
            return "TB_ERR_UNKNOWN";
    }
}

TB_API tb_result tb_init_vulkan(const tb_init_desc* desc, tb_context** out_ctx) {
    if (desc == nullptr || out_ctx == nullptr) {
        return TB_ERR_INVALID_ARG;
    }
    *out_ctx = nullptr;

    try {
        auto ctx = std::make_unique<tb_context>();
        ctx->vk = std::make_unique<tb::VkContext>();
        const tb_result res = ctx->vk->init(*desc);
        if (res != TB_OK) {
            return res;
        }
        *out_ctx = ctx.release();
        return TB_OK;
    } catch (const std::bad_alloc&) {
        return TB_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return TB_ERR_INTERNAL;
    }
}

TB_API void tb_shutdown_vulkan(tb_context* ctx) {
    if (ctx == nullptr) {
        return;
    }
    try {
        delete ctx;
    } catch (...) {
        // Never throw across C ABI boundary
    }
}

TB_API tb_result tb_get_device_info(const tb_context* ctx, tb_device_info* out_info) {
    if (ctx == nullptr || ctx->vk == nullptr || out_info == nullptr) {
        return TB_ERR_INVALID_ARG;
    }
    *out_info = ctx->vk->device_info();
    return TB_OK;
}

TB_API const char* tb_get_last_error(const tb_context* ctx) {
    if (ctx == nullptr) {
        return "";
    }
    if (ctx->vk != nullptr && !ctx->vk->last_error().empty()) {
        return ctx->vk->last_error().c_str();
    }
    return ctx->fallback_error.c_str();
}

TB_API tb_result tb_test_compute(tb_context* ctx,
                                 uint32_t width,
                                 uint32_t height,
                                 float* out_rgba_f32,
                                 double* out_elapsed_ms) {
    if (ctx == nullptr || ctx->vk == nullptr) {
        return TB_ERR_INVALID_ARG;
    }

    try {
        return tb::run_compute_test(*ctx->vk, width, height, out_rgba_f32, out_elapsed_ms);
    } catch (const std::bad_alloc&) {
        ctx->fallback_error = "Out of host memory during tb_test_compute.";
        return TB_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& ex) {
        ctx->fallback_error = ex.what();
        return TB_ERR_INTERNAL;
    } catch (...) {
        ctx->fallback_error = "Unknown internal error during tb_test_compute.";
        return TB_ERR_INTERNAL;
    }
}

} // extern "C"
