#include "turbobake_c.h"
#include "bake_job.hpp"
#include "bake_scene.hpp"
#include "bvh.hpp"
#include "vk_compute_test.hpp"
#include "vk_context.hpp"

#include <atomic>
#include <chrono>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <string>
#include <vector>

struct tb_context {
    std::unique_ptr<tb::VkContext> vk;
    std::string fallback_error;
};

struct tb_bake_job {
    std::unique_ptr<tb::BakeJob> job;
};

struct tb_bake_scene {
    std::shared_ptr<tb::GpuBakeScene> scene;
};

namespace {

tb_result validate_bake_desc(const tb_bake_desc& desc, std::string& out_error) {
    if (desc.width == 0 || desc.height == 0) {
        out_error = "Bake width and height must be > 0.";
        return TB_ERR_INVALID_ARG;
    }
    if (desc.map_type == TB_MAP_AMBIENT_OCCLUSION && desc.samples_per_texel == 0) {
        out_error = "Ambient Occlusion requires samples_per_texel > 0.";
        return TB_ERR_INVALID_ARG;
    }
    if (desc.msaa_samples != 1u && desc.msaa_samples != 4u && desc.msaa_samples != 8u &&
        desc.msaa_samples != 16u) {
        out_error = "msaa_samples must be 1, 4, 8, or 16.";
        return TB_ERR_INVALID_ARG;
    }
    return TB_OK;
}

void copy_optional_masks(const tb_bake_desc& desc,
                         std::vector<float>& out_skew,
                         std::vector<float>& out_offset) {
    if (desc.skew_map != nullptr && desc.skew_width > 0 && desc.skew_height > 0) {
        const size_t n = static_cast<size_t>(desc.skew_width) * desc.skew_height;
        out_skew.assign(desc.skew_map, desc.skew_map + n);
    }
    if (desc.offset_map != nullptr && desc.offset_width > 0 && desc.offset_height > 0) {
        const size_t n = static_cast<size_t>(desc.offset_width) * desc.offset_height;
        out_offset.assign(desc.offset_map, desc.offset_map + n);
    }
}

} // namespace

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
        case TB_ERR_CANCELLED:
            return "TB_ERR_CANCELLED";
        case TB_ERR_IO:
            return "TB_ERR_IO";
        case TB_ERR_EMPTY_MESH:
            return "TB_ERR_EMPTY_MESH";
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

TB_API tb_result tb_bake_start(tb_context* ctx,
                               const tb_mesh_desc* low_poly,
                               const tb_mesh_desc* high_poly,
                               const tb_bake_desc* desc,
                               tb_bake_job** out_job) {
    if (ctx == nullptr || ctx->vk == nullptr || low_poly == nullptr || desc == nullptr ||
        out_job == nullptr) {
        return TB_ERR_INVALID_ARG;
    }
    *out_job = nullptr;

    std::string err;
    const tb_result vres = validate_bake_desc(*desc, err);
    if (vres != TB_OK) {
        ctx->vk->set_last_error(std::move(err));
        return vres;
    }

    try {
        tb::OwnedMesh low_owned;
        const tb_result low_res = tb::copy_mesh_desc(*low_poly, true, low_owned, err);
        if (low_res != TB_OK) {
            ctx->vk->set_last_error(std::move(err));
            return low_res;
        }

        tb::OwnedMesh high_owned;
        bool is_self_bake = true;
        if (high_poly != nullptr && high_poly->index_count > 0) {
            const tb_result high_res = tb::copy_mesh_desc(*high_poly, false, high_owned, err);
            if (high_res != TB_OK) {
                ctx->vk->set_last_error(std::move(err));
                return high_res;
            }
            is_self_bake = false;
        }

        std::string out_path = (desc->output_path != nullptr) ? desc->output_path : "";
        std::vector<float> skew_data;
        std::vector<float> offset_data;
        copy_optional_masks(*desc, skew_data, offset_data);

        auto handle = std::make_unique<tb_bake_job>();
        handle->job = std::make_unique<tb::BakeJob>(
            *ctx->vk, std::move(low_owned), std::move(high_owned), is_self_bake, *desc,
            std::move(out_path), std::move(skew_data), std::move(offset_data));
        handle->job->start();

        *out_job = handle.release();
        return TB_OK;
    } catch (const std::bad_alloc&) {
        ctx->fallback_error = "Out of host memory while starting bake job.";
        return TB_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& ex) {
        ctx->fallback_error = ex.what();
        return TB_ERR_INTERNAL;
    } catch (...) {
        ctx->fallback_error = "Unknown internal error while starting bake job.";
        return TB_ERR_INTERNAL;
    }
}

TB_API tb_result tb_bake_get_status(const tb_bake_job* job, tb_job_status* out_status) {
    if (job == nullptr || job->job == nullptr || out_status == nullptr) {
        return TB_ERR_INVALID_ARG;
    }
    try {
        *out_status = job->job->get_status();
        return TB_OK;
    } catch (...) {
        return TB_ERR_INTERNAL;
    }
}

TB_API tb_result tb_bake_cancel(tb_bake_job* job) {
    if (job == nullptr || job->job == nullptr) {
        return TB_ERR_INVALID_ARG;
    }
    job->job->cancel();
    return TB_OK;
}

TB_API tb_result tb_bake_wait(tb_bake_job* job) {
    if (job == nullptr || job->job == nullptr) {
        return TB_ERR_INVALID_ARG;
    }
    try {
        job->job->wait();
        return TB_OK;
    } catch (...) {
        return TB_ERR_INTERNAL;
    }
}

TB_API tb_result tb_bake_get_pixels(const tb_bake_job* job,
                                    float* out_rgba_f32,
                                    size_t float_count) {
    if (job == nullptr || job->job == nullptr || out_rgba_f32 == nullptr) {
        return TB_ERR_INVALID_ARG;
    }
    try {
        return job->job->copy_pixels(out_rgba_f32, float_count);
    } catch (...) {
        return TB_ERR_INTERNAL;
    }
}

TB_API void tb_bake_destroy(tb_bake_job* job) {
    if (job == nullptr) {
        return;
    }
    try {
        delete job;
    } catch (...) {
    }
}

TB_API tb_result tb_scene_create(tb_context* ctx,
                                 const tb_mesh_desc* low_poly,
                                 const tb_mesh_desc* high_poly,
                                 tb_bake_scene** out_scene) {
    if (ctx == nullptr || ctx->vk == nullptr || low_poly == nullptr || out_scene == nullptr) {
        return TB_ERR_INVALID_ARG;
    }
    *out_scene = nullptr;

    try {
        std::string err;
        tb::OwnedMesh low_owned;
        const tb_result low_res = tb::copy_mesh_desc(*low_poly, true, low_owned, err);
        if (low_res != TB_OK) {
            ctx->vk->set_last_error(std::move(err));
            return low_res;
        }

        tb::OwnedMesh high_owned;
        bool is_self_bake = true;
        if (high_poly != nullptr && high_poly->index_count > 0) {
            const tb_result high_res = tb::copy_mesh_desc(*high_poly, false, high_owned, err);
            if (high_res != TB_OK) {
                ctx->vk->set_last_error(std::move(err));
                return high_res;
            }
            is_self_bake = false;
        }

        auto scene = std::make_shared<tb::GpuBakeScene>(*ctx->vk);
        std::atomic<bool> never_cancel{false};
        const tb_result build_res = scene->build_and_upload(
            low_owned, high_owned, is_self_bake, never_cancel, nullptr, err);
        if (build_res != TB_OK) {
            ctx->vk->set_last_error(std::move(err));
            return build_res;
        }

        auto handle = std::make_unique<tb_bake_scene>();
        handle->scene = std::move(scene);
        *out_scene = handle.release();
        return TB_OK;
    } catch (const std::bad_alloc&) {
        ctx->fallback_error = "Out of host memory during tb_scene_create.";
        return TB_ERR_OUT_OF_MEMORY;
    } catch (const std::exception& ex) {
        ctx->fallback_error = ex.what();
        return TB_ERR_INTERNAL;
    } catch (...) {
        ctx->fallback_error = "Unknown internal error during tb_scene_create.";
        return TB_ERR_INTERNAL;
    }
}

TB_API void tb_scene_destroy(tb_bake_scene* scene) {
    if (scene == nullptr) {
        return;
    }
    try {
        delete scene;
    } catch (...) {
    }
}

TB_API tb_result tb_scene_render_preview(tb_bake_scene* scene,
                                         const tb_bake_desc* desc,
                                         float* out_rgba_f32,
                                         size_t float_count,
                                         double* out_elapsed_ms) {
    if (scene == nullptr || scene->scene == nullptr || desc == nullptr || out_rgba_f32 == nullptr) {
        return TB_ERR_INVALID_ARG;
    }

    std::string err;
    const tb_result vres = validate_bake_desc(*desc, err);
    if (vres != TB_OK) {
        scene->scene->context().set_last_error(std::move(err));
        return vres;
    }

    const size_t needed = static_cast<size_t>(desc->width) * desc->height * 4u;
    if (float_count < needed) {
        scene->scene->context().set_last_error("Output buffer too small for preview dimensions.");
        return TB_ERR_INVALID_ARG;
    }

    try {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<float> skew_data;
        std::vector<float> offset_data;
        copy_optional_masks(*desc, skew_data, offset_data);

        std::atomic<bool> never_cancel{false};
        std::vector<float> pixels;
        const tb_result res = scene->scene->execute(*desc, skew_data, offset_data, never_cancel,
                                                    nullptr, pixels, err);
        const auto t1 = std::chrono::steady_clock::now();
        if (out_elapsed_ms != nullptr) {
            *out_elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        if (res != TB_OK) {
            scene->scene->context().set_last_error(std::move(err));
            return res;
        }

        std::memcpy(out_rgba_f32, pixels.data(), needed * sizeof(float));
        return TB_OK;
    } catch (const std::bad_alloc&) {
        return TB_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return TB_ERR_INTERNAL;
    }
}

TB_API tb_result tb_scene_bake_start(tb_bake_scene* scene,
                                     const tb_bake_desc* desc,
                                     tb_bake_job** out_job) {
    if (scene == nullptr || scene->scene == nullptr || desc == nullptr || out_job == nullptr) {
        return TB_ERR_INVALID_ARG;
    }
    *out_job = nullptr;

    std::string err;
    const tb_result vres = validate_bake_desc(*desc, err);
    if (vres != TB_OK) {
        scene->scene->context().set_last_error(std::move(err));
        return vres;
    }

    try {
        std::string out_path = (desc->output_path != nullptr) ? desc->output_path : "";
        std::vector<float> skew_data;
        std::vector<float> offset_data;
        copy_optional_masks(*desc, skew_data, offset_data);

        auto handle = std::make_unique<tb_bake_job>();
        handle->job = std::make_unique<tb::BakeJob>(
            scene->scene, *desc, std::move(out_path), std::move(skew_data), std::move(offset_data));
        handle->job->start();

        *out_job = handle.release();
        return TB_OK;
    } catch (const std::bad_alloc&) {
        return TB_ERR_OUT_OF_MEMORY;
    } catch (...) {
        return TB_ERR_INTERNAL;
    }
}

} // extern "C"
