#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
    #if defined(TURBOBAKE_EXPORTS)
        #define TB_API __declspec(dllexport)
    #else
        #define TB_API __declspec(dllimport)
    #endif
#else
    #define TB_API __attribute__((visibility("default")))
#endif

#define TB_VERSION_MAJOR 0u
#define TB_VERSION_MINOR 1u
#define TB_VERSION_PATCH 0u

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque engine handle */
typedef struct tb_context tb_context;

typedef enum tb_result {
    TB_OK = 0,
    TB_ERR_INVALID_ARG = -1,
    TB_ERR_VULKAN_LOAD = -2,
    TB_ERR_NO_GPU = -3,
    TB_ERR_VULKAN_INIT = -4,
    TB_ERR_SHADER_LOAD = -5,
    TB_ERR_COMPUTE_FAILED = -6,
    TB_ERR_OUT_OF_MEMORY = -7,
    TB_ERR_INTERNAL = -99
} tb_result;

typedef enum tb_device_type {
    TB_DEVICE_OTHER = 0,
    TB_DEVICE_INTEGRATED = 1,
    TB_DEVICE_DISCRETE = 2,
    TB_DEVICE_VIRTUAL = 3,
    TB_DEVICE_CPU = 4
} tb_device_type;

typedef struct tb_version {
    uint32_t major;
    uint32_t minor;
    uint32_t patch;
} tb_version;

typedef struct tb_init_desc {
    const char* shader_dir;     /* Directory containing compiled .spv shaders */
    uint32_t enable_validation; /* 0 = off, non-zero = enable Khronos validation if available */
    uint32_t prefer_cpu_device; /* 0 = auto (Discrete > Integrated > CPU), non-zero = prefer CPU */
} tb_init_desc;

typedef struct tb_device_info {
    char device_name[256];
    tb_device_type device_type;
    uint32_t api_version_major;
    uint32_t api_version_minor;
    uint32_t api_version_patch;
    uint32_t vendor_id;
} tb_device_info;

TB_API tb_version tb_get_version(void);
TB_API const char* tb_result_to_string(tb_result result);

TB_API tb_result tb_init_vulkan(const tb_init_desc* desc, tb_context** out_ctx);
TB_API void tb_shutdown_vulkan(tb_context* ctx);

TB_API tb_result tb_get_device_info(const tb_context* ctx, tb_device_info* out_info);
TB_API const char* tb_get_last_error(const tb_context* ctx);

/*
 * Milestone 0 headless compute test:
 * Dispatches test_gradient.comp on the Vulkan compute queue and writes
 * width * height * 4 float32 RGBA values into out_rgba_f32.
 * out_elapsed_ms is optional (may be NULL).
 */
TB_API tb_result tb_test_compute(tb_context* ctx,
                                 uint32_t width,
                                 uint32_t height,
                                 float* out_rgba_f32,
                                 double* out_elapsed_ms);

#ifdef __cplusplus
}
#endif
