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

/* Opaque handles */
typedef struct tb_context tb_context;
typedef struct tb_bake_job tb_bake_job;
typedef struct tb_bake_scene tb_bake_scene;

typedef enum tb_result {
    TB_OK = 0,
    TB_ERR_INVALID_ARG = -1,
    TB_ERR_VULKAN_LOAD = -2,
    TB_ERR_NO_GPU = -3,
    TB_ERR_VULKAN_INIT = -4,
    TB_ERR_SHADER_LOAD = -5,
    TB_ERR_COMPUTE_FAILED = -6,
    TB_ERR_OUT_OF_MEMORY = -7,
    TB_ERR_CANCELLED = -8,
    TB_ERR_IO = -9,
    TB_ERR_EMPTY_MESH = -10,
    TB_ERR_INTERNAL = -99
} tb_result;

typedef enum tb_device_type {
    TB_DEVICE_OTHER = 0,
    TB_DEVICE_INTEGRATED = 1,
    TB_DEVICE_DISCRETE = 2,
    TB_DEVICE_VIRTUAL = 3,
    TB_DEVICE_CPU = 4
} tb_device_type;

typedef enum tb_bake_map_type {
    TB_MAP_AMBIENT_OCCLUSION = 0,
    TB_MAP_NORMAL_TANGENT = 1,
    TB_MAP_CURVATURE = 2,
    TB_MAP_MATERIAL_ID = 3,
    TB_MAP_CHANNEL_PACK = 4,
    TB_MAP_HEIGHT = 5
} tb_bake_map_type;

typedef enum tb_normal_space {
    TB_NORMAL_OPENGL = 0, /* +Y (Blender, Unity, Godot) */
    TB_NORMAL_DIRECTX = 1 /* -Y (Unreal Engine, DirectX) */
} tb_normal_space;

typedef enum tb_channel_source {
    TB_CHAN_ZERO = 0,
    TB_CHAN_ONE = 1,
    TB_CHAN_AMBIENT_OCCLUSION = 2,
    TB_CHAN_CURVATURE = 3,
    TB_CHAN_HEIGHT = 4,
    TB_CHAN_MATERIAL_ID_R = 5,
    TB_CHAN_MATERIAL_ID_G = 6,
    TB_CHAN_MATERIAL_ID_B = 7
} tb_channel_source;

typedef enum tb_job_state {
    TB_JOB_PENDING = 0,
    TB_JOB_RUNNING = 1,
    TB_JOB_COMPLETED = 2,
    TB_JOB_CANCELLED = 3,
    TB_JOB_FAILED = 4
} tb_job_state;

typedef enum tb_output_format {
    TB_FORMAT_PNG_16 = 0,
    TB_FORMAT_PNG_8_DITHERED = 1,
    TB_FORMAT_EXR_32 = 2
} tb_output_format;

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

typedef struct tb_mesh_desc {
    const float* positions;            /* vertex_count * 3 floats (world space) */
    const float* normals;              /* vertex_count * 3 floats (world space) */
    const float* uvs;                  /* vertex_count * 2 floats (required for low-poly, NULL ok for high-poly) */
    const uint32_t* indices;           /* index_count uint32s (multiple of 3) */
    uint32_t vertex_count;
    uint32_t index_count;
    /* Milestone 2 optional per-triangle & material metadata (NULL / 0 = defaults) */
    const uint32_t* face_material_ids; /* index_count / 3 uint32s (NULL = all 0) */
    const uint32_t* face_group_ids;    /* index_count / 3 uint32s for Match by Name (NULL = all 0) */
    const float* material_colors;      /* material_color_count * 3 RGB floats in [0, 1] */
    uint32_t material_color_count;
} tb_mesh_desc;

typedef struct tb_bake_desc {
    tb_bake_map_type map_type;
    uint32_t width;
    uint32_t height;
    uint32_t samples_per_texel; /* AO rays per MSAA subsample */
    uint32_t msaa_samples;      /* 1, 4, 8, or 16 native sub-texel samples */
    float max_distance;         /* Max AO ray distance (<= 0 = auto/infinite) */
    float ray_bias;             /* Surface normal offset (<= 0 = auto) */
    float cage_extrusion;       /* Virtual cage extrusion along averaged low-poly normal */
    float max_ray_distance;     /* Max projection ray length (<= 0 = auto) */
    uint32_t padding_pixels;    /* UV seam JFA dilation radius in pixels (0 = disabled) */
    tb_output_format output_format;
    const char* output_path;    /* Optional auto-save file path (NULL or "" = no disk write) */
    /* Milestone 2 additions */
    tb_normal_space normal_space; /* OpenGL (+Y) or DirectX (-Y) for TB_MAP_NORMAL_TANGENT */
    float curvature_radius;       /* World-space curvature probe radius (<= 0 = auto) */
    float curvature_strength;     /* Curvature contrast multiplier (<= 0 = default 1.5) */
    uint32_t match_by_group;      /* 0 = off, non-zero = isolate projection rays by face_group_id */
    /* Milestone 3 additions (Channel Packing, Paint Skew & Paint Offset) */
    tb_channel_source channel_r;
    tb_channel_source channel_g;
    tb_channel_source channel_b;
    tb_channel_source channel_a;
    uint32_t channel_invert_mask; /* Bitmask: bit 0=R, 1=G, 2=B, 3=A */
    const float* skew_map;        /* Optional: skew_width * skew_height floats in [0,1] (0=cage, 1=ortho) */
    uint32_t skew_width;
    uint32_t skew_height;
    const float* offset_map;      /* Optional: offset_width * offset_height floats in [0,1] (0.5=1.0x cage) */
    uint32_t offset_width;
    uint32_t offset_height;
} tb_bake_desc;

typedef struct tb_job_status {
    tb_job_state state;
    float progress;             /* 0.0 to 1.0 */
    tb_result error_code;
    double elapsed_ms;
    char stage[64];
    char error_message[256];
} tb_job_status;

TB_API tb_version tb_get_version(void);
TB_API const char* tb_result_to_string(tb_result result);

TB_API tb_result tb_init_vulkan(const tb_init_desc* desc, tb_context** out_ctx);
TB_API void tb_shutdown_vulkan(tb_context* ctx);

TB_API tb_result tb_get_device_info(const tb_context* ctx, tb_device_info* out_info);
TB_API const char* tb_get_last_error(const tb_context* ctx);

TB_API tb_result tb_test_compute(tb_context* ctx,
                                 uint32_t width,
                                 uint32_t height,
                                 float* out_rgba_f32,
                                 double* out_elapsed_ms);

/* One-shot asynchronous GPU bake API */
TB_API tb_result tb_bake_start(tb_context* ctx,
                               const tb_mesh_desc* low_poly,
                               const tb_mesh_desc* high_poly,
                               const tb_bake_desc* desc,
                               tb_bake_job** out_job);

TB_API tb_result tb_bake_get_status(const tb_bake_job* job, tb_job_status* out_status);
TB_API tb_result tb_bake_cancel(tb_bake_job* job);
TB_API tb_result tb_bake_wait(tb_bake_job* job);

TB_API tb_result tb_bake_get_pixels(const tb_bake_job* job,
                                    float* out_rgba_f32,
                                    size_t float_count);

TB_API void tb_bake_destroy(tb_bake_job* job);

/*
 * Persistent GPU Bake Scene API (Milestone 3):
 * Builds BVH + MikkTSpace tangents and uploads geometry to VRAM once,
 * enabling millisecond-scale quasi-real-time previews and fast multi-map bakes.
 */
TB_API tb_result tb_scene_create(tb_context* ctx,
                                 const tb_mesh_desc* low_poly,
                                 const tb_mesh_desc* high_poly,
                                 tb_bake_scene** out_scene);

TB_API void tb_scene_destroy(tb_bake_scene* scene);

TB_API tb_result tb_scene_render_preview(tb_bake_scene* scene,
                                         const tb_bake_desc* desc,
                                         float* out_rgba_f32,
                                         size_t float_count,
                                         double* out_elapsed_ms);

TB_API tb_result tb_scene_bake_start(tb_bake_scene* scene,
                                     const tb_bake_desc* desc,
                                     tb_bake_job** out_job);

#ifdef __cplusplus
}
#endif
