#include "bake_scene.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <vector>

namespace tb {

namespace {

struct TilePushConstants {
    uint32_t tile_x;
    uint32_t tile_y;
    uint32_t tile_w;
    uint32_t tile_h;
};
static_assert(sizeof(TilePushConstants) == 16, "TilePushConstants must be 16 bytes");

struct BakeUniforms {
    uint32_t width;
    uint32_t height;
    uint32_t samples_per_texel;
    uint32_t msaa_samples;

    uint32_t is_self_bake;
    uint32_t uv_node_count;
    uint32_t scene_node_count;
    uint32_t map_type;

    uint32_t normal_flip_y;
    uint32_t match_by_group;
    uint32_t skew_width;
    uint32_t skew_height;

    uint32_t offset_width;
    uint32_t offset_height;
    uint32_t channel_r;
    uint32_t channel_g;

    uint32_t channel_b;
    uint32_t channel_a;
    uint32_t channel_invert_mask;
    uint32_t _pad0;

    float max_distance;
    float ray_bias;
    float cage_extrusion;
    float max_ray_distance;

    float curvature_radius;
    float curvature_strength;
    float _pad1;
    float _pad2;
};
static_assert(sizeof(BakeUniforms) == 112, "BakeUniforms must match std140 layout (112 bytes)");

struct JfaInitPushConstants {
    uint32_t width;
    uint32_t height;
};

struct JfaStepPushConstants {
    uint32_t width;
    uint32_t height;
    int32_t step_size;
};

struct JfaResolvePushConstants {
    uint32_t width;
    uint32_t height;
    uint32_t max_pad_dist_sq;
};

const char* stage_name_for_map(tb_bake_map_type map_type) {
    switch (map_type) {
        case TB_MAP_NORMAL_TANGENT:
            return "Baking Normal Map";
        case TB_MAP_CURVATURE:
            return "Baking Curvature";
        case TB_MAP_MATERIAL_ID:
            return "Baking Material ID";
        case TB_MAP_CHANNEL_PACK:
            return "Baking Channel Pack";
        case TB_MAP_HEIGHT:
            return "Baking Height Map";
        case TB_MAP_AMBIENT_OCCLUSION:
        default:
            return "Baking Ambient Occlusion";
    }
}

bool load_spirv(const std::filesystem::path& path,
                std::vector<uint32_t>& out_words,
                std::string& out_error) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        out_error = "Failed to open SPIR-V shader: " + path.string();
        return false;
    }
    const std::streamsize byte_size = file.tellg();
    if (byte_size <= 0 || (byte_size % 4) != 0) {
        out_error = "Invalid SPIR-V size for shader: " + path.string();
        return false;
    }
    out_words.resize(static_cast<size_t>(byte_size) / sizeof(uint32_t));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(out_words.data()), byte_size)) {
        out_error = "Failed to read SPIR-V shader: " + path.string();
        return false;
    }
    return true;
}

bool create_compute_pipeline(VkDevice dev,
                             const VolkDeviceTable& dt,
                             const std::filesystem::path& spv_path,
                             const std::vector<VkDescriptorType>& binding_types,
                             uint32_t push_constant_size,
                             ComputePipelineObj& out_obj,
                             std::string& out_error) {
    std::vector<uint32_t> spirv;
    if (!load_spirv(spv_path, spirv, out_error)) {
        return false;
    }

    VkShaderModuleCreateInfo sm_ci{};
    sm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    sm_ci.codeSize = spirv.size() * sizeof(uint32_t);
    sm_ci.pCode = spirv.data();
    if (dt.vkCreateShaderModule(dev, &sm_ci, nullptr, &out_obj.module) != VK_SUCCESS) {
        out_error = "vkCreateShaderModule failed for " + spv_path.string();
        return false;
    }

    std::vector<VkDescriptorSetLayoutBinding> bindings(binding_types.size());
    for (size_t i = 0; i < binding_types.size(); ++i) {
        bindings[i].binding = static_cast<uint32_t>(i);
        bindings[i].descriptorType = binding_types[i];
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo dsl_ci{};
    dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl_ci.bindingCount = static_cast<uint32_t>(bindings.size());
    dsl_ci.pBindings = bindings.data();
    if (dt.vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &out_obj.dsl) != VK_SUCCESS) {
        out_error = "vkCreateDescriptorSetLayout failed for " + spv_path.string();
        return false;
    }

    VkPushConstantRange pc_range{};
    pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pc_range.offset = 0;
    pc_range.size = push_constant_size;

    VkPipelineLayoutCreateInfo pl_ci{};
    pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount = 1;
    pl_ci.pSetLayouts = &out_obj.dsl;
    if (push_constant_size > 0) {
        pl_ci.pushConstantRangeCount = 1;
        pl_ci.pPushConstantRanges = &pc_range;
    }
    if (dt.vkCreatePipelineLayout(dev, &pl_ci, nullptr, &out_obj.layout) != VK_SUCCESS) {
        out_error = "vkCreatePipelineLayout failed for " + spv_path.string();
        return false;
    }

    VkComputePipelineCreateInfo pipe_ci{};
    pipe_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipe_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipe_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipe_ci.stage.module = out_obj.module;
    pipe_ci.stage.pName = "main";
    pipe_ci.layout = out_obj.layout;
    if (dt.vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pipe_ci, nullptr, &out_obj.pipeline) !=
        VK_SUCCESS) {
        out_error = "vkCreateComputePipelines failed for " + spv_path.string();
        return false;
    }
    return true;
}

bool create_device_buffer(VmaAllocator allocator,
                          VkDeviceSize size,
                          VkBufferUsageFlags usage,
                          VmaBuf& out_buf) {
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

    out_buf.size = size;
    return vmaCreateBuffer(allocator, &bci, &aci, &out_buf.buffer, &out_buf.alloc, &out_buf.info) ==
           VK_SUCCESS;
}

bool create_host_buffer(VmaAllocator allocator,
                        VkDeviceSize size,
                        VkBufferUsageFlags usage,
                        bool for_readback,
                        VmaBuf& out_buf) {
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO;
    aci.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
                (for_readback ? VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT
                              : VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);

    out_buf.size = size;
    return vmaCreateBuffer(allocator, &bci, &aci, &out_buf.buffer, &out_buf.alloc, &out_buf.info) ==
           VK_SUCCESS;
}

void write_descriptors(VkDevice dev,
                       const VolkDeviceTable& dt,
                       VkDescriptorSet ds,
                       const std::vector<std::pair<const VmaBuf*, VkDescriptorType>>& entries) {
    std::vector<VkDescriptorBufferInfo> infos(entries.size());
    std::vector<VkWriteDescriptorSet> writes(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        infos[i].buffer = entries[i].first->buffer;
        infos[i].offset = 0;
        infos[i].range = entries[i].first->size;

        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = static_cast<uint32_t>(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = entries[i].second;
        writes[i].pBufferInfo = &infos[i];
    }
    dt.vkUpdateDescriptorSets(dev, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

void cmd_memory_barrier(const VolkDeviceTable& dt,
                        VkCommandBuffer cmd,
                        VkPipelineStageFlags src_stage,
                        VkAccessFlags src_access,
                        VkPipelineStageFlags dst_stage,
                        VkAccessFlags dst_access) {
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = src_access;
    mb.dstAccessMask = dst_access;
    dt.vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

bool submit_and_wait(VkContext& ctx, VkCommandBuffer cmd, VkFence fence, std::string& out_error) {
    const VolkDeviceTable& dt = ctx.device_table();
    if (dt.vkResetFences(ctx.device(), 1, &fence) != VK_SUCCESS) {
        out_error = "vkResetFences failed.";
        return false;
    }

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;

    {
        std::lock_guard<std::mutex> lock(ctx.queue_mutex());
        if (dt.vkQueueSubmit(ctx.compute_queue(), 1, &si, fence) != VK_SUCCESS) {
            out_error = "vkQueueSubmit failed.";
            return false;
        }
    }

    if (dt.vkWaitForFences(ctx.device(), 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        out_error = "vkWaitForFences failed.";
        return false;
    }
    return true;
}

uint32_t highest_power_of_two(uint32_t v) {
    if (v <= 1u) {
        return 1u;
    }
    uint32_t p = 1u;
    while (p < v && p <= (1u << 30u)) {
        p <<= 1u;
    }
    return p;
}

struct ExecTempResources {
    VkDevice dev = VK_NULL_HANDLE;
    const VolkDeviceTable* dt = nullptr;
    VmaAllocator alloc = VK_NULL_HANDLE;

    VmaBuf bake_pixels;
    VmaBuf final_pixels;
    VmaBuf valid_mask;
    VmaBuf seed_a;
    VmaBuf seed_b;
    VmaBuf ubo;
    VmaBuf skew_buf;
    VmaBuf offset_buf;
    VmaBuf staging_readback;

    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    ~ExecTempResources() {
        if (dev == VK_NULL_HANDLE || dt == nullptr) {
            return;
        }
        if (fence != VK_NULL_HANDLE) {
            dt->vkDestroyFence(dev, fence, nullptr);
        }
        if (cmd_pool != VK_NULL_HANDLE) {
            dt->vkDestroyCommandPool(dev, cmd_pool, nullptr);
        }
        if (desc_pool != VK_NULL_HANDLE) {
            dt->vkDestroyDescriptorPool(dev, desc_pool, nullptr);
        }
        staging_readback.destroy(alloc);
        offset_buf.destroy(alloc);
        skew_buf.destroy(alloc);
        ubo.destroy(alloc);
        seed_b.destroy(alloc);
        seed_a.destroy(alloc);
        valid_mask.destroy(alloc);
        final_pixels.destroy(alloc);
        bake_pixels.destroy(alloc);
    }
};

} // namespace

void VmaBuf::destroy(VmaAllocator allocator) noexcept {
    if (buffer != VK_NULL_HANDLE && allocator != VK_NULL_HANDLE) {
        vmaDestroyBuffer(allocator, buffer, alloc);
        buffer = VK_NULL_HANDLE;
        alloc = VK_NULL_HANDLE;
        info = {};
        size = 0;
    }
}

void ComputePipelineObj::destroy(VkDevice dev, const VolkDeviceTable& dt) noexcept {
    if (pipeline != VK_NULL_HANDLE) {
        dt.vkDestroyPipeline(dev, pipeline, nullptr);
        pipeline = VK_NULL_HANDLE;
    }
    if (layout != VK_NULL_HANDLE) {
        dt.vkDestroyPipelineLayout(dev, layout, nullptr);
        layout = VK_NULL_HANDLE;
    }
    if (dsl != VK_NULL_HANDLE) {
        dt.vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        dsl = VK_NULL_HANDLE;
    }
    if (module != VK_NULL_HANDLE) {
        dt.vkDestroyShaderModule(dev, module, nullptr);
        module = VK_NULL_HANDLE;
    }
}

GpuBakeScene::GpuBakeScene(VkContext& ctx) : ctx_(ctx) {}

GpuBakeScene::~GpuBakeScene() {
    std::lock_guard<std::mutex> lock(exec_mutex_);
    VkDevice dev = ctx_.device();
    const VolkDeviceTable& dt = ctx_.device_table();
    VmaAllocator alloc = ctx_.allocator();

    jfa_resolve_pipe_.destroy(dev, dt);
    jfa_step_pipe_.destroy(dev, dt);
    jfa_init_pipe_.destroy(dev, dt);
    bake_pipe_.destroy(dev, dt);

    dummy_mask_.destroy(alloc);
    scene_normals_.destroy(alloc);
    scene_tris_.destroy(alloc);
    scene_nodes_.destroy(alloc);
    low_tris_.destroy(alloc);
    uv_nodes_.destroy(alloc);
}

tb_result GpuBakeScene::build_and_upload(const OwnedMesh& low_poly,
                                         const OwnedMesh& high_poly,
                                         bool is_self_bake,
                                         const std::atomic<bool>& cancel_flag,
                                         const BakeProgressCallback& progress_cb,
                                         std::string& out_error) {
    std::lock_guard<std::mutex> lock(exec_mutex_);
    is_self_bake_ = is_self_bake;

    if (cancel_flag.load(std::memory_order_relaxed)) {
        return TB_ERR_CANCELLED;
    }

    if (progress_cb) {
        progress_cb(0.02f, "Building UV BVH & MikkTSpace");
    }
    UvBvhResult uv_bvh = build_uv_bvh(low_poly);
    if (uv_bvh.nodes.empty() || uv_bvh.low_tris.empty()) {
        out_error = "Low-poly mesh has no valid UV triangles inside [0, 1] x [0, 1].";
        return TB_ERR_EMPTY_MESH;
    }

    if (cancel_flag.load(std::memory_order_relaxed)) {
        return TB_ERR_CANCELLED;
    }

    if (progress_cb) {
        progress_cb(0.08f, "Building 3D Scene BVH");
    }
    const OwnedMesh& target_mesh = is_self_bake ? low_poly : high_poly;
    SceneBvhResult scene_bvh = build_scene_bvh(target_mesh);
    if (scene_bvh.nodes.empty() || scene_bvh.tris.empty()) {
        out_error = "Target mesh has no valid non-degenerate 3D triangles.";
        return TB_ERR_EMPTY_MESH;
    }

    if (cancel_flag.load(std::memory_order_relaxed)) {
        return TB_ERR_CANCELLED;
    }

    uv_node_count_ = static_cast<uint32_t>(uv_bvh.nodes.size());
    scene_node_count_ = static_cast<uint32_t>(scene_bvh.nodes.size());
    bbox_diag_ = scene_bvh.bbox_diag;

    if (progress_cb) {
        progress_cb(0.14f, "Creating Vulkan pipelines");
    }
    VkDevice dev = ctx_.device();
    const VolkDeviceTable& dt = ctx_.device_table();
    VmaAllocator alloc = ctx_.allocator();
    const auto& shader_dir = ctx_.shader_dir();

    const std::vector<VkDescriptorType> bake_bindings = {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // 0: uv_nodes
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // 1: low_tris
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // 2: scene_nodes
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // 3: scene_tris
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // 4: scene_normals
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // 5: out_pixels
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // 6: valid_mask
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // 7: skew_map
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // 8: offset_map
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, // 9: BakeUniforms
    };
    const std::vector<VkDescriptorType> two_ssbo(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    const std::vector<VkDescriptorType> four_ssbo(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);

    if (!create_compute_pipeline(dev, dt, shader_dir / "bake_maps.comp.spv", bake_bindings,
                                 sizeof(TilePushConstants), bake_pipe_, out_error) ||
        !create_compute_pipeline(dev, dt, shader_dir / "jfa_init.comp.spv", two_ssbo,
                                 sizeof(JfaInitPushConstants), jfa_init_pipe_, out_error) ||
        !create_compute_pipeline(dev, dt, shader_dir / "jfa_step.comp.spv", two_ssbo,
                                 sizeof(JfaStepPushConstants), jfa_step_pipe_, out_error) ||
        !create_compute_pipeline(dev, dt, shader_dir / "jfa_resolve.comp.spv", four_ssbo,
                                 sizeof(JfaResolvePushConstants), jfa_resolve_pipe_, out_error)) {
        return TB_ERR_SHADER_LOAD;
    }

    if (progress_cb) {
        progress_cb(0.18f, "Uploading BVH to GPU");
    }

    const VkDeviceSize uv_nodes_bytes = uv_bvh.nodes.size() * sizeof(GpuBvhNode);
    const VkDeviceSize low_tris_bytes = uv_bvh.low_tris.size() * sizeof(GpuLowPolyTri);
    const VkDeviceSize scene_nodes_bytes = scene_bvh.nodes.size() * sizeof(GpuBvhNode);
    const VkDeviceSize scene_tris_bytes = scene_bvh.tris.size() * sizeof(GpuSceneTri);
    const VkDeviceSize scene_nrms_bytes = scene_bvh.tri_normals.size() * sizeof(GpuSceneTriNormals);
    const VkDeviceSize dummy_bytes = sizeof(float);

    const VkBufferUsageFlags ro_usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    if (!create_device_buffer(alloc, uv_nodes_bytes, ro_usage, uv_nodes_) ||
        !create_device_buffer(alloc, low_tris_bytes, ro_usage, low_tris_) ||
        !create_device_buffer(alloc, scene_nodes_bytes, ro_usage, scene_nodes_) ||
        !create_device_buffer(alloc, scene_tris_bytes, ro_usage, scene_tris_) ||
        !create_device_buffer(alloc, scene_nrms_bytes, ro_usage, scene_normals_) ||
        !create_host_buffer(alloc, dummy_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false,
                            dummy_mask_)) {
        out_error = "Failed to allocate persistent GPU scene buffers.";
        return TB_ERR_OUT_OF_MEMORY;
    }

    const float zero_f = 0.0f;
    std::memcpy(dummy_mask_.info.pMappedData, &zero_f, sizeof(float));
    vmaFlushAllocation(alloc, dummy_mask_.alloc, 0, VK_WHOLE_SIZE);

    const VkDeviceSize total_upload =
        uv_nodes_bytes + low_tris_bytes + scene_nodes_bytes + scene_tris_bytes + scene_nrms_bytes;
    VmaBuf staging;
    if (!create_host_buffer(alloc, total_upload, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false,
                            staging)) {
        out_error = "Failed to allocate staging buffer for BVH upload.";
        return TB_ERR_OUT_OF_MEMORY;
    }

    auto* dst = static_cast<unsigned char*>(staging.info.pMappedData);
    VkDeviceSize off = 0;
    const VkDeviceSize off_uv_nodes = off;
    std::memcpy(dst + off, uv_bvh.nodes.data(), static_cast<size_t>(uv_nodes_bytes));
    off += uv_nodes_bytes;
    const VkDeviceSize off_low_tris = off;
    std::memcpy(dst + off, uv_bvh.low_tris.data(), static_cast<size_t>(low_tris_bytes));
    off += low_tris_bytes;
    const VkDeviceSize off_scene_nodes = off;
    std::memcpy(dst + off, scene_bvh.nodes.data(), static_cast<size_t>(scene_nodes_bytes));
    off += scene_nodes_bytes;
    const VkDeviceSize off_scene_tris = off;
    std::memcpy(dst + off, scene_bvh.tris.data(), static_cast<size_t>(scene_tris_bytes));
    off += scene_tris_bytes;
    const VkDeviceSize off_scene_nrms = off;
    std::memcpy(dst + off, scene_bvh.tri_normals.data(), static_cast<size_t>(scene_nrms_bytes));
    vmaFlushAllocation(alloc, staging.alloc, 0, VK_WHOLE_SIZE);

    // One-shot command pool + fence for upload
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    auto cleanup_upload = [&]() {
        if (fence != VK_NULL_HANDLE) dt.vkDestroyFence(dev, fence, nullptr);
        if (cmd_pool != VK_NULL_HANDLE) dt.vkDestroyCommandPool(dev, cmd_pool, nullptr);
        staging.destroy(alloc);
    };

    VkCommandPoolCreateInfo cp_ci{};
    cp_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cp_ci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    cp_ci.queueFamilyIndex = ctx_.compute_queue_family();
    if (dt.vkCreateCommandPool(dev, &cp_ci, nullptr, &cmd_pool) != VK_SUCCESS) {
        cleanup_upload();
        out_error = "vkCreateCommandPool failed (scene upload).";
        return TB_ERR_COMPUTE_FAILED;
    }

    VkCommandBufferAllocateInfo cb_ai{};
    cb_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cb_ai.commandPool = cmd_pool;
    cb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cb_ai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (dt.vkAllocateCommandBuffers(dev, &cb_ai, &cmd) != VK_SUCCESS) {
        cleanup_upload();
        out_error = "vkAllocateCommandBuffers failed (scene upload).";
        return TB_ERR_COMPUTE_FAILED;
    }

    VkFenceCreateInfo fence_ci{};
    fence_ci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (dt.vkCreateFence(dev, &fence_ci, nullptr, &fence) != VK_SUCCESS) {
        cleanup_upload();
        out_error = "vkCreateFence failed (scene upload).";
        return TB_ERR_COMPUTE_FAILED;
    }

    VkCommandBufferBeginInfo begin_ci{};
    begin_ci.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_ci.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (dt.vkBeginCommandBuffer(cmd, &begin_ci) != VK_SUCCESS) {
        cleanup_upload();
        out_error = "vkBeginCommandBuffer failed (scene upload).";
        return TB_ERR_COMPUTE_FAILED;
    }

    auto copy_chunk = [&](VkDeviceSize src_off, VkBuffer dst_buf, VkDeviceSize sz) {
        VkBufferCopy reg{};
        reg.srcOffset = src_off;
        reg.dstOffset = 0;
        reg.size = sz;
        dt.vkCmdCopyBuffer(cmd, staging.buffer, dst_buf, 1, &reg);
    };
    copy_chunk(off_uv_nodes, uv_nodes_.buffer, uv_nodes_bytes);
    copy_chunk(off_low_tris, low_tris_.buffer, low_tris_bytes);
    copy_chunk(off_scene_nodes, scene_nodes_.buffer, scene_nodes_bytes);
    copy_chunk(off_scene_tris, scene_tris_.buffer, scene_tris_bytes);
    copy_chunk(off_scene_nrms, scene_normals_.buffer, scene_nrms_bytes);

    cmd_memory_barrier(dt, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);

    if (dt.vkEndCommandBuffer(cmd) != VK_SUCCESS || !submit_and_wait(ctx_, cmd, fence, out_error)) {
        cleanup_upload();
        return TB_ERR_COMPUTE_FAILED;
    }

    cleanup_upload();
    initialized_ = true;
    return TB_OK;
}

tb_result GpuBakeScene::execute(const tb_bake_desc& desc,
                                const std::vector<float>& skew_data,
                                const std::vector<float>& offset_data,
                                const std::atomic<bool>& cancel_flag,
                                const BakeProgressCallback& progress_cb,
                                std::vector<float>& out_rgba_f32,
                                std::string& out_error) {
    std::lock_guard<std::mutex> lock(exec_mutex_);
    if (!initialized_) {
        out_error = "GpuBakeScene is not initialized.";
        return TB_ERR_INTERNAL;
    }

    const uint64_t pixel_count = static_cast<uint64_t>(desc.width) * desc.height;
    if (pixel_count == 0 || pixel_count > (std::numeric_limits<uint64_t>::max() / 16u)) {
        out_error = "Invalid bake dimensions.";
        return TB_ERR_INVALID_ARG;
    }

    const VolkDeviceTable& dt = ctx_.device_table();
    ExecTempResources tmp{};
    tmp.dev = ctx_.device();
    tmp.dt = &dt;
    tmp.alloc = ctx_.allocator();

    const bool use_padding = (desc.padding_pixels > 0u);
    const VkDeviceSize pixel_bytes = static_cast<VkDeviceSize>(pixel_count * 4u * sizeof(float));
    const VkDeviceSize mask_bytes = static_cast<VkDeviceSize>(pixel_count * sizeof(uint32_t));
    const VkDeviceSize seed_bytes = static_cast<VkDeviceSize>(pixel_count * 2u * sizeof(int32_t));

    if (!create_device_buffer(tmp.alloc, pixel_bytes,
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                              tmp.bake_pixels) ||
        !create_device_buffer(tmp.alloc, mask_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                              tmp.valid_mask) ||
        !create_host_buffer(tmp.alloc, sizeof(BakeUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                            false, tmp.ubo) ||
        !create_host_buffer(tmp.alloc, pixel_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true,
                            tmp.staging_readback)) {
        out_error = "Failed to allocate GPU buffers for bake execution.";
        return TB_ERR_OUT_OF_MEMORY;
    }

    if (use_padding) {
        if (!create_device_buffer(tmp.alloc, pixel_bytes,
                                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                  tmp.final_pixels) ||
            !create_device_buffer(tmp.alloc, seed_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                  tmp.seed_a) ||
            !create_device_buffer(tmp.alloc, seed_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                  tmp.seed_b)) {
            out_error = "Failed to allocate GPU buffers for JFA padding.";
            return TB_ERR_OUT_OF_MEMORY;
        }
    }

    const VmaBuf* skew_ptr = &dummy_mask_;
    const bool has_skew = !skew_data.empty() && desc.skew_width > 0 && desc.skew_height > 0;
    if (has_skew) {
        const VkDeviceSize sb = skew_data.size() * sizeof(float);
        if (!create_host_buffer(tmp.alloc, sb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false,
                                tmp.skew_buf)) {
            out_error = "Failed to allocate skew mask buffer.";
            return TB_ERR_OUT_OF_MEMORY;
        }
        std::memcpy(tmp.skew_buf.info.pMappedData, skew_data.data(), static_cast<size_t>(sb));
        vmaFlushAllocation(tmp.alloc, tmp.skew_buf.alloc, 0, VK_WHOLE_SIZE);
        skew_ptr = &tmp.skew_buf;
    }

    const VmaBuf* offset_ptr = &dummy_mask_;
    const bool has_offset = !offset_data.empty() && desc.offset_width > 0 && desc.offset_height > 0;
    if (has_offset) {
        const VkDeviceSize ob = offset_data.size() * sizeof(float);
        if (!create_host_buffer(tmp.alloc, ob, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false,
                                tmp.offset_buf)) {
            out_error = "Failed to allocate offset mask buffer.";
            return TB_ERR_OUT_OF_MEMORY;
        }
        std::memcpy(tmp.offset_buf.info.pMappedData, offset_data.data(), static_cast<size_t>(ob));
        vmaFlushAllocation(tmp.alloc, tmp.offset_buf.alloc, 0, VK_WHOLE_SIZE);
        offset_ptr = &tmp.offset_buf;
    }

    // Fill BakeUniforms UBO
    const uint32_t msaa = std::max(1u, desc.msaa_samples);
    const uint32_t spp = std::max(1u, desc.samples_per_texel);

    BakeUniforms ubo{};
    ubo.width = desc.width;
    ubo.height = desc.height;
    ubo.samples_per_texel = spp;
    ubo.msaa_samples = msaa;
    ubo.is_self_bake = is_self_bake_ ? 1u : 0u;
    ubo.uv_node_count = uv_node_count_;
    ubo.scene_node_count = scene_node_count_;
    ubo.map_type = static_cast<uint32_t>(desc.map_type);
    ubo.normal_flip_y = (desc.normal_space == TB_NORMAL_DIRECTX) ? 1u : 0u;
    ubo.match_by_group = (desc.match_by_group != 0u) ? 1u : 0u;
    ubo.skew_width = has_skew ? desc.skew_width : 0u;
    ubo.skew_height = has_skew ? desc.skew_height : 0u;
    ubo.offset_width = has_offset ? desc.offset_width : 0u;
    ubo.offset_height = has_offset ? desc.offset_height : 0u;
    ubo.channel_r = static_cast<uint32_t>(desc.channel_r);
    ubo.channel_g = static_cast<uint32_t>(desc.channel_g);
    ubo.channel_b = static_cast<uint32_t>(desc.channel_b);
    ubo.channel_a = static_cast<uint32_t>(desc.channel_a);
    ubo.channel_invert_mask = desc.channel_invert_mask;
    ubo.max_distance = (desc.max_distance > 0.0f) ? desc.max_distance : bbox_diag_;
    ubo.ray_bias = (desc.ray_bias > 0.0f) ? desc.ray_bias : std::max(1e-4f, bbox_diag_ * 1e-4f);
    ubo.cage_extrusion =
        (desc.cage_extrusion > 0.0f) ? desc.cage_extrusion : bbox_diag_ * 0.05f;
    ubo.max_ray_distance =
        (desc.max_ray_distance > 0.0f) ? desc.max_ray_distance : bbox_diag_ * 0.5f;
    ubo.curvature_radius = (desc.curvature_radius > 0.0f)
                               ? desc.curvature_radius
                               : std::max(1e-4f, bbox_diag_ * 0.015f);
    ubo.curvature_strength = (desc.curvature_strength > 0.0f) ? desc.curvature_strength : 1.5f;

    std::memcpy(tmp.ubo.info.pMappedData, &ubo, sizeof(ubo));
    vmaFlushAllocation(tmp.alloc, tmp.ubo.alloc, 0, VK_WHOLE_SIZE);

    // Command pool, command buffer, fence, descriptor pool
    VkCommandPoolCreateInfo cp_ci{};
    cp_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cp_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cp_ci.queueFamilyIndex = ctx_.compute_queue_family();
    if (dt.vkCreateCommandPool(tmp.dev, &cp_ci, nullptr, &tmp.cmd_pool) != VK_SUCCESS) {
        out_error = "vkCreateCommandPool failed.";
        return TB_ERR_COMPUTE_FAILED;
    }

    VkCommandBufferAllocateInfo cb_ai{};
    cb_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cb_ai.commandPool = tmp.cmd_pool;
    cb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cb_ai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (dt.vkAllocateCommandBuffers(tmp.dev, &cb_ai, &cmd) != VK_SUCCESS) {
        out_error = "vkAllocateCommandBuffers failed.";
        return TB_ERR_COMPUTE_FAILED;
    }

    VkFenceCreateInfo fence_ci{};
    fence_ci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (dt.vkCreateFence(tmp.dev, &fence_ci, nullptr, &tmp.fence) != VK_SUCCESS) {
        out_error = "vkCreateFence failed.";
        return TB_ERR_COMPUTE_FAILED;
    }

    std::array<VkDescriptorPoolSize, 2> pool_sizes{};
    pool_sizes[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_sizes[0].descriptorCount = use_padding ? 23u : 9u;
    pool_sizes[1].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    pool_sizes[1].descriptorCount = 1u;

    VkDescriptorPoolCreateInfo dp_ci{};
    dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_ci.maxSets = use_padding ? 6u : 1u;
    dp_ci.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
    dp_ci.pPoolSizes = pool_sizes.data();
    if (dt.vkCreateDescriptorPool(tmp.dev, &dp_ci, nullptr, &tmp.desc_pool) != VK_SUCCESS) {
        out_error = "vkCreateDescriptorPool failed.";
        return TB_ERR_COMPUTE_FAILED;
    }

    auto alloc_ds = [&](VkDescriptorSetLayout layout, VkDescriptorSet& out_ds) -> bool {
        VkDescriptorSetAllocateInfo ds_ai{};
        ds_ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ds_ai.descriptorPool = tmp.desc_pool;
        ds_ai.descriptorSetCount = 1;
        ds_ai.pSetLayouts = &layout;
        return dt.vkAllocateDescriptorSets(tmp.dev, &ds_ai, &out_ds) == VK_SUCCESS;
    };

    VkDescriptorSet bake_ds = VK_NULL_HANDLE;
    if (!alloc_ds(bake_pipe_.dsl, bake_ds)) {
        out_error = "Failed to allocate bake descriptor set.";
        return TB_ERR_COMPUTE_FAILED;
    }
    write_descriptors(
        tmp.dev, dt, bake_ds,
        {
            {&uv_nodes_, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            {&low_tris_, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            {&scene_nodes_, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            {&scene_tris_, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            {&scene_normals_, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            {&tmp.bake_pixels, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            {&tmp.valid_mask, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            {skew_ptr, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            {offset_ptr, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            {&tmp.ubo, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
        });

    VkDescriptorSet jfa_init_ds = VK_NULL_HANDLE;
    VkDescriptorSet jfa_step_ab_ds = VK_NULL_HANDLE;
    VkDescriptorSet jfa_step_ba_ds = VK_NULL_HANDLE;
    VkDescriptorSet jfa_resolve_a_ds = VK_NULL_HANDLE;
    VkDescriptorSet jfa_resolve_b_ds = VK_NULL_HANDLE;
    if (use_padding) {
        if (!alloc_ds(jfa_init_pipe_.dsl, jfa_init_ds) ||
            !alloc_ds(jfa_step_pipe_.dsl, jfa_step_ab_ds) ||
            !alloc_ds(jfa_step_pipe_.dsl, jfa_step_ba_ds) ||
            !alloc_ds(jfa_resolve_pipe_.dsl, jfa_resolve_a_ds) ||
            !alloc_ds(jfa_resolve_pipe_.dsl, jfa_resolve_b_ds)) {
            out_error = "Failed to allocate JFA descriptor sets.";
            return TB_ERR_COMPUTE_FAILED;
        }
        write_descriptors(tmp.dev, dt, jfa_init_ds,
                          {{&tmp.valid_mask, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                           {&tmp.seed_a, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}});
        write_descriptors(tmp.dev, dt, jfa_step_ab_ds,
                          {{&tmp.seed_a, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                           {&tmp.seed_b, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}});
        write_descriptors(tmp.dev, dt, jfa_step_ba_ds,
                          {{&tmp.seed_b, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                           {&tmp.seed_a, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}});
        write_descriptors(tmp.dev, dt, jfa_resolve_a_ds,
                          {{&tmp.valid_mask, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                           {&tmp.seed_a, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                           {&tmp.bake_pixels, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                           {&tmp.final_pixels, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}});
        write_descriptors(tmp.dev, dt, jfa_resolve_b_ds,
                          {{&tmp.valid_mask, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                           {&tmp.seed_b, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                           {&tmp.bake_pixels, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                           {&tmp.final_pixels, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}});
    }

    // Tiled compute dispatch
    const bool heavy_ao =
        (desc.map_type == TB_MAP_AMBIENT_OCCLUSION) ||
        (desc.map_type == TB_MAP_CHANNEL_PACK &&
         (desc.channel_r == TB_CHAN_AMBIENT_OCCLUSION ||
          desc.channel_g == TB_CHAN_AMBIENT_OCCLUSION ||
          desc.channel_b == TB_CHAN_AMBIENT_OCCLUSION ||
          desc.channel_a == TB_CHAN_AMBIENT_OCCLUSION));

    uint32_t tile_size = 256u;
    if (heavy_ao) {
        const uint32_t work = msaa * spp;
        if (work >= 512u) {
            tile_size = 64u;
        } else if (work >= 128u) {
            tile_size = 128u;
        }
    } else if (desc.map_type == TB_MAP_CURVATURE && msaa >= 8u) {
        tile_size = 128u;
    }

    const char* stage_label = stage_name_for_map(desc.map_type);
    const uint32_t tiles_x = (desc.width + tile_size - 1u) / tile_size;
    const uint32_t tiles_y = (desc.height + tile_size - 1u) / tile_size;
    const uint32_t total_tiles = tiles_x * tiles_y;
    uint32_t done_tiles = 0u;

    VkCommandBufferBeginInfo begin_ci{};
    begin_ci.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_ci.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

    for (uint32_t ty = 0; ty < tiles_y; ++ty) {
        for (uint32_t tx = 0; tx < tiles_x; ++tx) {
            if (cancel_flag.load(std::memory_order_relaxed)) {
                return TB_ERR_CANCELLED;
            }

            const uint32_t tile_x = tx * tile_size;
            const uint32_t tile_y = ty * tile_size;
            const uint32_t tile_w = std::min(tile_size, desc.width - tile_x);
            const uint32_t tile_h = std::min(tile_size, desc.height - tile_y);

            if (dt.vkResetCommandBuffer(cmd, 0) != VK_SUCCESS ||
                dt.vkBeginCommandBuffer(cmd, &begin_ci) != VK_SUCCESS) {
                out_error = "Failed to begin bake tile command buffer.";
                return TB_ERR_COMPUTE_FAILED;
            }

            dt.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bake_pipe_.pipeline);
            dt.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bake_pipe_.layout, 0, 1,
                                       &bake_ds, 0, nullptr);

            const TilePushConstants tpc{tile_x, tile_y, tile_w, tile_h};
            dt.vkCmdPushConstants(cmd, bake_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                  sizeof(tpc), &tpc);
            dt.vkCmdDispatch(cmd, (tile_w + 7u) / 8u, (tile_h + 7u) / 8u, 1u);

            if (dt.vkEndCommandBuffer(cmd) != VK_SUCCESS ||
                !submit_and_wait(ctx_, cmd, tmp.fence, out_error)) {
                return TB_ERR_COMPUTE_FAILED;
            }

            done_tiles += 1u;
            if (progress_cb) {
                const float frac = static_cast<float>(done_tiles) / static_cast<float>(total_tiles);
                progress_cb(0.20f + frac * 0.65f, stage_label);
            }
        }
    }

    if (cancel_flag.load(std::memory_order_relaxed)) {
        return TB_ERR_CANCELLED;
    }

    // JFA UV padding + Readback
    if (dt.vkResetCommandBuffer(cmd, 0) != VK_SUCCESS ||
        dt.vkBeginCommandBuffer(cmd, &begin_ci) != VK_SUCCESS) {
        out_error = "Failed to begin post-process/readback command buffer.";
        return TB_ERR_COMPUTE_FAILED;
    }

    VkBuffer result_gpu_buffer = tmp.bake_pixels.buffer;

    if (use_padding) {
        if (progress_cb) {
            progress_cb(0.86f, "Padding UV seams (JFA)");
        }
        const uint32_t gx = (desc.width + 15u) / 16u;
        const uint32_t gy = (desc.height + 15u) / 16u;

        cmd_memory_barrier(dt, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);

        dt.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, jfa_init_pipe_.pipeline);
        dt.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, jfa_init_pipe_.layout, 0, 1,
                                   &jfa_init_ds, 0, nullptr);
        const JfaInitPushConstants init_pc{desc.width, desc.height};
        dt.vkCmdPushConstants(cmd, jfa_init_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                              sizeof(init_pc), &init_pc);
        dt.vkCmdDispatch(cmd, gx, gy, 1u);

        cmd_memory_barrier(dt, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);

        const uint32_t max_dim = std::max(desc.width, desc.height);
        const uint32_t max_radius = std::min(desc.padding_pixels, max_dim);
        uint32_t step = highest_power_of_two(max_radius);
        bool seed_in_a = true;

        dt.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, jfa_step_pipe_.pipeline);
        while (step >= 1u) {
            VkDescriptorSet step_ds = seed_in_a ? jfa_step_ab_ds : jfa_step_ba_ds;
            dt.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, jfa_step_pipe_.layout,
                                       0, 1, &step_ds, 0, nullptr);
            const JfaStepPushConstants step_pc{desc.width, desc.height, static_cast<int32_t>(step)};
            dt.vkCmdPushConstants(cmd, jfa_step_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                  sizeof(step_pc), &step_pc);
            dt.vkCmdDispatch(cmd, gx, gy, 1u);

            cmd_memory_barrier(dt, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_ACCESS_SHADER_READ_BIT);

            seed_in_a = !seed_in_a;
            step >>= 1u;
        }

        dt.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, jfa_resolve_pipe_.pipeline);
        VkDescriptorSet resolve_ds = seed_in_a ? jfa_resolve_a_ds : jfa_resolve_b_ds;
        dt.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, jfa_resolve_pipe_.layout, 0,
                                   1, &resolve_ds, 0, nullptr);
        const uint64_t pad_sq64 =
            static_cast<uint64_t>(desc.padding_pixels) * static_cast<uint64_t>(desc.padding_pixels);
        const uint32_t pad_sq = static_cast<uint32_t>(
            std::min<uint64_t>(pad_sq64, std::numeric_limits<uint32_t>::max()));
        const JfaResolvePushConstants resolve_pc{desc.width, desc.height, pad_sq};
        dt.vkCmdPushConstants(cmd, jfa_resolve_pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                              sizeof(resolve_pc), &resolve_pc);
        dt.vkCmdDispatch(cmd, gx, gy, 1u);

        result_gpu_buffer = tmp.final_pixels.buffer;
    }

    cmd_memory_barrier(dt, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);

    VkBufferCopy readback_region{};
    readback_region.srcOffset = 0;
    readback_region.dstOffset = 0;
    readback_region.size = pixel_bytes;
    dt.vkCmdCopyBuffer(cmd, result_gpu_buffer, tmp.staging_readback.buffer, 1, &readback_region);

    cmd_memory_barrier(dt, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);

    if (dt.vkEndCommandBuffer(cmd) != VK_SUCCESS ||
        !submit_and_wait(ctx_, cmd, tmp.fence, out_error)) {
        return TB_ERR_COMPUTE_FAILED;
    }

    if (progress_cb) {
        progress_cb(0.94f, "Reading back GPU result");
    }

    if (vmaInvalidateAllocation(tmp.alloc, tmp.staging_readback.alloc, 0, VK_WHOLE_SIZE) !=
        VK_SUCCESS) {
        out_error = "vmaInvalidateAllocation failed on readback buffer.";
        return TB_ERR_COMPUTE_FAILED;
    }

    out_rgba_f32.resize(static_cast<size_t>(pixel_count * 4u));
    std::memcpy(out_rgba_f32.data(), tmp.staging_readback.info.pMappedData,
                static_cast<size_t>(pixel_bytes));
    return TB_OK;
}

} // namespace tb
