#include "vk_compute_test.hpp"

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace tb {

namespace {

struct PushConstants {
    uint32_t width;
    uint32_t height;
};

bool load_spirv_file(const std::filesystem::path& path,
                     std::vector<uint32_t>& out_words,
                     std::string& out_error) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        out_error = "Failed to open shader file: " + path.string();
        return false;
    }

    const std::streamsize byte_size = file.tellg();
    if (byte_size <= 0 || (byte_size % 4) != 0) {
        out_error = "Invalid SPIR-V file size (" + std::to_string(byte_size) +
                    " bytes): " + path.string();
        return false;
    }

    out_words.resize(static_cast<size_t>(byte_size) / sizeof(uint32_t));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(out_words.data()), byte_size)) {
        out_error = "Failed to read shader file: " + path.string();
        return false;
    }
    return true;
}

struct ComputeTestResources {
    VkDevice device = VK_NULL_HANDLE;
    const VolkDeviceTable* dt = nullptr;
    VmaAllocator allocator = VK_NULL_HANDLE;

    VkBuffer device_buffer = VK_NULL_HANDLE;
    VmaAllocation device_alloc = VK_NULL_HANDLE;

    VkBuffer staging_buffer = VK_NULL_HANDLE;
    VmaAllocation staging_alloc = VK_NULL_HANDLE;
    VmaAllocationInfo staging_alloc_info{};

    VkShaderModule shader_module = VK_NULL_HANDLE;
    VkDescriptorSetLayout desc_set_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    ~ComputeTestResources() {
        if (device == VK_NULL_HANDLE || dt == nullptr) {
            return;
        }
        if (fence != VK_NULL_HANDLE) {
            dt->vkDestroyFence(device, fence, nullptr);
        }
        if (cmd_pool != VK_NULL_HANDLE) {
            dt->vkDestroyCommandPool(device, cmd_pool, nullptr);
        }
        if (desc_pool != VK_NULL_HANDLE) {
            dt->vkDestroyDescriptorPool(device, desc_pool, nullptr);
        }
        if (pipeline != VK_NULL_HANDLE) {
            dt->vkDestroyPipeline(device, pipeline, nullptr);
        }
        if (pipeline_layout != VK_NULL_HANDLE) {
            dt->vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
        }
        if (desc_set_layout != VK_NULL_HANDLE) {
            dt->vkDestroyDescriptorSetLayout(device, desc_set_layout, nullptr);
        }
        if (shader_module != VK_NULL_HANDLE) {
            dt->vkDestroyShaderModule(device, shader_module, nullptr);
        }
        if (staging_buffer != VK_NULL_HANDLE && allocator != VK_NULL_HANDLE) {
            vmaDestroyBuffer(allocator, staging_buffer, staging_alloc);
        }
        if (device_buffer != VK_NULL_HANDLE && allocator != VK_NULL_HANDLE) {
            vmaDestroyBuffer(allocator, device_buffer, device_alloc);
        }
    }
};

} // namespace

tb_result run_compute_test(VkContext& ctx,
                           uint32_t width,
                           uint32_t height,
                           float* out_rgba_f32,
                           double* out_elapsed_ms) {
    if (width == 0 || height == 0 || out_rgba_f32 == nullptr) {
        ctx.set_last_error("Invalid arguments to tb_test_compute (width/height must be > 0 and output buffer non-null).");
        return TB_ERR_INVALID_ARG;
    }

    const uint64_t pixel_count = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
    if (pixel_count > (std::numeric_limits<uint64_t>::max() / (4u * sizeof(float)))) {
        ctx.set_last_error("Requested compute test dimensions overflow buffer size.");
        return TB_ERR_INVALID_ARG;
    }
    const VkDeviceSize buffer_size = static_cast<VkDeviceSize>(pixel_count * 4u * sizeof(float));

    const std::filesystem::path shader_path = ctx.shader_dir() / "test_gradient.comp.spv";
    std::vector<uint32_t> spirv;
    std::string load_error;
    if (!load_spirv_file(shader_path, spirv, load_error)) {
        ctx.set_last_error(std::move(load_error));
        return TB_ERR_SHADER_LOAD;
    }

    const VolkDeviceTable& dt = ctx.device_table();
    ComputeTestResources res{};
    res.device = ctx.device();
    res.dt = &dt;
    res.allocator = ctx.allocator();

    // 1. Allocate device-local storage buffer
    VkBufferCreateInfo device_buf_ci{};
    device_buf_ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    device_buf_ci.size = buffer_size;
    device_buf_ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    device_buf_ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo device_alloc_ci{};
    device_alloc_ci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

    if (vmaCreateBuffer(res.allocator, &device_buf_ci, &device_alloc_ci, &res.device_buffer,
                        &res.device_alloc, nullptr) != VK_SUCCESS) {
        ctx.set_last_error("Failed to allocate device-local Vulkan storage buffer.");
        return TB_ERR_OUT_OF_MEMORY;
    }

    // 2. Allocate host-visible staging readback buffer
    VkBufferCreateInfo staging_buf_ci{};
    staging_buf_ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    staging_buf_ci.size = buffer_size;
    staging_buf_ci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    staging_buf_ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo staging_alloc_ci{};
    staging_alloc_ci.usage = VMA_MEMORY_USAGE_AUTO;
    staging_alloc_ci.flags =
        VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;

    if (vmaCreateBuffer(res.allocator, &staging_buf_ci, &staging_alloc_ci, &res.staging_buffer,
                        &res.staging_alloc, &res.staging_alloc_info) != VK_SUCCESS) {
        ctx.set_last_error("Failed to allocate host-visible staging buffer.");
        return TB_ERR_OUT_OF_MEMORY;
    }

    // 3. Create shader module
    VkShaderModuleCreateInfo shader_ci{};
    shader_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    shader_ci.codeSize = spirv.size() * sizeof(uint32_t);
    shader_ci.pCode = spirv.data();

    if (dt.vkCreateShaderModule(res.device, &shader_ci, nullptr, &res.shader_module) !=
        VK_SUCCESS) {
        ctx.set_last_error("vkCreateShaderModule failed for test_gradient.comp.spv.");
        return TB_ERR_SHADER_LOAD;
    }

    // 4. Create descriptor set layout (binding 0 = storage buffer)
    VkDescriptorSetLayoutBinding binding{};
    binding.binding = 0;
    binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binding.descriptorCount = 1;
    binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo dsl_ci{};
    dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl_ci.bindingCount = 1;
    dsl_ci.pBindings = &binding;

    if (dt.vkCreateDescriptorSetLayout(res.device, &dsl_ci, nullptr, &res.desc_set_layout) !=
        VK_SUCCESS) {
        ctx.set_last_error("vkCreateDescriptorSetLayout failed.");
        return TB_ERR_COMPUTE_FAILED;
    }

    // 5. Create pipeline layout with push constants
    VkPushConstantRange pc_range{};
    pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pc_range.offset = 0;
    pc_range.size = sizeof(PushConstants);

    VkPipelineLayoutCreateInfo pl_ci{};
    pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount = 1;
    pl_ci.pSetLayouts = &res.desc_set_layout;
    pl_ci.pushConstantRangeCount = 1;
    pl_ci.pPushConstantRanges = &pc_range;

    if (dt.vkCreatePipelineLayout(res.device, &pl_ci, nullptr, &res.pipeline_layout) !=
        VK_SUCCESS) {
        ctx.set_last_error("vkCreatePipelineLayout failed.");
        return TB_ERR_COMPUTE_FAILED;
    }

    // 6. Create compute pipeline
    VkComputePipelineCreateInfo pipe_ci{};
    pipe_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipe_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipe_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipe_ci.stage.module = res.shader_module;
    pipe_ci.stage.pName = "main";
    pipe_ci.layout = res.pipeline_layout;

    if (dt.vkCreateComputePipelines(res.device, VK_NULL_HANDLE, 1, &pipe_ci, nullptr,
                                    &res.pipeline) != VK_SUCCESS) {
        ctx.set_last_error("vkCreateComputePipelines failed.");
        return TB_ERR_COMPUTE_FAILED;
    }

    // 7. Create descriptor pool & allocate descriptor set
    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = 1;

    VkDescriptorPoolCreateInfo dp_ci{};
    dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_ci.maxSets = 1;
    dp_ci.poolSizeCount = 1;
    dp_ci.pPoolSizes = &pool_size;

    if (dt.vkCreateDescriptorPool(res.device, &dp_ci, nullptr, &res.desc_pool) != VK_SUCCESS) {
        ctx.set_last_error("vkCreateDescriptorPool failed.");
        return TB_ERR_COMPUTE_FAILED;
    }

    VkDescriptorSetAllocateInfo ds_ai{};
    ds_ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ds_ai.descriptorPool = res.desc_pool;
    ds_ai.descriptorSetCount = 1;
    ds_ai.pSetLayouts = &res.desc_set_layout;

    VkDescriptorSet desc_set = VK_NULL_HANDLE;
    if (dt.vkAllocateDescriptorSets(res.device, &ds_ai, &desc_set) != VK_SUCCESS) {
        ctx.set_last_error("vkAllocateDescriptorSets failed.");
        return TB_ERR_COMPUTE_FAILED;
    }

    VkDescriptorBufferInfo buf_info{};
    buf_info.buffer = res.device_buffer;
    buf_info.offset = 0;
    buf_info.range = buffer_size;

    VkWriteDescriptorSet write_ds{};
    write_ds.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write_ds.dstSet = desc_set;
    write_ds.dstBinding = 0;
    write_ds.descriptorCount = 1;
    write_ds.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write_ds.pBufferInfo = &buf_info;
    dt.vkUpdateDescriptorSets(res.device, 1, &write_ds, 0, nullptr);

    // 8. Create command pool & command buffer
    VkCommandPoolCreateInfo cp_ci{};
    cp_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cp_ci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    cp_ci.queueFamilyIndex = ctx.compute_queue_family();

    if (dt.vkCreateCommandPool(res.device, &cp_ci, nullptr, &res.cmd_pool) != VK_SUCCESS) {
        ctx.set_last_error("vkCreateCommandPool failed.");
        return TB_ERR_COMPUTE_FAILED;
    }

    VkCommandBufferAllocateInfo cb_ai{};
    cb_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cb_ai.commandPool = res.cmd_pool;
    cb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cb_ai.commandBufferCount = 1;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (dt.vkAllocateCommandBuffers(res.device, &cb_ai, &cmd) != VK_SUCCESS) {
        ctx.set_last_error("vkAllocateCommandBuffers failed.");
        return TB_ERR_COMPUTE_FAILED;
    }

    // 9. Record compute dispatch + copy to staging buffer
    VkCommandBufferBeginInfo begin_info{};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

    if (dt.vkBeginCommandBuffer(cmd, &begin_info) != VK_SUCCESS) {
        ctx.set_last_error("vkBeginCommandBuffer failed.");
        return TB_ERR_COMPUTE_FAILED;
    }

    dt.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, res.pipeline);
    dt.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, res.pipeline_layout, 0, 1,
                               &desc_set, 0, nullptr);

    const PushConstants pc{width, height};
    dt.vkCmdPushConstants(cmd, res.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);

    const uint32_t group_x = (width + 15u) / 16u;
    const uint32_t group_y = (height + 15u) / 16u;
    dt.vkCmdDispatch(cmd, group_x, group_y, 1u);

    // Barrier: Compute shader write -> Transfer read
    VkBufferMemoryBarrier compute_to_transfer{};
    compute_to_transfer.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    compute_to_transfer.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    compute_to_transfer.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    compute_to_transfer.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    compute_to_transfer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    compute_to_transfer.buffer = res.device_buffer;
    compute_to_transfer.offset = 0;
    compute_to_transfer.size = buffer_size;

    dt.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &compute_to_transfer,
                            0, nullptr);

    VkBufferCopy copy_region{};
    copy_region.srcOffset = 0;
    copy_region.dstOffset = 0;
    copy_region.size = buffer_size;
    dt.vkCmdCopyBuffer(cmd, res.device_buffer, res.staging_buffer, 1, &copy_region);

    // Barrier: Transfer write -> Host read
    VkBufferMemoryBarrier transfer_to_host{};
    transfer_to_host.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    transfer_to_host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    transfer_to_host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    transfer_to_host.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    transfer_to_host.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    transfer_to_host.buffer = res.staging_buffer;
    transfer_to_host.offset = 0;
    transfer_to_host.size = buffer_size;

    dt.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0,
                            nullptr, 1, &transfer_to_host, 0, nullptr);

    if (dt.vkEndCommandBuffer(cmd) != VK_SUCCESS) {
        ctx.set_last_error("vkEndCommandBuffer failed.");
        return TB_ERR_COMPUTE_FAILED;
    }

    // 10. Submit & wait with fence
    VkFenceCreateInfo fence_ci{};
    fence_ci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (dt.vkCreateFence(res.device, &fence_ci, nullptr, &res.fence) != VK_SUCCESS) {
        ctx.set_last_error("vkCreateFence failed.");
        return TB_ERR_COMPUTE_FAILED;
    }

    VkSubmitInfo submit_info{};
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &cmd;

    const auto t_start = std::chrono::steady_clock::now();

    if (dt.vkQueueSubmit(ctx.compute_queue(), 1, &submit_info, res.fence) != VK_SUCCESS) {
        ctx.set_last_error("vkQueueSubmit failed.");
        return TB_ERR_COMPUTE_FAILED;
    }

    if (dt.vkWaitForFences(res.device, 1, &res.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        ctx.set_last_error("vkWaitForFences failed.");
        return TB_ERR_COMPUTE_FAILED;
    }

    const auto t_end = std::chrono::steady_clock::now();
    if (out_elapsed_ms != nullptr) {
        *out_elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    }

    // 11. Invalidate & copy staging data to caller buffer
    if (vmaInvalidateAllocation(res.allocator, res.staging_alloc, 0, VK_WHOLE_SIZE) != VK_SUCCESS) {
        ctx.set_last_error("vmaInvalidateAllocation failed.");
        return TB_ERR_COMPUTE_FAILED;
    }

    if (res.staging_alloc_info.pMappedData == nullptr) {
        ctx.set_last_error("Staging buffer was not persistently mapped.");
        return TB_ERR_COMPUTE_FAILED;
    }

    std::memcpy(out_rgba_f32, res.staging_alloc_info.pMappedData, static_cast<size_t>(buffer_size));
    ctx.set_last_error({});
    return TB_OK;
}

} // namespace tb
