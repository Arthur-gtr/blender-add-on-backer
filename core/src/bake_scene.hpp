#pragma once

#include "bvh.hpp"
#include "turbobake_c.h"
#include "vk_context.hpp"

#include <atomic>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace tb {

using BakeProgressCallback = std::function<void(float progress, const char* stage)>;

struct VmaBuf {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation alloc = VK_NULL_HANDLE;
    VmaAllocationInfo info{};
    VkDeviceSize size = 0;

    void destroy(VmaAllocator allocator) noexcept;
};

struct ComputePipelineObj {
    VkShaderModule module = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;

    void destroy(VkDevice dev, const VolkDeviceTable& dt) noexcept;
};

class GpuBakeScene {
public:
    explicit GpuBakeScene(VkContext& ctx);
    ~GpuBakeScene();

    GpuBakeScene(const GpuBakeScene&) = delete;
    GpuBakeScene& operator=(const GpuBakeScene&) = delete;

    tb_result build_and_upload(const OwnedMesh& low_poly,
                               const OwnedMesh& high_poly,
                               bool is_self_bake,
                               const std::atomic<bool>& cancel_flag,
                               const BakeProgressCallback& progress_cb,
                               std::string& out_error);

    tb_result execute(const tb_bake_desc& desc,
                      const std::vector<float>& skew_data,
                      const std::vector<float>& offset_data,
                      const std::atomic<bool>& cancel_flag,
                      const BakeProgressCallback& progress_cb,
                      std::vector<float>& out_rgba_f32,
                      std::string& out_error);

    [[nodiscard]] VkContext& context() noexcept { return ctx_; }

private:
    VkContext& ctx_;
    bool initialized_ = false;
    bool is_self_bake_ = true;

    uint32_t uv_node_count_ = 0;
    uint32_t scene_node_count_ = 0;
    float bbox_diag_ = 1.0f;

    // Persistent GPU scene buffers & pipelines
    VmaBuf uv_nodes_;
    VmaBuf low_tris_;
    VmaBuf scene_nodes_;
    VmaBuf scene_tris_;
    VmaBuf scene_normals_;
    VmaBuf dummy_mask_;

    ComputePipelineObj bake_pipe_;
    ComputePipelineObj jfa_init_pipe_;
    ComputePipelineObj jfa_step_pipe_;
    ComputePipelineObj jfa_resolve_pipe_;

    std::mutex exec_mutex_;
};

} // namespace tb
