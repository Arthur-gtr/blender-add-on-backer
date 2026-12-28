#pragma once

#include "bake_scene.hpp"
#include "bvh.hpp"
#include "turbobake_c.h"
#include "vk_context.hpp"

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace tb {

class BakeJob {
public:
    // One-shot constructor (builds GpuBakeScene on worker thread)
    BakeJob(VkContext& ctx,
            OwnedMesh low_poly,
            OwnedMesh high_poly,
            bool is_self_bake,
            tb_bake_desc desc,
            std::string output_path,
            std::vector<float> skew_data,
            std::vector<float> offset_data);

    // Cached-scene constructor (reuses existing GPU-resident GpuBakeScene)
    BakeJob(std::shared_ptr<GpuBakeScene> scene,
            tb_bake_desc desc,
            std::string output_path,
            std::vector<float> skew_data,
            std::vector<float> offset_data);

    ~BakeJob();

    BakeJob(const BakeJob&) = delete;
    BakeJob& operator=(const BakeJob&) = delete;

    void start();
    void cancel() noexcept;
    void wait();

    tb_job_status get_status() const;
    tb_result copy_pixels(float* out_rgba_f32, size_t float_count) const;

private:
    void run();
    void update_progress(float progress, const char* stage);
    void finish(tb_job_state state, tb_result code, const std::string& error_msg);

    VkContext& ctx_;
    std::shared_ptr<GpuBakeScene> cached_scene_;
    OwnedMesh low_poly_;
    OwnedMesh high_poly_;
    bool is_self_bake_ = true;
    tb_bake_desc desc_{};
    std::string output_path_;
    std::vector<float> skew_data_;
    std::vector<float> offset_data_;

    std::atomic<bool> cancel_requested_{false};
    std::thread worker_;

    mutable std::mutex mutex_;
    tb_job_status status_{};
    std::chrono::steady_clock::time_point start_time_{};
    bool finished_ = false;
    std::vector<float> output_pixels_;
};

} // namespace tb
