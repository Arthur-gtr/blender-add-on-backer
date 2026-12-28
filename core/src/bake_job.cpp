#include "bake_job.hpp"

#include "image_io.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <exception>

namespace tb {

namespace {

void copy_cstr(char* dst, size_t dst_size, const char* src) {
    if (dst_size == 0) {
        return;
    }
    if (src == nullptr) {
        dst[0] = '\0';
        return;
    }
    std::snprintf(dst, dst_size, "%s", src);
}

} // namespace

BakeJob::BakeJob(VkContext& ctx,
                 OwnedMesh low_poly,
                 OwnedMesh high_poly,
                 bool is_self_bake,
                 tb_bake_desc desc,
                 std::string output_path,
                 std::vector<float> skew_data,
                 std::vector<float> offset_data)
    : ctx_(ctx),
      low_poly_(std::move(low_poly)),
      high_poly_(std::move(high_poly)),
      is_self_bake_(is_self_bake),
      desc_(desc),
      output_path_(std::move(output_path)),
      skew_data_(std::move(skew_data)),
      offset_data_(std::move(offset_data)) {
    desc_.output_path = output_path_.empty() ? nullptr : output_path_.c_str();
    desc_.skew_map = skew_data_.empty() ? nullptr : skew_data_.data();
    desc_.offset_map = offset_data_.empty() ? nullptr : offset_data_.data();
    status_.state = TB_JOB_PENDING;
    status_.progress = 0.0f;
    status_.error_code = TB_OK;
    status_.elapsed_ms = 0.0;
    copy_cstr(status_.stage, sizeof(status_.stage), "Pending");
    status_.error_message[0] = '\0';
}

BakeJob::BakeJob(std::shared_ptr<GpuBakeScene> scene,
                 tb_bake_desc desc,
                 std::string output_path,
                 std::vector<float> skew_data,
                 std::vector<float> offset_data)
    : ctx_(scene->context()),
      cached_scene_(std::move(scene)),
      desc_(desc),
      output_path_(std::move(output_path)),
      skew_data_(std::move(skew_data)),
      offset_data_(std::move(offset_data)) {
    desc_.output_path = output_path_.empty() ? nullptr : output_path_.c_str();
    desc_.skew_map = skew_data_.empty() ? nullptr : skew_data_.data();
    desc_.offset_map = offset_data_.empty() ? nullptr : offset_data_.data();
    status_.state = TB_JOB_PENDING;
    status_.progress = 0.0f;
    status_.error_code = TB_OK;
    status_.elapsed_ms = 0.0;
    copy_cstr(status_.stage, sizeof(status_.stage), "Pending");
    status_.error_message[0] = '\0';
}

BakeJob::~BakeJob() {
    cancel();
    wait();
}

void BakeJob::start() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        start_time_ = std::chrono::steady_clock::now();
        status_.state = TB_JOB_RUNNING;
        status_.progress = 0.0f;
        copy_cstr(status_.stage, sizeof(status_.stage), "Starting");
    }
    worker_ = std::thread(&BakeJob::run, this);
}

void BakeJob::cancel() noexcept {
    cancel_requested_.store(true, std::memory_order_relaxed);
}

void BakeJob::wait() {
    if (worker_.joinable()) {
        worker_.join();
    }
}

tb_job_status BakeJob::get_status() const {
    std::lock_guard<std::mutex> lock(mutex_);
    tb_job_status copy = status_;
    if (!finished_ && copy.state == TB_JOB_RUNNING) {
        const auto now = std::chrono::steady_clock::now();
        copy.elapsed_ms = std::chrono::duration<double, std::milli>(now - start_time_).count();
    }
    return copy;
}

tb_result BakeJob::copy_pixels(float* out_rgba_f32, size_t float_count) const {
    if (out_rgba_f32 == nullptr) {
        return TB_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (status_.state != TB_JOB_COMPLETED || output_pixels_.empty()) {
        return TB_ERR_COMPUTE_FAILED;
    }
    if (float_count < output_pixels_.size()) {
        return TB_ERR_INVALID_ARG;
    }
    std::memcpy(out_rgba_f32, output_pixels_.data(), output_pixels_.size() * sizeof(float));
    return TB_OK;
}

void BakeJob::update_progress(float progress, const char* stage) {
    std::lock_guard<std::mutex> lock(mutex_);
    status_.progress = std::clamp(progress, 0.0f, 1.0f);
    if (stage != nullptr) {
        copy_cstr(status_.stage, sizeof(status_.stage), stage);
    }
}

void BakeJob::finish(tb_job_state state, tb_result code, const std::string& error_msg) {
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(mutex_);
    status_.state = state;
    status_.error_code = code;
    status_.elapsed_ms = std::chrono::duration<double, std::milli>(now - start_time_).count();
    if (state == TB_JOB_COMPLETED) {
        status_.progress = 1.0f;
        copy_cstr(status_.stage, sizeof(status_.stage), "Completed");
        status_.error_message[0] = '\0';
    } else if (state == TB_JOB_CANCELLED) {
        copy_cstr(status_.stage, sizeof(status_.stage), "Cancelled");
        copy_cstr(status_.error_message, sizeof(status_.error_message), "Bake cancelled by user.");
    } else {
        copy_cstr(status_.stage, sizeof(status_.stage), "Failed");
        copy_cstr(status_.error_message, sizeof(status_.error_message), error_msg.c_str());
    }
    finished_ = true;
}

void BakeJob::run() {
    try {
        if (cancel_requested_.load(std::memory_order_relaxed)) {
            finish(TB_JOB_CANCELLED, TB_ERR_CANCELLED, {});
            return;
        }

        auto cb = [this](float p, const char* s) { update_progress(p, s); };
        std::shared_ptr<GpuBakeScene> scene = cached_scene_;
        std::string err;

        if (!scene) {
            scene = std::make_shared<GpuBakeScene>(ctx_);
            const tb_result build_res =
                scene->build_and_upload(low_poly_, high_poly_, is_self_bake_, cancel_requested_,
                                        cb, err);
            if (build_res == TB_ERR_CANCELLED) {
                finish(TB_JOB_CANCELLED, TB_ERR_CANCELLED, {});
                return;
            }
            if (build_res != TB_OK) {
                finish(TB_JOB_FAILED, build_res, err);
                return;
            }
        }

        std::vector<float> pixels;
        const tb_result gpu_res =
            scene->execute(desc_, skew_data_, offset_data_, cancel_requested_, cb, pixels, err);

        if (gpu_res == TB_ERR_CANCELLED) {
            finish(TB_JOB_CANCELLED, TB_ERR_CANCELLED, {});
            return;
        }
        if (gpu_res != TB_OK) {
            finish(TB_JOB_FAILED, gpu_res, err);
            return;
        }

        if (!output_path_.empty()) {
            const char* save_label =
                (desc_.output_format == TB_FORMAT_EXR_32) ? "Saving EXR 32-bit" : "Saving PNG";
            update_progress(0.96f, save_label);
            std::string io_err;
            if (!save_image(output_path_, desc_.width, desc_.height, pixels.data(),
                            desc_.output_format, io_err)) {
                finish(TB_JOB_FAILED, TB_ERR_IO, io_err);
                return;
            }
        }

        {
            std::lock_guard<std::mutex> lock(mutex_);
            output_pixels_ = std::move(pixels);
        }
        finish(TB_JOB_COMPLETED, TB_OK, {});
    } catch (const std::exception& ex) {
        finish(TB_JOB_FAILED, TB_ERR_INTERNAL, ex.what());
    } catch (...) {
        finish(TB_JOB_FAILED, TB_ERR_INTERNAL, "Unknown internal exception during bake.");
    }
}

} // namespace tb
