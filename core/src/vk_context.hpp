#pragma once

#include "turbobake_c.h"

#include <volk.h>
#include <vk_mem_alloc.h>

#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>

namespace tb {

class VkContext {
public:
    VkContext() = default;
    ~VkContext();

    VkContext(const VkContext&) = delete;
    VkContext& operator=(const VkContext&) = delete;
    VkContext(VkContext&&) = delete;
    VkContext& operator=(VkContext&&) = delete;

    tb_result init(const tb_init_desc& desc);
    void shutdown() noexcept;

    [[nodiscard]] VkInstance instance() const noexcept { return instance_; }
    [[nodiscard]] VkPhysicalDevice physical_device() const noexcept { return physical_device_; }
    [[nodiscard]] VkDevice device() const noexcept { return device_; }
    [[nodiscard]] const VolkDeviceTable& device_table() const noexcept { return device_table_; }
    [[nodiscard]] VkQueue compute_queue() const noexcept { return compute_queue_; }
    [[nodiscard]] uint32_t compute_queue_family() const noexcept { return compute_queue_family_; }
    [[nodiscard]] VmaAllocator allocator() const noexcept { return allocator_; }
    [[nodiscard]] std::mutex& queue_mutex() noexcept { return queue_mutex_; }

    [[nodiscard]] const std::filesystem::path& shader_dir() const noexcept { return shader_dir_; }
    [[nodiscard]] const tb_device_info& device_info() const noexcept { return device_info_; }

    [[nodiscard]] const std::string& last_error() const noexcept { return last_error_; }
    void set_last_error(std::string message) { last_error_ = std::move(message); }

private:
    VkInstance instance_ = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debug_messenger_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VolkDeviceTable device_table_{};
    VkQueue compute_queue_ = VK_NULL_HANDLE;
    uint32_t compute_queue_family_ = UINT32_MAX;
    VmaAllocator allocator_ = VK_NULL_HANDLE;

    std::filesystem::path shader_dir_;
    tb_device_info device_info_{};
    std::string last_error_;
    std::mutex queue_mutex_;
};

} // namespace tb
