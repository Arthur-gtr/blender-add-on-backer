#include "vk_context.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <optional>
#include <vector>

namespace tb {

namespace {

constexpr const char* kValidationLayerName = "VK_LAYER_KHRONOS_validation";
constexpr const char* kPortabilitySubsetExt = "VK_KHR_portability_subset";

VKAPI_ATTR VkBool32 VKAPI_CALL debug_utils_callback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT /*type*/,
    const VkDebugUtilsMessengerCallbackDataEXT* callback_data,
    void* /*user_data*/) {
    if (callback_data != nullptr && callback_data->pMessage != nullptr) {
        const char* level = "INFO";
        if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0) {
            level = "ERROR";
        } else if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) != 0) {
            level = "WARN";
        }
        std::fprintf(stderr, "[TurboBake Vulkan %s] %s\n", level, callback_data->pMessage);
    }
    return VK_FALSE;
}

bool has_instance_layer(const char* layer_name) {
    uint32_t count = 0;
    if (vkEnumerateInstanceLayerProperties(&count, nullptr) != VK_SUCCESS || count == 0) {
        return false;
    }
    std::vector<VkLayerProperties> layers(count);
    if (vkEnumerateInstanceLayerProperties(&count, layers.data()) != VK_SUCCESS) {
        return false;
    }
    return std::any_of(layers.begin(), layers.end(), [layer_name](const VkLayerProperties& prop) {
        return std::strcmp(prop.layerName, layer_name) == 0;
    });
}

bool has_instance_extension(const char* ext_name) {
    uint32_t count = 0;
    if (vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr) != VK_SUCCESS ||
        count == 0) {
        return false;
    }
    std::vector<VkExtensionProperties> exts(count);
    if (vkEnumerateInstanceExtensionProperties(nullptr, &count, exts.data()) != VK_SUCCESS) {
        return false;
    }
    return std::any_of(exts.begin(), exts.end(), [ext_name](const VkExtensionProperties& prop) {
        return std::strcmp(prop.extensionName, ext_name) == 0;
    });
}

bool has_device_extension(VkPhysicalDevice phys, const char* ext_name) {
    uint32_t count = 0;
    if (vkEnumerateDeviceExtensionProperties(phys, nullptr, &count, nullptr) != VK_SUCCESS ||
        count == 0) {
        return false;
    }
    std::vector<VkExtensionProperties> exts(count);
    if (vkEnumerateDeviceExtensionProperties(phys, nullptr, &count, exts.data()) != VK_SUCCESS) {
        return false;
    }
    return std::any_of(exts.begin(), exts.end(), [ext_name](const VkExtensionProperties& prop) {
        return std::strcmp(prop.extensionName, ext_name) == 0;
    });
}

std::optional<uint32_t> find_compute_queue_family(VkPhysicalDevice phys) {
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &count, nullptr);
    if (count == 0) {
        return std::nullopt;
    }
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &count, families.data());

    // Prefer a dedicated compute queue (compute without graphics)
    for (uint32_t i = 0; i < count; ++i) {
        const VkQueueFlags flags = families[i].queueFlags;
        if (families[i].queueCount > 0 && (flags & VK_QUEUE_COMPUTE_BIT) != 0 &&
            (flags & VK_QUEUE_GRAPHICS_BIT) == 0) {
            return i;
        }
    }
    // Fallback to any compute-capable queue
    for (uint32_t i = 0; i < count; ++i) {
        if (families[i].queueCount > 0 && (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
            return i;
        }
    }
    return std::nullopt;
}

int score_device(const VkPhysicalDeviceProperties& props, bool prefer_cpu) {
    if (prefer_cpu) {
        switch (props.deviceType) {
            case VK_PHYSICAL_DEVICE_TYPE_CPU:
                return 1000;
            case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
                return 300;
            case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
                return 200;
            case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
                return 100;
            default:
                return 50;
        }
    }

    switch (props.deviceType) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
            return 1000;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
            return 500;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
            return 200;
        case VK_PHYSICAL_DEVICE_TYPE_CPU:
            return 100;
        default:
            return 50;
    }
}

tb_device_type to_tb_device_type(VkPhysicalDeviceType type) {
    switch (type) {
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
            return TB_DEVICE_INTEGRATED;
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
            return TB_DEVICE_DISCRETE;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
            return TB_DEVICE_VIRTUAL;
        case VK_PHYSICAL_DEVICE_TYPE_CPU:
            return TB_DEVICE_CPU;
        default:
            return TB_DEVICE_OTHER;
    }
}

} // namespace

VkContext::~VkContext() {
    shutdown();
}

void VkContext::shutdown() noexcept {
    if (device_ != VK_NULL_HANDLE && device_table_.vkDeviceWaitIdle != nullptr) {
        device_table_.vkDeviceWaitIdle(device_);
    }

    if (allocator_ != VK_NULL_HANDLE) {
        vmaDestroyAllocator(allocator_);
        allocator_ = VK_NULL_HANDLE;
    }

    if (device_ != VK_NULL_HANDLE) {
        if (device_table_.vkDestroyDevice != nullptr) {
            device_table_.vkDestroyDevice(device_, nullptr);
        }
        device_ = VK_NULL_HANDLE;
    }

    compute_queue_ = VK_NULL_HANDLE;
    compute_queue_family_ = UINT32_MAX;
    physical_device_ = VK_NULL_HANDLE;
    device_table_ = {};

    if (debug_messenger_ != VK_NULL_HANDLE && instance_ != VK_NULL_HANDLE) {
        auto destroy_fn = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT"));
        if (destroy_fn != nullptr) {
            destroy_fn(instance_, debug_messenger_, nullptr);
        }
        debug_messenger_ = VK_NULL_HANDLE;
    }

    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
}

tb_result VkContext::init(const tb_init_desc& desc) {
    shutdown();
    last_error_.clear();

    if (desc.shader_dir != nullptr && desc.shader_dir[0] != '\0') {
        shader_dir_ = std::filesystem::path(desc.shader_dir);
    } else {
        shader_dir_.clear();
    }

    if (volkInitialize() != VK_SUCCESS) {
        last_error_ = "Failed to load Vulkan loader via volkInitialize().";
        return TB_ERR_VULKAN_LOAD;
    }

    const uint32_t instance_version = volkGetInstanceVersion();
    if (instance_version < VK_API_VERSION_1_2) {
        last_error_ = "Vulkan 1.2 or newer is required.";
        return TB_ERR_VULKAN_INIT;
    }

    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "TurboBake";
    app_info.applicationVersion =
        VK_MAKE_VERSION(TB_VERSION_MAJOR, TB_VERSION_MINOR, TB_VERSION_PATCH);
    app_info.pEngineName = "TurboBakeCore";
    app_info.engineVersion = VK_MAKE_VERSION(TB_VERSION_MAJOR, TB_VERSION_MINOR, TB_VERSION_PATCH);
    app_info.apiVersion = VK_API_VERSION_1_2;

    std::vector<const char*> enabled_layers;
    std::vector<const char*> enabled_extensions;
    VkInstanceCreateFlags instance_flags = 0;

    if (has_instance_extension(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
        enabled_extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
        instance_flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    }

    bool enable_debug_messenger = false;
    if (desc.enable_validation != 0 && has_instance_layer(kValidationLayerName)) {
        enabled_layers.push_back(kValidationLayerName);
        if (has_instance_extension(VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
            enabled_extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            enable_debug_messenger = true;
        }
    }

    VkInstanceCreateInfo instance_ci{};
    instance_ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance_ci.flags = instance_flags;
    instance_ci.pApplicationInfo = &app_info;
    instance_ci.enabledLayerCount = static_cast<uint32_t>(enabled_layers.size());
    instance_ci.ppEnabledLayerNames = enabled_layers.empty() ? nullptr : enabled_layers.data();
    instance_ci.enabledExtensionCount = static_cast<uint32_t>(enabled_extensions.size());
    instance_ci.ppEnabledExtensionNames =
        enabled_extensions.empty() ? nullptr : enabled_extensions.data();

    const VkResult inst_res = vkCreateInstance(&instance_ci, nullptr, &instance_);
    if (inst_res != VK_SUCCESS) {
        last_error_ = "vkCreateInstance failed (VkResult=" + std::to_string(inst_res) + ").";
        return (inst_res == VK_ERROR_INCOMPATIBLE_DRIVER) ? TB_ERR_NO_GPU : TB_ERR_VULKAN_INIT;
    }

    volkLoadInstance(instance_);

    if (enable_debug_messenger) {
        auto create_fn = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance_, "vkCreateDebugUtilsMessengerEXT"));
        if (create_fn != nullptr) {
            VkDebugUtilsMessengerCreateInfoEXT debug_ci{};
            debug_ci.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
            debug_ci.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                                       VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
            debug_ci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                                   VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                                   VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
            debug_ci.pfnUserCallback = debug_utils_callback;
            (void)create_fn(instance_, &debug_ci, nullptr, &debug_messenger_);
        }
    }

    uint32_t phys_count = 0;
    if (vkEnumeratePhysicalDevices(instance_, &phys_count, nullptr) != VK_SUCCESS ||
        phys_count == 0) {
        last_error_ = "No Vulkan physical devices found.";
        shutdown();
        return TB_ERR_NO_GPU;
    }

    std::vector<VkPhysicalDevice> phys_devices(phys_count);
    if (vkEnumeratePhysicalDevices(instance_, &phys_count, phys_devices.data()) != VK_SUCCESS) {
        last_error_ = "Failed to enumerate Vulkan physical devices.";
        shutdown();
        return TB_ERR_NO_GPU;
    }

    const bool prefer_cpu = (desc.prefer_cpu_device != 0);
    int best_score = -1;
    VkPhysicalDevice best_phys = VK_NULL_HANDLE;
    uint32_t best_queue_family = UINT32_MAX;
    VkPhysicalDeviceProperties best_props{};

    for (VkPhysicalDevice candidate : phys_devices) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(candidate, &props);
        if (props.apiVersion < VK_API_VERSION_1_2) {
            continue;
        }
        const auto queue_family = find_compute_queue_family(candidate);
        if (!queue_family.has_value()) {
            continue;
        }
        const int score = score_device(props, prefer_cpu);
        if (score > best_score) {
            best_score = score;
            best_phys = candidate;
            best_queue_family = *queue_family;
            best_props = props;
        }
    }

    if (best_phys == VK_NULL_HANDLE) {
        last_error_ = "No Vulkan 1.2+ compute-capable device found.";
        shutdown();
        return TB_ERR_NO_GPU;
    }

    physical_device_ = best_phys;
    compute_queue_family_ = best_queue_family;

    const float queue_priority = 1.0f;
    VkDeviceQueueCreateInfo queue_ci{};
    queue_ci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_ci.queueFamilyIndex = compute_queue_family_;
    queue_ci.queueCount = 1;
    queue_ci.pQueuePriorities = &queue_priority;

    std::vector<const char*> device_extensions;
    if (has_device_extension(physical_device_, kPortabilitySubsetExt)) {
        device_extensions.push_back(kPortabilitySubsetExt);
    }

    VkDeviceCreateInfo device_ci{};
    device_ci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    device_ci.queueCreateInfoCount = 1;
    device_ci.pQueueCreateInfos = &queue_ci;
    device_ci.enabledExtensionCount = static_cast<uint32_t>(device_extensions.size());
    device_ci.ppEnabledExtensionNames =
        device_extensions.empty() ? nullptr : device_extensions.data();

    const VkResult dev_res = vkCreateDevice(physical_device_, &device_ci, nullptr, &device_);
    if (dev_res != VK_SUCCESS) {
        last_error_ = "vkCreateDevice failed (VkResult=" + std::to_string(dev_res) + ").";
        shutdown();
        return TB_ERR_VULKAN_INIT;
    }

    volkLoadDeviceTable(&device_table_, device_);
    device_table_.vkGetDeviceQueue(device_, compute_queue_family_, 0, &compute_queue_);

    VmaVulkanFunctions vma_funcs{};
    vma_funcs.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    vma_funcs.vkGetDeviceProcAddr = vkGetDeviceProcAddr;

    VmaAllocatorCreateInfo alloc_ci{};
    alloc_ci.vulkanApiVersion = VK_API_VERSION_1_2;
    alloc_ci.physicalDevice = physical_device_;
    alloc_ci.device = device_;
    alloc_ci.instance = instance_;
    alloc_ci.pVulkanFunctions = &vma_funcs;

    const VkResult vma_res = vmaCreateAllocator(&alloc_ci, &allocator_);
    if (vma_res != VK_SUCCESS) {
        last_error_ = "vmaCreateAllocator failed (VkResult=" + std::to_string(vma_res) + ").";
        shutdown();
        return TB_ERR_VULKAN_INIT;
    }

    device_info_ = {};
    std::snprintf(device_info_.device_name, sizeof(device_info_.device_name), "%s",
                  best_props.deviceName);
    device_info_.device_type = to_tb_device_type(best_props.deviceType);
    device_info_.api_version_major = VK_API_VERSION_MAJOR(best_props.apiVersion);
    device_info_.api_version_minor = VK_API_VERSION_MINOR(best_props.apiVersion);
    device_info_.api_version_patch = VK_API_VERSION_PATCH(best_props.apiVersion);
    device_info_.vendor_id = best_props.vendorID;

    return TB_OK;
}

} // namespace tb
