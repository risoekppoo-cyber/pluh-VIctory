// Build in an x64 Developer Command Prompt with the Vulkan SDK installed.
// cl /nologo /EHsc /I"%VULKAN_SDK%\Include" probe-host-memory.cpp /link /LIBPATH:"%VULKAN_SDK%\Lib" vulkan-1.lib
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <vulkan/vulkan.h>
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

static void check(VkResult result, const char* step)
{
    if (result != VK_SUCCESS) throw std::runtime_error(std::string(step) + " returned " + std::to_string(result));
}

int main()
try {
    VkApplicationInfo application{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    application.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo instanceInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instanceInfo.pApplicationInfo = &application;
    VkInstance instance;
    check(vkCreateInstance(&instanceInfo, nullptr, &instance), "vkCreateInstance");
    uint32_t count = 0;
    check(vkEnumeratePhysicalDevices(instance, &count, nullptr), "enumerate device count");
    std::vector<VkPhysicalDevice> devices(count);
    check(vkEnumeratePhysicalDevices(instance, &count, devices.data()), "enumerate devices");

    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT host{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
    for (auto candidate : devices) {
        VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &host};
        vkGetPhysicalDeviceProperties2(candidate, &properties);
        if (properties.properties.vendorID != 0x10DE || properties.properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) continue;
        physical = candidate;
        std::printf("%s, minimum host pointer alignment %llu bytes\n", properties.properties.deviceName,
            static_cast<unsigned long long>(host.minImportedHostPointerAlignment));
        break;
    }
    if (!physical || !host.minImportedHostPointerAlignment) throw std::runtime_error("No NVIDIA device with host-memory import");

    constexpr auto handle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    constexpr VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VkPhysicalDeviceExternalBufferInfo externalInfo{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
    externalInfo.usage = usage;
    externalInfo.handleType = handle;
    VkExternalBufferProperties external{VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
    vkGetPhysicalDeviceExternalBufferProperties(physical, &externalInfo, &external);
    if (!(external.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT))
        throw std::runtime_error("Host allocation is not importable for this buffer usage");

    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families.data());
    auto familyIt = std::find_if(families.begin(), families.end(), [](const auto& f) { return f.queueFlags & VK_QUEUE_GRAPHICS_BIT; });
    if (familyIt == families.end()) throw std::runtime_error("No graphics queue");
    auto family = static_cast<uint32_t>(familyIt - families.begin());
    float priority = 1;
    VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queueInfo.queueFamilyIndex = family;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &priority;
    const char* extension = VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;
    VkPhysicalDeviceBufferDeviceAddressFeatures addressFeature{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &addressFeature};
    vkGetPhysicalDeviceFeatures2(physical, &features);
    if (!addressFeature.bufferDeviceAddress) throw std::runtime_error("No Vulkan buffer device address support");
    addressFeature.bufferDeviceAddressCaptureReplay = VK_FALSE;
    addressFeature.bufferDeviceAddressMultiDevice = VK_FALSE;
    VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &addressFeature};
    deviceInfo.queueCreateInfoCount = 1;
    deviceInfo.pQueueCreateInfos = &queueInfo;
    deviceInfo.enabledExtensionCount = 1;
    deviceInfo.ppEnabledExtensionNames = &extension;
    VkDevice device;
    check(vkCreateDevice(physical, &deviceInfo, nullptr, &device), "vkCreateDevice");

    constexpr VkDeviceSize block = 64 * 1024;
    VkExternalMemoryBufferCreateInfo bufferExternal{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    bufferExternal.handleTypes = handle;
    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &bufferExternal};
    bufferInfo.size = block;
    bufferInfo.usage = usage;
    VkBuffer buffer;
    check(vkCreateBuffer(device, &bufferInfo, nullptr, &buffer), "vkCreateBuffer");
    VkMemoryRequirements requirements;
    vkGetBufferMemoryRequirements(device, buffer, &requirements);
    auto alignment = host.minImportedHostPointerAlignment;
    auto bytes = (requirements.size + alignment - 1) / alignment * alignment;
    auto raw = VirtualAlloc(nullptr, static_cast<SIZE_T>(bytes + alignment), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!raw) throw std::runtime_error("VirtualAlloc failed");
    auto pointer = reinterpret_cast<uint32_t*>((reinterpret_cast<uintptr_t>(raw) + alignment - 1) / alignment * alignment);

    auto hostProperties = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
        vkGetDeviceProcAddr(device, "vkGetMemoryHostPointerPropertiesEXT"));
    if (!hostProperties) throw std::runtime_error("No host-memory import entry point");
    VkMemoryHostPointerPropertiesEXT pointerProperties{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    check(hostProperties(device, handle, pointer, &pointerProperties), "vkGetMemoryHostPointerPropertiesEXT");
    VkPhysicalDeviceMemoryProperties memory;
    vkGetPhysicalDeviceMemoryProperties(physical, &memory);
    uint32_t allowed = pointerProperties.memoryTypeBits & requirements.memoryTypeBits;
    constexpr auto coherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t type = 0;
    while (type < memory.memoryTypeCount &&
        (!(allowed & (1u << type)) || (memory.memoryTypes[type].propertyFlags & coherent) != coherent)) ++type;
    if (type == memory.memoryTypeCount) throw std::runtime_error("No coherent importable memory type");

    VkImportMemoryHostPointerInfoEXT import{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
    import.handleType = handle;
    import.pHostPointer = pointer;
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, &import};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
    allocation.allocationSize = bytes;
    allocation.memoryTypeIndex = type;
    VkDeviceMemory imported;
    check(vkAllocateMemory(device, &allocation, nullptr, &imported), "vkAllocateMemory (host pointer)");
    check(vkBindBufferMemory(device, buffer, imported, 0), "vkBindBufferMemory");
    VkBufferDeviceAddressInfo addressInfo{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    addressInfo.buffer = buffer;
    if (!vkGetBufferDeviceAddress(device, &addressInfo)) throw std::runtime_error("No GPU address for the imported buffer");

    constexpr uint32_t token = 0x504C5548;
    *pointer = token;
    VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    poolInfo.queueFamilyIndex = family;
    VkCommandPool pool;
    check(vkCreateCommandPool(device, &poolInfo, nullptr, &pool), "vkCreateCommandPool");
    VkCommandBufferAllocateInfo cmdInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cmdInfo.commandPool = pool;
    cmdInfo.commandBufferCount = 1;
    VkCommandBuffer cmd;
    check(vkAllocateCommandBuffers(device, &cmdInfo, &cmd), "vkAllocateCommandBuffers");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    check(vkBeginCommandBuffer(cmd, &begin), "vkBeginCommandBuffer");
    VkBufferCopy copy{0, block / 2, sizeof(token)};
    vkCmdCopyBuffer(cmd, buffer, buffer, 1, &copy);
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
    VkQueue queue;
    vkGetDeviceQueue(device, family, 0, &queue);
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    check(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE), "vkQueueSubmit");
    check(vkQueueWaitIdle(queue), "vkQueueWaitIdle");
    const bool matched = static_cast<volatile uint32_t*>(pointer)[block / 2 / sizeof(token)] == token;
    std::printf("64 KiB host allocation imported; CPU -> GPU -> CPU: %s\n", matched ? "PASS" : "FAIL");

    vkDestroyCommandPool(device, pool, nullptr);
    vkDestroyBuffer(device, buffer, nullptr);
    vkFreeMemory(device, imported, nullptr);
    VirtualFree(raw, 0, MEM_RELEASE);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    return matched ? 0 : 1;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
