// Minimal Vulkan layer: drops device extensions the physical device does not support
// (lavapipe lacks VK_KHR_external_semaphore_fd, which SAPIEN requests for CUDA interop).
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>

static PFN_vkGetInstanceProcAddr next_gipa = NULL;
static PFN_vkGetDeviceProcAddr next_gdpa = NULL;

#define EXPORT __attribute__((visibility("default")))

static VkResult VKAPI_CALL layer_CreateInstance(const VkInstanceCreateInfo *ci, const VkAllocationCallbacks *a, VkInstance *inst) {
  VkLayerInstanceCreateInfo *li = (VkLayerInstanceCreateInfo *)ci->pNext;
  while (li && !(li->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO && li->function == VK_LAYER_LINK_INFO))
    li = (VkLayerInstanceCreateInfo *)li->pNext;
  if (!li) return VK_ERROR_INITIALIZATION_FAILED;
  next_gipa = li->u.pLayerInfo->pfnNextGetInstanceProcAddr;
  li->u.pLayerInfo = li->u.pLayerInfo->pNext;
  PFN_vkCreateInstance f = (PFN_vkCreateInstance)next_gipa(VK_NULL_HANDLE, "vkCreateInstance");
  return f(ci, a, inst);
}

static VkInstance g_inst;
static VkResult VKAPI_CALL layer_CreateDevice(VkPhysicalDevice pd, const VkDeviceCreateInfo *ci, const VkAllocationCallbacks *a, VkDevice *dev) {
  VkLayerDeviceCreateInfo *li = (VkLayerDeviceCreateInfo *)ci->pNext;
  while (li && !(li->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO && li->function == VK_LAYER_LINK_INFO))
    li = (VkLayerDeviceCreateInfo *)li->pNext;
  if (!li) return VK_ERROR_INITIALIZATION_FAILED;
  PFN_vkGetInstanceProcAddr gipa = li->u.pLayerInfo->pfnNextGetInstanceProcAddr;
  next_gdpa = li->u.pLayerInfo->pfnNextGetDeviceProcAddr;
  li->u.pLayerInfo = li->u.pLayerInfo->pNext;
  PFN_vkEnumerateDeviceExtensionProperties enumf = (PFN_vkEnumerateDeviceExtensionProperties)gipa(g_inst, "vkEnumerateDeviceExtensionProperties");
  uint32_t n = 0; enumf(pd, NULL, &n, NULL);
  VkExtensionProperties *props = malloc(sizeof(*props) * n); enumf(pd, NULL, &n, props);
  const char **keep = malloc(sizeof(char *) * (ci->enabledExtensionCount + 1)); uint32_t k = 0;
  for (uint32_t i = 0; i < ci->enabledExtensionCount; i++) {
    int ok = 0;
    for (uint32_t j = 0; j < n; j++) if (!strcmp(props[j].extensionName, ci->ppEnabledExtensionNames[i])) { ok = 1; break; }
    if (ok) keep[k++] = ci->ppEnabledExtensionNames[i];
    else fprintf(stderr, "[strip_ext] dropping unsupported device extension %s\n", ci->ppEnabledExtensionNames[i]);
  }
  VkDeviceCreateInfo c2 = *ci; c2.enabledExtensionCount = k; c2.ppEnabledExtensionNames = keep;
  PFN_vkCreateDevice f = (PFN_vkCreateDevice)gipa(g_inst, "vkCreateDevice");
  VkResult r = f(pd, &c2, a, dev);
  free(props); free(keep);
  return r;
}

EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL strip_GetDeviceProcAddr(VkDevice d, const char *name) {
  if (!strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)strip_GetDeviceProcAddr;
  return next_gdpa(d, name);
}

EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL strip_GetInstanceProcAddr(VkInstance inst, const char *name) {
  if (!strcmp(name, "vkGetInstanceProcAddr")) return (PFN_vkVoidFunction)strip_GetInstanceProcAddr;
  if (!strcmp(name, "vkCreateInstance")) return (PFN_vkVoidFunction)layer_CreateInstance;
  if (!strcmp(name, "vkCreateDevice")) { if (inst) g_inst = inst; return (PFN_vkVoidFunction)layer_CreateDevice; }
  if (!strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)strip_GetDeviceProcAddr;
  if (inst) g_inst = inst;
  return next_gipa(inst, name);
}
