#pragma once
#include <memory>
#include "gpu/backend.h"

namespace gpu {

std::unique_ptr<Backend> CreateVulkanBackend();
void SetVulkanWindow(void* sdl_window);

}  // namespace gpu
