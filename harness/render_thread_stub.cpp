#include "gpu/backend.h"

namespace gpu {
#if !defined(_WIN32)
std::unique_ptr<Backend> CreateThreadedBackend(std::unique_ptr<Backend> inner) {
    return inner;
}
#endif
}
