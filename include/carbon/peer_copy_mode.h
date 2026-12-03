#pragma once

#include <cstdint>

namespace carbon {

/**
 * @brief Which device's stream enqueues a cross-GPU peer DMA (Neon TransferMode).
 *
 * - @c Get (Carbon's historical default): enqueue on the @b destination GPU — matches
 *   @c cudaMemcpyPeerAsync on the dst stream. Needs a producer fence so the dst stream waits
 *   for the source GPU's prior writes.
 * - @c Put (Neon Fig.8 PUT): enqueue on the @b source GPU. Same-stream FIFO can order the
 *   producer Boundary half ahead of the copy when OCC places both on the halo stream; the
 *   destination consumer still waits for the source copy-completion event.
 */
enum class PeerCopyMode : unsigned char {
  Get = 0,
  Put = 1,
};

}  // namespace carbon
