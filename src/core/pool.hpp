// SPDX-License-Identifier: GPL-2.0-or-later
// Pools of the frame work buffers. amDCT allocates all of its buffers for every frame; a pool hands the same blocks to
// the next frame instead of returning them to the system (no page faults per frame). Each engine owns its pools and
// lends one to every frame in progress (PoolLease), so no memory outlives the filter instance.
#pragma once

#include <cstddef>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace amdct {

class Pool {
 public:
  Pool() = default;
  Pool(const Pool&) = delete;
  Pool& operator=(const Pool&) = delete;
  ~Pool();
  // 64-byte aligned block of at least size bytes; throws std::bad_alloc if the system has no memory.
  void* alloc(size_t size);
  // Returns a block to the pool. Null and blocks that are not in use are ignored.
  void free(void* p);
  // Returns every block still in use to the pool (after an error in the middle of a frame).
  void releaseAll();

 private:
  void trim();
  std::unordered_map<void*, size_t> used_;
  std::multimap<size_t, void*> spare_;
};

class PoolSet {
 public:
  std::unique_ptr<Pool> take();
  void give(std::unique_ptr<Pool> p);

 private:
  std::mutex mutex_;
  std::vector<std::unique_ptr<Pool>> free_;
};

// Makes a pool of the set the current pool of this thread for its lifetime.
class PoolLease {
 public:
  explicit PoolLease(PoolSet& set);
  ~PoolLease();

 private:
  PoolSet& set_;
  std::unique_ptr<Pool> pool_;
  Pool* previous_;
};

// Allocation from the current pool of this thread (see PoolLease).
void* poolAlloc(size_t size);
void poolFree(void* p);

}  // namespace amdct
