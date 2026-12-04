// SPDX-License-Identifier: GPL-2.0-or-later
#include "pool.hpp"

#include <cstdlib>
#include <new>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace amdct {

namespace {

constexpr size_t kAlign = 64;
constexpr size_t kMaxCachedBlocks = 1024;

void* sysAlloc(size_t size) {
  size = (size + kAlign - 1) & ~(kAlign - 1);
#if defined(_WIN32)
  return _aligned_malloc(size, kAlign);
#else
  void* p = nullptr;
  return posix_memalign(&p, kAlign, size) == 0 ? p : nullptr;
#endif
}

void sysFree(void* p) {
#if defined(_WIN32)
  _aligned_free(p);
#else
  std::free(p);
#endif
}

thread_local Pool* tls_pool = nullptr;

}  // namespace

Pool::~Pool() {
  for (auto& u : used_) sysFree(u.first);
  trim();
}

void* Pool::alloc(size_t size) {
  void* p;
  auto it = spare_.find(size);
  if (it != spare_.end()) {
    p = it->second;
    spare_.erase(it);
  } else {
    p = sysAlloc(size);
    if (!p) {
      trim();
      p = sysAlloc(size);
      if (!p) throw std::bad_alloc();
    }
  }
  used_.emplace(p, size);
  return p;
}

void Pool::free(void* p) {
  auto it = used_.find(p);
  if (it == used_.end()) return;
  spare_.emplace(it->second, p);
  used_.erase(it);
  if (spare_.size() > kMaxCachedBlocks) trim();
}

void Pool::releaseAll() {
  for (auto& u : used_) spare_.emplace(u.second, u.first);
  used_.clear();
}

void Pool::trim() {
  for (auto& s : spare_) sysFree(s.second);
  spare_.clear();
}

std::unique_ptr<Pool> PoolSet::take() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (free_.empty()) return std::make_unique<Pool>();
  std::unique_ptr<Pool> p = std::move(free_.back());
  free_.pop_back();
  return p;
}

void PoolSet::give(std::unique_ptr<Pool> p) {
  std::lock_guard<std::mutex> lock(mutex_);
  free_.push_back(std::move(p));
}

PoolLease::PoolLease(PoolSet& set) : set_(set), pool_(set.take()), previous_(tls_pool) { tls_pool = pool_.get(); }

PoolLease::~PoolLease() {
  tls_pool = previous_;
  pool_->releaseAll();
  set_.give(std::move(pool_));
}

void* poolAlloc(size_t size) {
  if (!tls_pool) throw std::bad_alloc();
  return tls_pool->alloc(size);
}

void poolFree(void* p) {
  if (p && tls_pool) tls_pool->free(p);
}

}  // namespace amdct
