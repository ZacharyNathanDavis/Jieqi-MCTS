// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
#include "policy_geometry_v2.h"
#include "policy_gather_ptx.h"
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace jieqi {
// CUDA Driver API is loaded dynamically; no CUDA compiler/SDK dependency in
// the ordinary engine build. The optional PTX must be supported by the driver.
class GpuPolicyGather {
 public:
  using Device=uint64_t;
  using Alloc=int (*)(Device*,size_t);
  using Free=int (*)(Device);
  using Copy=int (*)(Device,const void*,size_t);
  using Load=int (*)(void**,const void*,unsigned,void*,void*);
  using Unload=int (*)(void*);
  using Function=int (*)(void**,void*,const char*);
  using Launch=int (*)(void*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**,void**);
  using Synchronize=int (*)();

  explicit GpuPolicyGather(int batch) : batch_(batch) {
#if defined(_WIN32)
    library_=LoadLibraryA("nvcuda.dll");
    auto symbol=[&](const char* name)->void* {return library_?reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(library_),name)):nullptr;};
#else
    library_=dlopen("libcuda.so.1",RTLD_NOW|RTLD_LOCAL);
    auto symbol=[&](const char* name)->void* {return library_?dlsym(library_,name):nullptr;};
#endif
    allocate_=reinterpret_cast<Alloc>(symbol("cuMemAlloc_v2"));
    free_=reinterpret_cast<Free>(symbol("cuMemFree_v2"));
    copy_=reinterpret_cast<Copy>(symbol("cuMemcpyHtoD_v2"));
    load_=reinterpret_cast<Load>(symbol("cuModuleLoadDataEx"));
    unload_=reinterpret_cast<Unload>(symbol("cuModuleUnload"));
    function_=reinterpret_cast<Function>(symbol("cuModuleGetFunction"));
    launch_=reinterpret_cast<Launch>(symbol("cuLaunchKernel"));
    auto synchronize=reinterpret_cast<Synchronize>(symbol("cuCtxSynchronize"));
    try {
      if (!allocate_||!free_||!copy_||!load_||!unload_||!function_||!launch_||!synchronize)
        throw std::runtime_error("GPU policy gather requires the CUDA Driver API");
      check(load_(&module_,kPolicyGatherPTX,0,nullptr,nullptr),"load embedded PTX (driver must support its PTX version)");
      check(function_(&kernel_,module_,"jieqi_policy_gather"),"find kernel");
      check(allocate_(&actions_,2550*sizeof(uint16_t)),"allocate action IDs");
      check(copy_(actions_,kPolicyGeometryToFull.data(),2550*sizeof(uint16_t)),"upload action IDs");
      // A pageable synchronous H2D can return after staging, before device
      // completion. Establish readiness before a later nonblocking stream.
      check(synchronize(),"initialize action IDs");
      check(allocate_(&compact_,size_t(batch)*2550*sizeof(float)),"allocate gathered policy");
      check(allocate_(&invalid_,size_t(batch)*sizeof(uint32_t)),"allocate nonfinite flags");
    } catch (...) {release();throw;}
  }
  ~GpuPolicyGather(){release();}
  GpuPolicyGather(const GpuPolicyGather&)=delete;
  GpuPolicyGather& operator=(const GpuPolicyGather&)=delete;
  void gather(const float* input,int logical_rows,void* stream) {
    if (logical_rows<1||logical_rows>batch_) throw std::invalid_argument("gather logical batch out of range");
    Device source=reinterpret_cast<uintptr_t>(input);
    void* args[]={&source,&actions_,&compact_,&invalid_};
    check(launch_(kernel_,unsigned(logical_rows),1,1,256,1,1,0,stream,args,nullptr),"launch");
  }
  const float* policy() const {return reinterpret_cast<const float*>(static_cast<uintptr_t>(compact_));}
  const void* invalid() const {return reinterpret_cast<const void*>(static_cast<uintptr_t>(invalid_));}
 private:
  static void check(int status,const char* operation) {
    if (status) throw std::runtime_error(std::string("GPU policy gather ")+operation+" failed: "+std::to_string(status));
  }
  void release() noexcept {
    if (actions_&&free_) free_(actions_);
    if (compact_&&free_) free_(compact_);
    if (invalid_&&free_) free_(invalid_);
    if (module_&&unload_) unload_(module_);
#if defined(_WIN32)
    if (library_) FreeLibrary(static_cast<HMODULE>(library_));
#else
    if (library_) dlclose(library_);
#endif
    actions_=compact_=invalid_=0;module_=kernel_=library_=nullptr;
  }
  int batch_;
  void* library_=nullptr;
  void* module_=nullptr;
  void* kernel_=nullptr;
  Device actions_=0,compact_=0,invalid_=0;
  Alloc allocate_=nullptr;Free free_=nullptr;Copy copy_=nullptr;
  Load load_=nullptr;Unload unload_=nullptr;Function function_=nullptr;Launch launch_=nullptr;
};
} // namespace jieqi
