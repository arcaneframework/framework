// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* SyclAcceleratorRuntime.cc                                   (C) 2000-2026 */
/*                                                                           */
/* Runtime for 'SYCL'.                                                       */
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include "arccore/accelerator_native/SyclAccelerator.h"

#include "arccore/base/FatalErrorException.h"
#include "arccore/base/NotSupportedException.h"

#include "arccore/common/internal/MemoryUtilsInternal.h"
#include "arccore/common/internal/IMemoryResourceMngInternal.h"

#include "arccore/common/accelerator/RunQueueBuildInfo.h"
#include "arccore/common/accelerator/Memory.h"
#include "arccore/common/accelerator/DeviceInfoList.h"
#include "arccore/common/accelerator/RunQueue.h"
#include "arccore/common/accelerator/DeviceMemoryInfo.h"
#include "arccore/common/accelerator/NativeStream.h"
#include "arccore/common/accelerator/internal/IRunnerRuntime.h"
#include "arccore/common/accelerator/internal/RegisterRuntimeInfo.h"
#include "arccore/common/accelerator/internal/RunCommandImpl.h"
#include "arccore/common/accelerator/internal/IRunQueueStream.h"
#include "arccore/common/accelerator/internal/IRunQueueEventImpl.h"
#include "arccore/common/accelerator/internal/AcceleratorMemoryAllocatorBase.h"

namespace Arcane::Accelerator::Sycl
{
class SyclRunnerRuntime;

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

// Starts the SYCL runtime when this library is loaded. At exit, the queues
// below are then destroyed before the driver of the device shuts down.
sycl::queue global_startup_queue;

// Default queue of each device. They share one context.
// These queues are used for allocations.
// They must therefore always exist because we do not know when
// the last deallocation will occur.
std::vector<sycl::queue> global_default_queues;
namespace
{
  //! Current device of the thread
  thread_local Int32 global_current_device = 0;

  //! Default queue of the current device of the thread
  sycl::queue& _defaultQueue()
  {
    return global_default_queues[global_current_device];
  }
} // namespace

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

class ConcreteAllocator
{
 public:

  virtual ~ConcreteAllocator() = default;

 public:

  virtual void* _allocate(size_t new_size, sycl::queue& q) = 0;
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

template <typename ConcreteAllocatorType>
class UnderlyingAllocator
: public AcceleratorMemoryAllocatorBase::IUnderlyingAllocator
{
 public:

  UnderlyingAllocator() = default;

 public:

  void* allocateMemory(Int64 size) final
  {
    void* out = m_concrete_allocator._allocate(size, _defaultQueue());
    if (!out)
      ARCCORE_FATAL("Can not allocate memory size={0}", size);
    return out;
  }
  void freeMemory(void* ptr, [[maybe_unused]] Int64 size) final
  {
    sycl::free(ptr, _defaultQueue());
  }

  void doMemoryCopy(void* destination, const void* source, Int64 size) final
  {
    if (size == 0)
      return;
    _defaultQueue().memcpy(destination, source, size).wait();
  }

  eMemoryResource memoryResource() const final
  {
    return m_concrete_allocator.memoryResource();
  }

 public:

  ConcreteAllocatorType m_concrete_allocator;
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

class UnifiedMemoryConcreteAllocator
: public ConcreteAllocator
{
 public:

  void* _allocate(size_t new_size, sycl::queue& q) final
  {
    return sycl::malloc_shared(new_size, q);
  }

  constexpr eMemoryResource memoryResource() const { return eMemoryResource::UnifiedMemory; }
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

class UnifiedMemorySyclMemoryAllocator
: public AcceleratorMemoryAllocatorBase
{
 public:

  UnifiedMemorySyclMemoryAllocator()
  : AcceleratorMemoryAllocatorBase("UnifiedMemorySyclMemory", new UnderlyingAllocator<UnifiedMemoryConcreteAllocator>())
  {
  }

 public:

  void initialize()
  {
    _doInitializeUVM(true);
  }
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

class HostPinnedConcreteAllocator
: public ConcreteAllocator
{
 public:

  void* _allocate(size_t new_size, sycl::queue& q) final
  {
    return sycl::malloc_host(new_size, q);
  }

  constexpr eMemoryResource memoryResource() const { return eMemoryResource::HostPinned; }
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

class HostPinnedSyclMemoryAllocator
: public AcceleratorMemoryAllocatorBase
{
 public:

  HostPinnedSyclMemoryAllocator()
  : AcceleratorMemoryAllocatorBase("HostPinnedSyclMemory", new UnderlyingAllocator<HostPinnedConcreteAllocator>())
  {
  }

 public:

  void initialize()
  {
    _doInitializeHostPinned(true);
  }
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

class DeviceConcreteAllocator
: public ConcreteAllocator
{
 public:

  void* _allocate(size_t new_size, sycl::queue& q) final
  {
    return sycl::malloc_device(new_size, q);
  }

  constexpr eMemoryResource memoryResource() const { return eMemoryResource::Device; }
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

class DeviceSyclMemoryAllocator
: public AcceleratorMemoryAllocatorBase
{
 public:

  DeviceSyclMemoryAllocator()
  : AcceleratorMemoryAllocatorBase("DeviceSyclMemoryAllocator", new UnderlyingAllocator<DeviceConcreteAllocator>())
  {
  }

 public:

  void initialize()
  {
    _doInitializeDevice(true);
  }
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace
{
  UnifiedMemorySyclMemoryAllocator unified_memory_sycl_memory_allocator;
  HostPinnedSyclMemoryAllocator host_pinned_sycl_memory_allocator;
  DeviceSyclMemoryAllocator device_sycl_memory_allocator;
} // namespace

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

void initializeSyclMemoryAllocators()
{
  unified_memory_sycl_memory_allocator.initialize();
  device_sycl_memory_allocator.initialize();
  host_pinned_sycl_memory_allocator.initialize();
}

void finalizeSyclMemoryAllocators(ITraceMng* tm)
{
  unified_memory_sycl_memory_allocator.finalize(tm);
  device_sycl_memory_allocator.finalize(tm);
  host_pinned_sycl_memory_allocator.finalize(tm);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

class SyclRunQueueStream
: public Impl::IRunQueueStream
{
 public:

  SyclRunQueueStream(SyclRunnerRuntime* runtime, const RunQueueBuildInfo& bi);
  ~SyclRunQueueStream() override
  {
  }

 public:

  void notifyBeginLaunchKernel([[maybe_unused]] Impl::RunCommandImpl& c) override
  {
    return m_runtime->notifyBeginLaunchKernel();
  }
  void notifyEndLaunchKernel(Impl::RunCommandImpl&) override
  {
    return m_runtime->notifyEndLaunchKernel();
  }
  void barrier() override
  {
    m_sycl_stream->wait_and_throw();
  }
  bool _barrierNoException() override
  {
    m_sycl_stream->wait();
    return false;
  }
  void copyMemory(const MemoryCopyArgs& args) override
  {
    auto source_bytes = args.source().bytes();
    if (source_bytes.size() != 0)
      m_sycl_stream->memcpy(args.destination().data(), source_bytes.data(),
                            source_bytes.size());
    if (!args.isAsync())
      this->barrier();
  }
  void prefetchMemory([[maybe_unused]] const MemoryPrefetchArgs& args) override
  {
    auto source_bytes = args.source().bytes();
    Int64 nb_byte = source_bytes.size();
    if (nb_byte == 0)
      return;
    m_sycl_stream->prefetch(source_bytes.data(), nb_byte);
    if (!args.isAsync())
      this->barrier();
  }
  Impl::NativeStream nativeStream() override
  {
    return Impl::NativeStream(m_sycl_stream.get());
  }

  void _setSyclLastCommandEvent([[maybe_unused]] void* sycl_event_ptr) override
  {
    sycl::event last_event;
    if (sycl_event_ptr)
      last_event = *(reinterpret_cast<sycl::event*>(sycl_event_ptr));
    m_last_command_event = last_event;
  }

 public:

  static sycl::async_handler _getAsyncHandler()
  {
    auto err_handler = [](const sycl::exception_list& exceptions) {
      std::ostringstream ostr;
      ostr << "Error in SYCL runtime\n";
      for (const std::exception_ptr& e : exceptions) {
        try {
          std::rethrow_exception(e);
        }
        catch (const sycl::exception& e) {
          ostr << "SYCL exception: " << e.what() << "\n";
        }
      }
      ARCCORE_FATAL(ostr.str());
    };
    return err_handler;
  }

  //! Event corresponding to the last command
  sycl::event lastCommandEvent() { return m_last_command_event; }

 public:

  sycl::queue& trueStream() const
  {
    return *m_sycl_stream;
  }

 private:

  Impl::IRunnerRuntime* m_runtime;
  std::unique_ptr<sycl::queue> m_sycl_stream;
  sycl::event m_last_command_event;
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

class SyclRunQueueEvent
: public Impl::IRunQueueEventImpl
{
 public:

  explicit SyclRunQueueEvent([[maybe_unused]] bool has_timer)
  {
  }
  ~SyclRunQueueEvent() override
  {
  }

 public:

  // Record the event within a RunQueue
  void recordQueue(Impl::IRunQueueStream* stream) final
  {
    ARCCORE_CHECK_POINTER(stream);
    auto* rq = static_cast<SyclRunQueueStream*>(stream);
    m_sycl_event = rq->lastCommandEvent();
  }

  void wait() final
  {
    m_sycl_event.wait();
  }

  void waitForEvent([[maybe_unused]] Impl::IRunQueueStream* stream) final
  {
#if defined(__ADAPTIVECPP__)
    auto* rq = static_cast<SyclRunQueueStream*>(stream);
    m_sycl_event.wait(rq->trueStream().get_wait_list());
#elif defined(__INTEL_LLVM_COMPILER)
    std::vector<sycl::event> events;
    events.push_back(m_sycl_event);
    auto* rq = static_cast<SyclRunQueueStream*>(stream);
    rq->trueStream().ext_oneapi_submit_barrier(events);
#else
    ARCCORE_THROW(NotSupportedException, "Only supported for AdaptiveCpp and Intel DPC++ implementation");
#endif
  }

  Int64 elapsedTime([[maybe_unused]] IRunQueueEventImpl* start_event) final
  {
    ARCCORE_CHECK_POINTER(start_event);
    // We must take the start event because we are certain it contains
    // the correct 'sycl::event' value.
    sycl::event event = (static_cast<SyclRunQueueEvent*>(start_event))->m_sycl_event;
    // If there is no associated event, we do nothing to avoid an exception
    if (event == sycl::event())
      return 0;

    bool is_submitted = event.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete;
    if (!is_submitted)
      return 0;
    Int64 start = event.get_profiling_info<sycl::info::event_profiling::command_start>();
    Int64 end = event.get_profiling_info<sycl::info::event_profiling::command_end>();
    return (end - start);
  }

  bool hasPendingWork() final
  {
    auto status = m_sycl_event.get_info<sycl::info::event::command_execution_status>();
    return status != sycl::info::event_command_status::complete;
  }

 private:

  sycl::event m_sycl_event;
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

class SyclRunnerRuntime
: public Impl::IRunnerRuntime
{
  friend class SyclRunQueueStream;

 public:

  void notifyBeginLaunchKernel() override
  {
  }
  void notifyEndLaunchKernel() override
  {
  }
  void barrier() override
  {
    // TODO Waiting on the default queue is not strictly equivalent
    // to the CUDA barrier which synchronizes the entire device.
    _defaultQueue().wait();
  }
  eExecutionPolicy executionPolicy() const override
  {
    return eExecutionPolicy::SYCL;
  }
  Impl::IRunQueueStream* createStream(const RunQueueBuildInfo& bi) override
  {
    return new SyclRunQueueStream(this, bi);
  }
  Impl::IRunQueueEventImpl* createEventImpl() override
  {
    return new SyclRunQueueEvent(false);
  }
  Impl::IRunQueueEventImpl* createEventImplWithTimer() override
  {
    return new SyclRunQueueEvent(true);
  }
  void setMemoryAdvice([[maybe_unused]] ConstMemoryView buffer, [[maybe_unused]] eMemoryAdvice advice,
                       [[maybe_unused]] DeviceId device_id) override
  {
  }
  void unsetMemoryAdvice([[maybe_unused]] ConstMemoryView buffer,
                         [[maybe_unused]] eMemoryAdvice advice, [[maybe_unused]] DeviceId device_id) override
  {
  }

  void setCurrentDevice(DeviceId device_id) final
  {
    Int32 id = device_id.asInt32();
    ARCCORE_FATAL_IF(!device_id.isAccelerator(), "Device {0} is not an accelerator device", id);
    ARCCORE_FATAL_IF(id >= m_device_info_list.nbDevice(), "Device {0} does not exist", id);
    global_current_device = id;
  }
  const IDeviceInfoList* deviceInfoList() override { return &m_device_info_list; }

  void getPointerAttribute(PointerAttribute& attribute, const void* ptr) override
  {
    sycl::context context = _defaultQueue().get_context();
    sycl::usm::alloc sycl_mem_type = sycl::get_pointer_type(ptr, context);
    ePointerMemoryType mem_type = ePointerMemoryType::Unregistered;
    const void* host_ptr = nullptr;
    const void* device_ptr = nullptr;
    // With USM, a pointer has the same value on the host and on the device
    if (sycl_mem_type == sycl::usm::alloc::host) {
      mem_type = ePointerMemoryType::Host;
      host_ptr = ptr;
      device_ptr = ptr;
    }
    else if (sycl_mem_type == sycl::usm::alloc::device) {
      mem_type = ePointerMemoryType::Device;
      device_ptr = ptr;
    }
    else if (sycl_mem_type == sycl::usm::alloc::shared) {
      mem_type = ePointerMemoryType::Managed;
      host_ptr = ptr;
      device_ptr = ptr;
    }
    // Index of the device of the allocation
    Int32 device_id = 0;
    if (sycl_mem_type != sycl::usm::alloc::unknown) {
      sycl::device device = sycl::get_pointer_device(ptr, context);
      for (Int32 i = 0, n = m_device_info_list.nbDevice(); i < n; ++i)
        if (global_default_queues[i].get_device() == device)
          device_id = i;
    }
    _fillPointerAttribute(attribute, mem_type, device_id, ptr, device_ptr, host_ptr);
  }

  DeviceMemoryInfo getDeviceMemoryInfo(DeviceId device_id) override
  {
    Int32 id = device_id.asInt32();
    ARCCORE_FATAL_IF(id >= m_device_info_list.nbDevice(), "Device {0} does not exist", id);
    sycl::device device = global_default_queues[id].get_device();
    DeviceMemoryInfo dmi;
    dmi.setTotalMemory(device.get_info<sycl::info::device::global_mem_size>());
    // The free memory is only given by extensions
#if defined(ACPP_EXT_DEVICE_FREE_MEMORY)
    if (device.has(sycl::aspect::AdaptiveCpp_free_memory))
      dmi.setFreeMemory(device.get_info<sycl::info::device::AdaptiveCpp_free_memory>());
#elif defined(__INTEL_LLVM_COMPILER)
    if (device.has(sycl::aspect::ext_intel_free_memory))
      dmi.setFreeMemory(device.get_info<sycl::ext::intel::info::device::free_memory>());
#endif
    return dmi;
  }

  void fillDevices(bool is_verbose);

  void finalize(ITraceMng* tm) override
  {
    finalizeSyclMemoryAllocators(tm);
  }

 private:

  Impl::DeviceInfoList m_device_info_list;
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

SyclRunQueueStream::
SyclRunQueueStream(SyclRunnerRuntime* runtime, const RunQueueBuildInfo&)
: m_runtime(runtime)
{
  // The queue is on the current device and uses the common context
  sycl::queue& q = _defaultQueue();
  // Indicates that the launched commands are implicitly executed one after
  // the other.
  auto queue_property = sycl::property::queue::in_order();
  // For profiling
  auto profiling_property = sycl::property::queue::enable_profiling();
  sycl::property_list queue_properties(queue_property, profiling_property);

  // Error handler.
  sycl::async_handler err_handler;
  err_handler = _getAsyncHandler();
  // SYCL queues have no priority
  m_sycl_stream = std::make_unique<sycl::queue>(q.get_context(), q.get_device(), err_handler, queue_properties);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

void SyclRunnerRuntime::
fillDevices(bool is_verbose)
{
  if (is_verbose) {
    for (auto platform : sycl::platform::get_platforms()) {
      std::cout << "Platform: "
                << platform.get_info<sycl::info::platform::name>()
                << std::endl;
    }
  }

  if (sycl::device::get_devices(sycl::info::device_type::gpu).empty())
    ARCCORE_FATAL("No GPU device is available for the SYCL runtime");

  // The devices are the GPUs of the platform of the default GPU.
  // They share one context, as required to use USM memory in their queues.
  sycl::device default_device{ sycl::gpu_selector_v };
  std::vector<sycl::device> devices = default_device.get_platform().get_devices(sycl::info::device_type::gpu);
  sycl::context context(devices);

  Int32 index = 0;
  for (const sycl::device& device : devices) {
    std::ostringstream ostr;
    std::ostream& o = ostr;
    o << "\nDevice " << index << " name=" << device.get_info<sycl::info::device::name>() << "\n";
    o << " Version = " << device.get_info<sycl::info::device::version>() << "\n";
    o << " DriverVersion = " << device.get_info<sycl::info::device::driver_version>() << "\n";
    o << " MaxComputeUnits = " << device.get_info<sycl::info::device::max_compute_units>() << "\n";
    o << " MaxWorkGroupSize = " << device.get_info<sycl::info::device::max_work_group_size>() << "\n";
    o << " LocalMemSize = " << device.get_info<sycl::info::device::local_mem_size>() << "\n";
    o << " GlobalMemSize = " << device.get_info<sycl::info::device::global_mem_size>() << "\n";
    o << " MaxMemAllocSize = " << device.get_info<sycl::info::device::max_mem_alloc_size>() << "\n";

    String description(ostr.str());
    if (is_verbose)
      std::cout << description;

    global_default_queues.emplace_back(context, device);

    DeviceInfo device_info;
    device_info.setDescription(description);
    device_info.setDeviceId(DeviceId(index));
    device_info.setName(device.get_info<sycl::info::device::name>());
    m_device_info_list.addDevice(device_info);
    ++index;
  }
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

class SyclMemoryCopier
: public IMemoryCopier
{
  void copy(ConstMemoryView from, eMemoryResource from_mem,
            MutableMemoryView to, eMemoryResource to_mem,
            const RunQueue* queue) override;
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // namespace Arcane::Accelerator::Sycl

namespace
{
Arcane::Accelerator::Sycl::SyclRunnerRuntime global_sycl_runtime;
Arcane::Accelerator::Sycl::SyclMemoryCopier global_sycl_memory_copier;

void _setAllocator(Arcane::Accelerator::AcceleratorMemoryAllocatorBase* allocator)
{
  using namespace Arcane;
  IMemoryResourceMngInternal* mrm = MemoryUtils::getDataMemoryResourceMng()->_internal();
  eMemoryResource mem = allocator->memoryResource();
  mrm->setAllocator(mem, allocator);
  mrm->setMemoryPool(mem, allocator->memoryPool());
}
} // namespace

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace Arcane::Accelerator::Sycl
{

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

void SyclMemoryCopier::
copy(ConstMemoryView from, [[maybe_unused]] eMemoryResource from_mem,
     MutableMemoryView to, [[maybe_unused]] eMemoryResource to_mem,
     const RunQueue* queue)
{
  if (queue) {
    queue->copyMemory(MemoryCopyArgs(to.bytes(), from.bytes()).addAsync(queue->isAsync()));
    return;
  }
  if (from.bytes().size() == 0)
    return;
  _defaultQueue().memcpy(to.data(), from.data(), from.bytes().size()).wait();
}

} // namespace Arcane::Accelerator::Sycl

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

// This function is the entry point used during the dynamic loading
// of this library
extern "C" ARCCORE_EXPORT void
arcaneRegisterAcceleratorRuntimesycl(Arcane::Accelerator::RegisterRuntimeInfo& init_info)
{
  using namespace Arcane;
  using namespace Arcane::Accelerator::Sycl;
  Arcane::Accelerator::Impl::setUsingSYCLRuntime(true);
  Arcane::Accelerator::Impl::setSYCLRunQueueRuntime(&global_sycl_runtime);
  initializeSyclMemoryAllocators();
  MemoryUtils::setAcceleratorHostMemoryAllocator(&unified_memory_sycl_memory_allocator);
  MemoryUtils::setDefaultDataMemoryResource(eMemoryResource::UnifiedMemory);
  IMemoryResourceMngInternal* mrm = MemoryUtils::getDataMemoryResourceMng()->_internal();
  mrm->setIsAccelerator(true);
  _setAllocator(&unified_memory_sycl_memory_allocator);
  _setAllocator(&host_pinned_sycl_memory_allocator);
  _setAllocator(&device_sycl_memory_allocator);
  mrm->setCopier(&global_sycl_memory_copier);
  global_sycl_runtime.fillDevices(init_info.isVerbose());
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/
