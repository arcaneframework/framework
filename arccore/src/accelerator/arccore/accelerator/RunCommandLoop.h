// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* RunCommandLoop.h                                            (C) 2000-2026 */
/*                                                                           */
/* Macros for executing a loop on a command.                                 */
/*---------------------------------------------------------------------------*/
#ifndef ARCCORE_ACCELERATOR_RUNCOMMANDLOOP_H
#define ARCCORE_ACCELERATOR_RUNCOMMANDLOOP_H
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include "arccore/common/SequentialFor.h"
#include "arccore/common/StridedLoopRanges.h"
#include "arccore/common/accelerator/RunCommand.h"
#include "arccore/common/accelerator/RunCommandPolicy.h"
#include "arccore/concurrency/ParallelFor.h"
#include "arccore/accelerator/KernelLauncher.h"

#include <type_traits>

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace Arcane
{

template <int N, typename IndexType_>
constexpr ARCCORE_HOST_DEVICE SimpleForLoopRanges<N, IndexType_>::LoopIndexType
arcaneGetLoopIndexCudaHip(const SimpleForLoopRanges<N, IndexType_>& bounds, IndexType_ i)
{
  return bounds.getIndices(i);
}

template <int N, typename IndexType_>
constexpr ARCCORE_HOST_DEVICE ComplexForLoopRanges<N, IndexType_>::LoopIndexType
arcaneGetLoopIndexCudaHip(const ComplexForLoopRanges<N, IndexType_>& bounds, IndexType_ i)
{
  return bounds.getIndices(i);
}

#if defined(ARCCORE_COMPILING_SYCL)

template <int N, typename IndexType_>
SimpleForLoopRanges<N, IndexType_>::LoopIndexType
arcaneGetLoopIndexSycl(const SimpleForLoopRanges<N, IndexType_>& bounds, sycl::nd_item<1> x)
{
  return bounds.getIndices(static_cast<IndexType_>(x.get_global_id(0)));
}

template <int N, typename IndexType_>
ComplexForLoopRanges<N, IndexType_>::LoopIndexType
arcaneGetLoopIndexSycl(const ComplexForLoopRanges<N, IndexType_>& bounds, sycl::nd_item<1> x)
{
  return bounds.getIndices(static_cast<IndexType_>(x.get_global_id(0)));
}

template <int N, typename IndexType_>
SimpleForLoopRanges<N, IndexType_>::LoopIndexType
arcaneGetLoopIndexSycl(const SimpleForLoopRanges<N, IndexType_>& bounds, sycl::id<1> x)
{
  return bounds.getIndices(static_cast<IndexType_>(x));
}

template <int N, typename IndexType_>
ComplexForLoopRanges<N, IndexType_>::LoopIndexType
arcaneGetLoopIndexSycl(const ComplexForLoopRanges<N, IndexType_>& bounds, sycl::id<1> x)
{
  return bounds.getIndices(static_cast<IndexType_>(x));
}

#endif

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // namespace Arcane

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace Arcane::Accelerator::Impl
{

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

// We use 'Argument dependent lookup' to find 'arcaneGetLoopIndexCudaHip'
#if defined(ARCCORE_COMPILING_CUDA_OR_HIP)

template <typename LoopBoundType, typename Lambda, typename... RemainingArgs> __global__ void
doDirectGPULambdaArrayBounds2(LoopBoundType bounds, Lambda func, RemainingArgs... remaining_args)
{
  using namespace Arcane::Accelerator::Impl;

  // TODO: to be removed when old reductions are gone
  auto privatizer = privatize(func);
  auto& body = privatizer.privateCopy();

  // The index of the thread has the same type as the indexes of the loop
  using IndexType = decltype(arcaneGetLoopIndexCudaHip(bounds, {}))::ExtentIndexType;
  IndexType i = static_cast<IndexType>(blockDim.x) * blockIdx.x + threadIdx.x;

  CudaHipKernelRemainingArgsHelper::applyAtBegin(i, remaining_args...);
  if constexpr (requires { bounds.nbStride(); }) {
    // Experimental test to use a stride of the grid size. The number of
    // strides is given by bounds.nbStride().
    Int32 nb_grid_stride = bounds.nbStride();
    IndexType offset = static_cast<IndexType>(blockDim.x) * gridDim.x;
#pragma unroll 4
    for (Int32 k = 0; k < nb_grid_stride; ++k) {
      IndexType true_i = i + (offset * k);
      if (true_i < bounds.nbOriginalElement()) {
        body(arcaneGetLoopIndexCudaHip(bounds, true_i), remaining_args...);
      }
    }
  }
  else {
    if (i < bounds.nbElement()) {
      body(arcaneGetLoopIndexCudaHip(bounds, i), remaining_args...);
    }
  }
  CudaHipKernelRemainingArgsHelper::applyAtEnd(i, remaining_args...);
}

#endif

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#if defined(ARCCORE_COMPILING_SYCL)

//! N-dimensional loop without indirection
template <typename LoopBoundType, typename Lambda, typename... RemainingArgs>
class DoDirectSYCLLambdaArrayBounds
{
  // The index of the thread has the same type as the indexes of the loop
  using IndexType = LoopBoundType::ExtentIndexType;

 public:

  void operator()(sycl::nd_item<1> x, SmallSpan<std::byte> shared_memory,
                  LoopBoundType bounds, Lambda func,
                  RemainingArgs... remaining_args) const
  {
    auto privatizer = privatize(func);
    auto& body = privatizer.privateCopy();
    IndexType i = static_cast<IndexType>(x.get_global_id(0));
    SyclKernelRemainingArgsHelper::applyAtBegin(x, shared_memory, remaining_args...);
    if (i < bounds.nbElement()) {
      // If possible, pass \a x as an argument
      body(arcaneGetLoopIndexSycl(bounds, x), remaining_args...);
    }
    SyclKernelRemainingArgsHelper::applyAtEnd(x, shared_memory, remaining_args...);
  }
  void operator()(sycl::id<1> x, LoopBoundType bounds, Lambda func) const
  {
    auto privatizer = privatize(func);
    auto& body = privatizer.privateCopy();

    IndexType i = static_cast<IndexType>(x);
    if (i < bounds.nbElement()) {
      body(arcaneGetLoopIndexSycl(bounds, i));
    }
  }
};

#endif

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

template <bool is_grid, typename LoopBoundType>
auto _createFinalBounds(const LoopBoundType& bounds, RunCommand& command)
{
  if constexpr (is_grid) {
    return Impl::StridedLoopRanges<LoopBoundType>(command.nbStride(), bounds);
  }
  else
    return bounds;
}
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/
/*!
 * \brief Applies the lambda \a func on a loop \a bounds, optionally using
 * the policies in \a Policies.
 *
 * The lambda \a func is applied to the command \a command.
 * \a bound is the loop type. Supported types are:
 *
 * - SimpleForLoopRanges
 * - ComplexForLoopRanges
 *
 * Additional arguments \a other_args are used to support
 * features such as reductions (ReducerSum2, ReducerMax2, ...)
 * or local memory management (via LocalMemory).
 *
 * \c AcceleratorOnly and \c HostOnly skip execution when the command's
 * execution policy does not match. \c EnableGridStride selects strided loop
 * bounds for CUDA and HIP when grid-stride support is available.
 */
template <typename Policies = RunCommandPolicy<>, typename LoopBoundType, typename Lambda,
          typename... RemainingArgs> void
_applyGenericLoop(RunCommand& command, LoopBoundType bounds,
                  const Lambda& func, const RemainingArgs&... other_args)
{
  Int64 vsize = bounds.nbElement();
  if (vsize == 0)
    return;

  const eExecutionPolicy exec_policy = command.executionPolicy();
  const bool is_accelerator_policy = isAcceleratorPolicy(exec_policy);

  constexpr bool is_available_on_accelerator = !HasRunCommandPolicyV<HostOnly, Policies>;
  constexpr bool is_available_on_host = !HasRunCommandPolicyV<AcceleratorOnly, Policies>;

  // The macro is kept for compatibility with previous experiments.
  // It will be removed at end of 2027.
#if defined(ARCCORE_EXPERIMENTAL_GRID_STRIDE)
  constexpr bool is_grid_stride_enabled = true;
#else
  constexpr bool is_grid_stride_enabled = HasRunCommandPolicyV<EnableGridStride, Policies>;
#endif

  if (is_accelerator_policy){
    // If grid stride is enabled then the loop bound type is an instance of StridedLoopRanges.
    using StridedLoopBoundType = Impl::StridedLoopRanges<LoopBoundType>;
    using TrueLoopBoundType [[maybe_unused]] = std::conditional_t<is_grid_stride_enabled, StridedLoopBoundType, LoopBoundType>;
    auto final_bounds = _createFinalBounds<is_grid_stride_enabled>(bounds, command);
    Int64 loop_size = vsize;
    if constexpr (is_grid_stride_enabled) {
      // grid stride is not enable with SYCL so do not change loop size in this case
      if (exec_policy == eExecutionPolicy::CUDA || exec_policy == eExecutionPolicy::HIP){
        loop_size = final_bounds.strideValue();
      }
    }
    Impl::RunCommandLaunchInfo launch_info(command, loop_size);
    if constexpr (is_available_on_accelerator){
      launch_info.beginExecute();
      if (exec_policy == eExecutionPolicy::CUDA){
        ARCCORE_KERNEL_CUDA_FUNC((Impl::doDirectGPULambdaArrayBounds2<TrueLoopBoundType, Lambda, RemainingArgs...>),
                                 launch_info, func, final_bounds, other_args...);
      }
      else if (exec_policy == eExecutionPolicy::HIP){
        ARCCORE_KERNEL_HIP_FUNC((Impl::doDirectGPULambdaArrayBounds2<TrueLoopBoundType, Lambda, RemainingArgs...>),
                                launch_info, func, final_bounds, other_args...);
      }
      else if (exec_policy == eExecutionPolicy::SYCL) {
        // NOTE: grid stride is not yet available in the SYCL backend
        ARCCORE_KERNEL_SYCL_FUNC((Impl::DoDirectSYCLLambdaArrayBounds<LoopBoundType, Lambda, RemainingArgs...>{}),
                                 launch_info, func, bounds, other_args...);
      }
      launch_info.endExecute();
    }
    else
      ARCCORE_FATAL("Can not use Host execution policy with a kernel using AcceleratorOnly RunCommandPolicy");
  }
  else{
    Impl::RunCommandLaunchInfo launch_info(command, vsize);
    launch_info.beginExecute();
    if constexpr (is_available_on_host) {
      if (exec_policy == eExecutionPolicy::Sequential)
        arccoreSequentialFor(bounds, func, other_args...);
      else if (exec_policy==eExecutionPolicy::Thread)
        arccoreParallelFor(bounds, launch_info.loopRunInfo(), func, other_args...);
      else
        ARCCORE_FATAL("Invalid execution policy '{0}'", exec_policy);
    }
    else
      ARCCORE_FATAL("Can not use accelerator execution policy with a kernel using HostOnly RunCommandPolicy");
    launch_info.endExecute();
  }
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/
/*!
 * \brief Class to store arguments of a RunCommand.
 *
 * `LoopBoundType` is the loop type. For example, it can be
 * a SimpleForLoopRanges or a ComplexForLoopRanges.
 */
template <typename LoopBoundType, typename... RemainingArgs>
class ArrayBoundRunCommand
{
 public:

  ArrayBoundRunCommand(RunCommand& command, const LoopBoundType& bounds)
  : m_command(command)
  , m_bounds(bounds)
  {
  }
  ArrayBoundRunCommand(RunCommand& command, const LoopBoundType& bounds, const std::tuple<RemainingArgs...>& args)
  : m_command(command)
  , m_bounds(bounds)
  , m_remaining_args(args)
  {
  }
  RunCommand& m_command;
  LoopBoundType m_bounds;
  std::tuple<RemainingArgs...> m_remaining_args;
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

/*!
 * \brief Class to manage additional parameters of commands.
 */
template <typename LoopBoundType, typename... RemainingArgs>
class ExtendedArrayBoundLoop
{
 public:

  ExtendedArrayBoundLoop(const LoopBoundType& bounds, RemainingArgs... args)
  : m_bounds(bounds)
  , m_remaining_args(args...)
  {
  }
  LoopBoundType m_bounds;
  std::tuple<RemainingArgs...> m_remaining_args;
};

//! Stream wrapper that carries a compile-time policy list for a RunCommand.
template <typename Policies>
class PolicyRunCommand
{
 public:

  //! Creates a policy-aware stream wrapper for a command.
  explicit PolicyRunCommand(RunCommand& command)
  : m_command(command)
  {}

  RunCommand& m_command;
};

//! Stream value holding loop bounds and arguments together with their policies.
template <typename Policies, typename LoopBoundType, typename... RemainingArgs>
class PolicyArrayBoundRunCommand
{
 public:

  //! Stores the command, loop bounds, and additional loop arguments.
  PolicyArrayBoundRunCommand(RunCommand& command, ExtendedArrayBoundLoop<LoopBoundType, RemainingArgs...>&& loop)
  : m_command(command)
  , m_bounds(std::move(loop.m_bounds))
  , m_remaining_args(std::move(loop.m_remaining_args))
  {}

  RunCommand& m_command;
  LoopBoundType m_bounds;
  std::tuple<RemainingArgs...> m_remaining_args;
};

//! Preserves the policy list while attaching source trace information.
template <typename Policies>
PolicyRunCommand<Policies> operator<<(PolicyRunCommand<Policies> command, const TraceInfo& trace_info)
{
  command.m_command << trace_info;
  return command;
}

//! Adds loop bounds to a policy-aware command stream.
template <typename Policies, typename LoopBoundType, typename... RemainingArgs>
PolicyArrayBoundRunCommand<Policies, LoopBoundType, RemainingArgs...>
operator<<(PolicyRunCommand<Policies> command,
           ExtendedArrayBoundLoop<LoopBoundType, RemainingArgs...>&& loop)
{
  return { command.m_command, std::move(loop) };
}

//! Executes the loop body with the policy list carried by the stream.
template <typename Policies, typename LoopBoundType, typename... RemainingArgs, typename Lambda>
void operator<<(PolicyArrayBoundRunCommand<Policies, LoopBoundType, RemainingArgs...>&& run_command,
                const Lambda& func)
{
  std::apply([&](auto... args) {
    _applyGenericLoop<Policies>(run_command.m_command, run_command.m_bounds, func, args...);
  }, run_command.m_remaining_args);
}

template <typename LoopBoundType, typename... RemainingArgs> auto
makeExtendedArrayBoundLoop(const LoopBoundType& bounds, RemainingArgs... args)
-> ExtendedArrayBoundLoop<LoopBoundType, RemainingArgs...>
{
  return ExtendedArrayBoundLoop<LoopBoundType, RemainingArgs...>(bounds, args...);
}

template <typename LoopBoundType, typename... RemainingArgs> auto
makeExtendedLoop(const LoopBoundType& bounds, RemainingArgs... args)
-> ExtendedArrayBoundLoop<LoopBoundType, RemainingArgs...>
{
  return ExtendedArrayBoundLoop<LoopBoundType, RemainingArgs...>(bounds, args...);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/
/*!
 * \brief Applies the lambda \a func on the iteration range given by \a bounds.
 *
 * \a other_args contains any additional arguments passed to
 * the lambda.
 */
template <typename LoopBoundType, typename Lambda, typename... RemainingArgs> void
runExtended(RunCommand& command, LoopBoundType bounds,
            const Lambda& func, const std::tuple<RemainingArgs...>& other_args)
{
  std::apply([&](auto... vs) { _applyGenericLoop(command, bounds, func, vs...); }, other_args);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

//! Applies the lambda \a func on the iteration range given by \a bounds
template <typename Policies = RunCommandPolicy<>, typename LoopBoundType, typename Lambda> void
runGeneric(RunCommand& command, const LoopBoundType& bounds, const Lambda& func)
{
  Impl::_applyGenericLoop<Policies>(command, bounds, func);
}

// Specialization for ArrayBound.
//! Applies the lambda \a func on the iteration range given by \a bounds with optional policies.
template <typename Policies = RunCommandPolicy<>, typename ExtentType, typename Lambda> void
runGeneric(RunCommand& command, ArrayBounds<ExtentType> bounds, const Lambda& func)
{
  Impl::_applyGenericLoop<Policies>(command, SimpleForLoopRanges<ExtentType::rank()>(bounds), func);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // namespace Arcane::Accelerator::Impl

namespace Arcane::Accelerator
{

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

/*!
 * \brief Applies a policy list to a command used with a loop macro.
 *
 * The returned wrapper accepts the same stream expression as a RunCommand,
 * so the signatures of \c RUNCOMMAND_LOOP and \c RUNCOMMAND_LOOP1 remain
 * unchanged. For example:
 * \code
 * withRunCommandPolicy<RunCommandPolicy<HostOnly>>(command)
 *   << RUNCOMMAND_LOOP1(i, size) { doWork(i); };
 * \endcode
 *
 * The loop is skipped when the command's execution policy is an accelerator.
 */
template <typename Policies>
Impl::PolicyRunCommand<Policies> withRunCommandPolicy(RunCommand& command)
{
  return Impl::PolicyRunCommand<Policies>(command);
}

// TODO: to be deprecated and removed
//! Applies the lambda \a func on the iteration range given by \a bounds
template <typename ExtentType, typename Lambda> void
run(RunCommand& command, ArrayBounds<ExtentType> bounds, const Lambda& func)
{
  Impl::_applyGenericLoop(command, SimpleForLoopRanges<ExtentType::rank()>(bounds), func);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

// TODO: to be deprecated and removed
//! Applies the lambda \a func on the iteration range given by \a bounds
template <int N, typename Lambda> void
run(RunCommand& command, SimpleForLoopRanges<N, Int32> bounds, const Lambda& func)
{
  Impl::_applyGenericLoop(command, bounds, func);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

// TODO: to be deprecated and removed
//! Applies the lambda \a func on the iteration range given by \a bounds
template <int N, typename Lambda> void
run(RunCommand& command, ComplexForLoopRanges<N, Int32> bounds, const Lambda& func)
{
  Impl::_applyGenericLoop(command, bounds, func);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

/*!
 * \brief Applies a loop with an optional compile-time policy list.
 *
 * For example, call \c launchRunCommand<RunCommandPolicy<HostOnly>>() to
 * run the loop only for host execution policies.
 */
template <typename Policies = RunCommandPolicy<>, int N, typename IndexType_, typename Lambda> void
launchRunCommand(RunCommand& command, SimpleForLoopRanges<N, IndexType_> bounds, Lambda func)
{
  Impl::_applyGenericLoop<Policies>(command, bounds, func);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

//! Applies the lambda \a func on the iteration range given by \a bounds
template <typename Policies = RunCommandPolicy<>, int N, typename IndexType_, typename Lambda> void
launchRunCommand(RunCommand& command, ComplexForLoopRanges<N, IndexType_> bounds, const Lambda& func)
{
  Impl::_applyGenericLoop<Policies>(command, bounds, func);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

template <typename ExtentType> auto
operator<<(RunCommand& command, const ArrayBounds<ExtentType>& bounds)
-> Impl::ArrayBoundRunCommand<SimpleForLoopRanges<ExtentType::rank(), Int32>>
{
  return { command, bounds };
}

template <typename LoopBoundType, typename... RemainingArgs> auto
operator<<(RunCommand& command, const Impl::ExtendedArrayBoundLoop<LoopBoundType, RemainingArgs...>& ex_loop)
-> Impl::ArrayBoundRunCommand<LoopBoundType, RemainingArgs...>
{
  return { command, ex_loop.m_bounds, ex_loop.m_remaining_args };
}

template <int N> Impl::ArrayBoundRunCommand<SimpleForLoopRanges<N>>
operator<<(RunCommand& command, const SimpleForLoopRanges<N, Int32>& bounds)
{
  return { command, bounds };
}

template <int N> Impl::ArrayBoundRunCommand<ComplexForLoopRanges<N>>
operator<<(RunCommand& command, const ComplexForLoopRanges<N, Int32>& bounds)
{
  return { command, bounds };
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // namespace Arcane::Accelerator

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace Arcane::Accelerator::Impl
{

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

template <typename LoopBoundType, typename Lambda, typename... RemainingArgs>
inline void operator<<(ArrayBoundRunCommand<LoopBoundType, RemainingArgs...>&& nr, const Lambda& f)
{
  if constexpr (sizeof...(RemainingArgs) > 0) {
    runExtended(nr.m_command, nr.m_bounds, f, nr.m_remaining_args);
  }
  else {
    runGeneric(nr.m_command, nr.m_bounds, f);
  }
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // namespace Arcane::Accelerator::Impl

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

//! Loop on accelerator
#define RUNCOMMAND_LOOP(iter_name, bounds, ...) \
  A_FUNCINFO << ::Arcane::Accelerator::Impl::makeExtendedLoop(bounds __VA_OPT__(, __VA_ARGS__)) \
             << [=] ARCCORE_HOST_DEVICE(typename decltype(bounds)::LoopIndexType iter_name __VA_OPT__(ARCCORE_RUNCOMMAND_REMAINING_FOR_EACH(__VA_ARGS__)))

//! Loop on accelerator
#define RUNCOMMAND_LOOPN(iter_name, N, ...) \
  A_FUNCINFO << Arcane::ArrayBounds<typename Arcane::MDDimType<N>::DimType>(__VA_ARGS__) << [=] ARCCORE_HOST_DEVICE(Arcane::MDIndex<N> iter_name)

//! 2D loop on accelerator
#define RUNCOMMAND_LOOP2(iter_name, x1, x2) \
  A_FUNCINFO << Arcane::ArrayBounds<MDDim2>(x1, x2) << [=] ARCCORE_HOST_DEVICE(Arcane::MDIndex<2> iter_name)

//! 3D loop on accelerator
#define RUNCOMMAND_LOOP3(iter_name, x1, x2, x3) \
  A_FUNCINFO << Arcane::ArrayBounds<MDDim3>(x1, x2, x3) << [=] ARCCORE_HOST_DEVICE(Arcane::MDIndex<3> iter_name)

//! 4D loop on accelerator
#define RUNCOMMAND_LOOP4(iter_name, x1, x2, x3, x4) \
  A_FUNCINFO << Arcane::ArrayBounds<MDDim4>(x1, x2, x3, x4) << [=] ARCCORE_HOST_DEVICE(Arcane::MDIndex<4> iter_name)

/*!
 * \brief 1D loop on accelerator with additional arguments.
 *
 * This macro allows adding arguments. These arguments can be
 * reduction values (such as the classes Arcane::Accelerator::ReducerSum2,
 * Arcane::Accelerator::ReducerMax2 or Arcane::Accelerator::ReducerMin2) or data
 * in local memory (via the class Arcane::Accelerator::LocalMemory).
 */
#define RUNCOMMAND_LOOP1(iter_name, x1, ...) \
  A_FUNCINFO << ::Arcane::Accelerator::Impl::makeExtendedArrayBoundLoop(::Arcane::SimpleForLoopRanges<1>(x1) __VA_OPT__(, __VA_ARGS__)) \
             << [=] ARCCORE_HOST_DEVICE(Arcane::MDIndex<1> iter_name __VA_OPT__(ARCCORE_RUNCOMMAND_REMAINING_FOR_EACH(__VA_ARGS__)))

/*!
 * \brief Loop on accelerator for execution with a single thread.
 */
#define RUNCOMMAND_SINGLE(...) \
  A_FUNCINFO << ::Arcane::Accelerator::Impl::makeExtendedArrayBoundLoop(::Arcane::SimpleForLoopRanges<1>(1) __VA_OPT__(, __VA_ARGS__)) \
             << [=] ARCCORE_HOST_DEVICE(Arcane::MDIndex<1> __VA_OPT__(ARCCORE_RUNCOMMAND_REMAINING_FOR_EACH(__VA_ARGS__)))

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#endif
