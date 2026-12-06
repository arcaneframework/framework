// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* AcceleratorUtils.h                                          (C) 2000-2026 */
/*                                                                           */
/* Utility functions common to all runtimes.                                 */
/*---------------------------------------------------------------------------*/
#ifndef ARCCORE_ACCELERATOR_ACCELERATORUTILS_H
#define ARCCORE_ACCELERATOR_ACCELERATORUTILS_H
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include "arccore/accelerator/AcceleratorGlobal.h"

#if defined(ARCCORE_HAS_HIP)
#include "arccore/accelerator_native/HipAccelerator.h"
#endif
#if defined(ARCCORE_HAS_CUDA)
#include "arccore/accelerator_native/CudaAccelerator.h"
#endif
#if defined(ARCCORE_COMPILING_SYCL)
#include "arccore/base/FloatingPointExceptionSentry.h"
#include "arccore/accelerator_native/SyclAccelerator.h"
#endif

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace Arcane::Accelerator::Impl
{

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#if defined(ARCCORE_HAS_CUDA)
class ARCCORE_ACCELERATOR_EXPORT CudaUtils
{
 public:

  static cudaStream_t toNativeStream(const RunQueue* queue);
  static cudaStream_t toNativeStream(const RunQueue& queue);
  static cudaStream_t toNativeStream(const NativeStream& v);
};
#endif

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#if defined(ARCCORE_HAS_HIP)
class ARCCORE_ACCELERATOR_EXPORT HipUtils
{
 public:

  static hipStream_t toNativeStream(const RunQueue* queue);
  static hipStream_t toNativeStream(const RunQueue& queue);
  static hipStream_t toNativeStream(const NativeStream& v);
};
#endif

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#if defined(ARCCORE_COMPILING_SYCL)
class ARCCORE_ACCELERATOR_EXPORT SyclUtils
{
 public:

  static sycl::queue toNativeStream(const RunQueue* queue);
  static sycl::queue toNativeStream(const RunQueue& queue);
  static sycl::queue toNativeStream(const NativeStream& v);
};

/*!
 * \brief Disables the floating point exceptions while kernels are submitted.
 *
 * A kernel may be compiled at its first submission, in the calling thread.
 * The compiler of NVIDIA then does floating point divisions by zero.
 */
class SyclSubmitSentry
: private FloatingPointExceptionSentry
{
 public:

  SyclSubmitSentry()
  : FloatingPointExceptionSentry(false)
  {}
};
#endif

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // namespace Arcane::Accelerator::Impl

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace Arcane::Accelerator::AcceleratorUtils
{

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#if defined(ARCCORE_HAS_CUDA)

/*!
 * \brief Returns the cudaStream_t instance associated with \q queue.
 *
 * An exception is raised if queue.executionPolicy() != eExecutionPolicy::CUDA.
 */
inline cudaStream_t
toCudaNativeStream(const RunQueue& queue)
{
  return Impl::CudaUtils::toNativeStream(queue);
}
#endif

#if defined(ARCCORE_HAS_HIP)

/*!
 * \brief Returns the hipStream_t instance associated with \q queue.
 *
 * An exception is raised if queue.executionPolicy() != eExecutionPolicy::HIP.
 */
inline hipStream_t
toHipNativeStream(const RunQueue& queue)
{
  return Impl::HipUtils::toNativeStream(queue);
}
#endif

#if defined(ARCCORE_COMPILING_SYCL)

/*!
 * \brief Returns the hipStream_t instance associated with \q queue.
 *
 * An exception is raised if queue.executionPolicy() != eExecutionPolicy::SYCL.
 */
inline sycl::queue
toSyclNativeStream(const RunQueue& queue)
{
  return Impl::SyclUtils::toNativeStream(queue);
}
#endif

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // namespace Arcane::Accelerator::AcceleratorUtils

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#endif

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/
