// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* GenericSorter.h                                             (C) 2000-2026 */
/*                                                                           */
/* Sorting algorithm.                                                        */
/*---------------------------------------------------------------------------*/
#ifndef ARCCORE_ACCELERATOR_GENERICSORTER_H
#define ARCCORE_ACCELERATOR_GENERICSORTER_H
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include "arccore/base/ArrayView.h"
#include "arccore/base/FatalErrorException.h"
#include "arccore/base/NotImplementedException.h"

#include "arccore/common/NumArray.h"
#include "arccore/common/accelerator/RunQueue.h"

#include "arccore/accelerator/CommonUtils.h"
#if defined(ARCCORE_COMPILING_SYCL)
#include "arccore/accelerator/RunCommandLoop.h"
#endif

#include <algorithm>

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace Arcane::Accelerator::Impl
{

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

/*!
 * \internal
 * \brief Base class for performing a sort.
 *
 * Contains the necessary arguments to perform the sort.
 */
class ARCCORE_ACCELERATOR_EXPORT GenericSorterBase
{
  friend class GenericSorterMergeSort;

 public:

  explicit GenericSorterBase(const RunQueue& queue)
  : m_queue(queue)
  {}

 protected:

  RunQueue m_queue;
  GenericDeviceStorage m_algo_storage;

 protected:

  void _checkBarrier()
  {
    // The cub or rocprim functions for scan are asynchronous by default.
    // If we have a synchronous RunQueue, then we perform a barrier.
    if (!m_queue.isAsync())
      m_queue.barrier();
  }
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

/*!
 * \internal
 * \brief Class for sorting a list.
 *
 * The associated user class is GenericSorter
 */
class GenericSorterMergeSort
{
  // TODO: Perform malloc on the device associated with the queue.
  //       and also check if we can use mallocAsync().

 public:

  template <typename CompareLambda, typename InputIterator, typename OutputIterator>
  void apply(GenericSorterBase& s, Int32 nb_item, InputIterator input_iter,
             OutputIterator output_iter, const CompareLambda& compare_lambda)
  {
    RunQueue queue = s.m_queue;
    eExecutionPolicy exec_policy = queue.executionPolicy();
    switch (exec_policy) {
#if defined(ARCCORE_COMPILING_CUDA)
    case eExecutionPolicy::CUDA: {
      size_t temp_storage_size = 0;
      cudaStream_t stream = Impl::CudaUtils::toNativeStream(&queue);
      // First call to know the size for allocation
      ARCCORE_CHECK_CUDA(::cub::DeviceMergeSort::SortKeysCopy(nullptr, temp_storage_size,
                                                              input_iter, output_iter, nb_item,
                                                              compare_lambda, stream));

      s.m_algo_storage.allocate(temp_storage_size);
      ARCCORE_CHECK_CUDA(::cub::DeviceMergeSort::SortKeysCopy(s.m_algo_storage.address(), temp_storage_size,
                                                              input_iter, output_iter, nb_item,
                                                              compare_lambda, stream));
    } break;
#endif
#if defined(ARCCORE_COMPILING_HIP)
    case eExecutionPolicy::HIP: {
      size_t temp_storage_size = 0;
      hipStream_t stream = Impl::HipUtils::toNativeStream(&queue);
      // First call to know the size for allocation
      ARCCORE_CHECK_HIP(::hipcub::DeviceMergeSort::SortKeysCopy(nullptr, temp_storage_size,
                                                                input_iter, output_iter, nb_item,
                                                                compare_lambda, stream));

      s.m_algo_storage.allocate(temp_storage_size);

      ARCCORE_CHECK_HIP(::hipcub::DeviceMergeSort::SortKeysCopy(s.m_algo_storage.address(), temp_storage_size,
                                                                input_iter, output_iter, nb_item,
                                                                compare_lambda, stream));
    } break;
#endif
#if defined(ARCCORE_COMPILING_SYCL)
    case eExecutionPolicy::SYCL: {
      {
        // Copy input into output
        auto command = makeCommand(queue);
        command << RUNCOMMAND_LOOP1(iter, nb_item)
        {
          auto [i] = iter();
          *(output_iter + i) = *(input_iter + i);
        };
      }
      SyclSubmitSentry submit_sentry;
#if defined(ARCCORE_HAS_ONEDPL)
      sycl::queue true_queue = AcceleratorUtils::toSyclNativeStream(queue);
      auto policy = oneapi::dpl::execution::make_device_policy(true_queue);
      oneapi::dpl::sort(policy, output_iter, output_iter + nb_item, compare_lambda);
#elif defined(__ADAPTIVECPP__)
      sycl::queue true_queue = AcceleratorUtils::toSyclNativeStream(queue);
      sycl::event e = acpp::algorithms::sort(true_queue, output_iter, output_iter + nb_item, compare_lambda);
      e.wait();
#else
      ARCCORE_THROW(NotImplementedException, "Sort is only implemented for SYCL back-end using oneDPL or AdaptiveCpp");
#endif
    } break;
#endif
    case eExecutionPolicy::Thread:
      // Not yet implemented in multi-thread
      [[fallthrough]];
    case eExecutionPolicy::Sequential: {
      // Copy input into output
      auto output_iter_begin = output_iter;
      for (Int32 i = 0; i < nb_item; ++i) {
        *output_iter = *input_iter;
        ++output_iter;
        ++input_iter;
      }
      std::sort(output_iter_begin, output_iter, compare_lambda);
    } break;
    default:
      ARCCORE_FATAL(getBadPolicyMessage(exec_policy));
    }
  }
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // namespace Arcane::Accelerator::Impl

namespace Arcane::Accelerator
{

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

/*!
 * \brief Generic sorting algorithm on accelerator.
 */
class GenericSorter
: private Impl::GenericSorterBase
{
 public:

  explicit GenericSorter(const RunQueue& queue)
  : Impl::GenericSorterBase(queue)
  {
  }

 public:

  /*!
   * \brief Sorts the entities.
   *
   * Fills \a output with the values of \a input sorted using the comparator
   * by default for the type \a DataType. The \a input array is not modified.
   *
   * \pre output.size() >= input.size()
   */
  template <typename DataType>
  void apply(SmallSpan<const DataType> input, SmallSpan<DataType> output)
  {
    Impl::GenericSorterBase* base_ptr = this;
    Impl::GenericSorterMergeSort gf;
    Int32 nb_item = input.size();
    if (output.size() < nb_item)
      ARCCORE_FATAL("Output size '{0}' is smaller than input size '{1}'",
                    output.size(), nb_item);
    gf.apply(*base_ptr, nb_item, input.data(), output.data(), std::less<DataType>{});
  }
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // namespace Arcane::Accelerator

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#endif

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/
