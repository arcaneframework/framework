// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* Atomic.h                                                    (C) 2000-2026 */
/*                                                                           */
/* Atomic operations.                                                        */
/*---------------------------------------------------------------------------*/
#ifndef ARCCORE_ACCELERATOR_ATOMIC_H
#define ARCCORE_ACCELERATOR_ATOMIC_H
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include "arccore/accelerator/AcceleratorGlobal.h"
#include "arccore/accelerator/AcceleratorUtils.h"

#if defined(ARCCORE_DEVICE_TARGET_CUDA) || defined(ARCCORE_DEVICE_TARGET_HIP)
#include "arccore/accelerator/CommonCudaHipAtomicImpl.h"
#endif

#include <atomic>
#include <concepts>

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace Arcane::Accelerator
{
//! List of types supporting atomic operations.
// Atomic operations are supported on the same types as CUDA and ROCM
// (int, unsigned int, unsigned long long, double) and also on
// 'float', 'long' and 'unsigned long'.
template <typename T>
concept AcceleratorAtomicConcept = std::same_as<T, float> || std::same_as<T, double>
  || std::same_as<T, int> || std::same_as<T, unsigned int>
  || std::same_as<T, long> || std::same_as<T, unsigned long>
  || std::same_as<T, long long> || std::same_as<T, unsigned long long>;
} // namespace Arcane::Accelerator

namespace Arcane::Accelerator::Impl
{

template <enum eAtomicOperation Operation>
class HostAtomic;
template <enum eAtomicOperation Operation>
class SyclAtomic;

template <>
class HostAtomic<eAtomicOperation::Add>
{
 public:

  template <AcceleratorAtomicConcept DataType> static DataType
  apply(DataType* ptr, DataType value)
  {
    std::atomic_ref<DataType> v(*ptr);
    return v.fetch_add(value);
  }
};

template <>
class HostAtomic<eAtomicOperation::Max>
{
 public:

  template <AcceleratorAtomicConcept DataType> static DataType
  apply(DataType* ptr, DataType value)
  {
    std::atomic_ref<DataType> v(*ptr);
    DataType prev_value = v;
    while (prev_value < value && !v.compare_exchange_weak(prev_value, value)) {
    }
    return prev_value;
  }
};

template <>
class HostAtomic<eAtomicOperation::Min>
{
 public:

  template <AcceleratorAtomicConcept DataType> static DataType
  apply(DataType* ptr, DataType value)
  {
    std::atomic_ref<DataType> v(*ptr);
    DataType prev_value = v;
    while (prev_value > value && !v.compare_exchange_weak(prev_value, value)) {
    }
    return prev_value;
  }
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#if defined(ARCANE_COMPILING_SYCL)

template <>
class SyclAtomic<eAtomicOperation::Add>
{
 public:

  template <AcceleratorAtomicConcept DataType> static DataType
  apply(DataType* ptr, DataType value)
  {
    sycl::atomic_ref<DataType, sycl::memory_order::relaxed, sycl::memory_scope::device> v(*ptr);
    return v.fetch_add(value);
  }
};

template <>
class SyclAtomic<eAtomicOperation::Max>
{
 public:

  template <AcceleratorAtomicConcept DataType> static DataType
  apply(DataType* ptr, DataType value)
  {
    sycl::atomic_ref<DataType, sycl::memory_order::relaxed, sycl::memory_scope::device> v(*ptr);
    return v.fetch_max(value);
  }
};

template <>
class SyclAtomic<eAtomicOperation::Min>
{
 public:

  template <AcceleratorAtomicConcept DataType> static DataType
  apply(DataType* ptr, DataType value)
  {
    sycl::atomic_ref<DataType, sycl::memory_order::relaxed, sycl::memory_scope::device> v(*ptr);
    return v.fetch_min(value);
  }
};

#endif

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

class AtomicImpl
{
 public:

  template <AcceleratorAtomicConcept DataType, enum eAtomicOperation Operation>
  ARCCORE_HOST_DEVICE static inline DataType
  doAtomic(DataType* ptr, DataType value)
  {
#if defined(ARCCORE_DEVICE_TARGET_CUDA) || defined(ARCCORE_DEVICE_TARGET_HIP)
    return Impl::CommonCudaHipAtomic<DataType, Operation>::apply(ptr, value);
#elif defined(ARCCORE_DEVICE_TARGET_SYCL)
    return SyclAtomic<Operation>::apply(ptr, value);
#else
    // With the generic target of AdaptiveCpp, this pass also compiles the device code
    ARCCORE_IF_DEVICE_CODE(return SyclAtomic<Operation>::apply(ptr, value));
    return HostAtomic<Operation>::apply(ptr, value);
#endif
  }

  template <AcceleratorAtomicConcept DataType, enum eAtomicOperation Operation>
  ARCCORE_HOST_DEVICE static inline DataType
  doAtomic(const DataViewGetterSetter<DataType>& view, DataType value)
  {
    return doAtomic<DataType, Operation>(view._address(), value);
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
 * \brief Applies the atomic operation \a Operation to the value at
 * address \a ptr with the value \a value.
 *
 * \retval the old value before addition.
 */
template <enum eAtomicOperation Operation, AcceleratorAtomicConcept DataType, typename ValueType>
ARCCORE_HOST_DEVICE inline DataType
doAtomic(DataType* ptr, ValueType value)
requires(std::convertible_to<ValueType, DataType>)
{
  DataType v = value;
  return Impl::AtomicImpl::doAtomic<DataType, Operation>(ptr, v);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

/*!
 * \brief Applies the atomic operation \a Operation to the view \a view
 * with the value \a value.
 *
 * \retval the old value before addition.
 */
template <enum eAtomicOperation Operation, AcceleratorAtomicConcept DataType, typename ValueType>
ARCCORE_HOST_DEVICE inline DataType
doAtomic(const DataViewGetterSetter<DataType>& view, ValueType value)
requires(std::convertible_to<ValueType, DataType>)
{
  DataType v = value;
  return Impl::AtomicImpl::doAtomic<DataType, Operation>(view, v);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

/*!
 * \brief Atomically adds to the view \a view with the value \a value.
 *
 * \retval the old value before addition.
 */
template <AcceleratorAtomicConcept DataType, typename ValueType>
ARCCORE_HOST_DEVICE inline DataType
doAtomicAdd(const DataViewGetterSetter<DataType>& view, ValueType value)
requires(std::convertible_to<ValueType, DataType>)
{
  DataType v = value;
  return Impl::AtomicImpl::doAtomic<DataType, eAtomicOperation::Add>(view, v);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

/*!
 * \brief Atomically adds the value to the address \a ptr with the value
 * \a value.
 *
 * \retval the old value before addition.
 */
template <AcceleratorAtomicConcept DataType, typename ValueType>
ARCCORE_HOST_DEVICE inline DataType
doAtomicAdd(DataType* ptr, ValueType value)
requires(std::convertible_to<ValueType, DataType>)
{
  DataType v = value;
  return Impl::AtomicImpl::doAtomic<DataType, eAtomicOperation::Add>(ptr, v);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // namespace Arcane::Accelerator

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#endif
