// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* ForLoopRanges.h                                             (C) 2000-2026 */
/*                                                                           */
/* Iteration ranges for loops.                                               */
/*---------------------------------------------------------------------------*/
#ifndef ARCCORE_BASE_FORLOOPRANGES_H
#define ARCCORE_BASE_FORLOOPRANGES_H
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include "arccore/base/ArrayBounds.h"

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace Arcane
{

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/
/*!
 * \brief Iteration range for a loop.
 */
template <typename IndexType_>
class ForLoopRange
{
 public:

  using ExtentIndexType = IndexType_;

 public:

  //! Creates an interval between *[lower_bound,lower_bound+size[*
  ForLoopRange(IndexType_ lower_bound, IndexType_ size)
  : m_lower_bound(lower_bound)
  , m_size(size)
  {}
  //! Creates an interval between *[0,size[*
  explicit(false) ForLoopRange(IndexType_ size)
  : m_lower_bound(0)
  , m_size(size)
  {}

 public:

  constexpr IndexType_ lowerBound() const { return m_lower_bound; }
  constexpr IndexType_ size() const { return m_size; }
  constexpr IndexType_ upperBound() const { return m_lower_bound + m_size; }

 private:

  IndexType_ m_lower_bound;
  IndexType_ m_size;
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/
/*!
 * \brief Simple iteration range.
 *
 * The starting indices for each dimension start at 0.
 */
template <int N, typename IndexType_>
class SimpleForLoopRanges
{
  friend class ComplexForLoopRanges<N, IndexType_>;

 public:

  using ArrayBoundsType = ArrayBounds<typename MDDimType<N, IndexType_>::DimType>;
  using MDIndexType = ArrayBoundsType::MDIndexType;
  using ArrayIndexType = MDIndexType;
  using LoopIndexType = ArrayIndexType;
  using ExtentIndexType = IndexType_;

  using IndexType ARCCORE_DEPRECATED_REASON("Use 'MDIndexType' instead") = MDIndexType;

 public:

  explicit SimpleForLoopRanges(std::array<ExtentIndexType, N> b)
  : m_bounds(b)
  {}
  explicit(false) SimpleForLoopRanges(ArrayBoundsType b)
  : m_bounds(b)
  {}

 public:

  template <Int32 I> static constexpr ExtentIndexType lowerBound() { return 0; }
  template <Int32 I> constexpr ExtentIndexType upperBound() const { return m_bounds.template constExtent<I>(); }
  template <Int32 I> constexpr ExtentIndexType extent() const { return m_bounds.template constExtent<I>(); }
  constexpr Int64 nbElement() const { return m_bounds.nbElement(); }
  constexpr MDIndexType getIndices(ExtentIndexType i) const { return m_bounds.getIndices(i); }

 private:

  ArrayBoundsType m_bounds;
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/
/*!
 * \brief Complex iteration range.
 *
 * The starting indices for each dimension are specified by \a lower and
 * the number of elements in each dimension by \a extents.
 */
template <int N, typename IndexType_>
class ComplexForLoopRanges
{
  template <int OtherN, typename OtherIndexType> friend class ComplexForLoopRanges;

 public:

  using ArrayBoundsType = ArrayBounds<typename MDDimType<N, IndexType_>::DimType>;
  using MDIndexType = ArrayBoundsType::MDIndexType;
  using ArrayIndexType = MDIndexType;
  using LoopIndexType = ArrayIndexType;
  using ExtentIndexType = IndexType_;

  using IndexType ARCCORE_DEPRECATED_REASON("Use 'MDIndexType' instead") = MDIndexType;

 public:

  ComplexForLoopRanges(ArrayBoundsType lower, ArrayBoundsType extents)
  : m_lower_bounds(lower.asStdArray())
  , m_extents(extents)
  {}
  explicit(false) ComplexForLoopRanges(const SimpleForLoopRanges<N, IndexType_>& bounds)
  : m_extents(bounds.m_bounds)
  {}

 public:

  //! Convert from loop with different index type
  template <typename OtherIndexType> static ComplexForLoopRanges
  fromOther(const ComplexForLoopRanges<N, OtherIndexType>& other_loop)
  {
    auto a = MDIndexType::fromOther(other_loop.m_lower_bounds);
    auto b = ArrayBoundsType::fromOther(other_loop.m_extents);
    return ComplexForLoopRanges(a, b);
  }

 private:

  ComplexForLoopRanges(MDIndexType lower, ArrayBoundsType extents)
  : m_lower_bounds(lower)
  , m_extents(extents)
  {}

 public:

  template <Int32 I> constexpr Int32 lowerBound() const { return m_lower_bounds[I]; }
  template <Int32 I> constexpr Int32 upperBound() const { return m_lower_bounds[I] + m_extents.template constExtent<I>(); }
  template <Int32 I> constexpr Int32 extent() const { return m_extents.template constExtent<I>(); }
  constexpr Int64 nbElement() const { return m_extents.nbElement(); }
  constexpr MDIndexType getIndices(ExtentIndexType i) const
  {
    auto x = m_extents.getIndices(i);
    x.add(m_lower_bounds);
    return x;
  }
  constexpr ArrayBoundsType extents() const { return m_extents; }

 private:

  MDIndexType m_lower_bounds;
  ArrayBoundsType m_extents;
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

//! Creates an iteration range [0,n1[, [0,n2[
inline SimpleForLoopRanges<1>
makeLoopRanges(Int32 n1)
{
  using BoundsType = SimpleForLoopRanges<1>::ArrayBoundsType;
  using ArrayExtentType = BoundsType::ArrayExtentType;

  return BoundsType(ArrayExtentType(n1));
}

//! Creates an iteration range [0,n1[, [0,n2[
inline SimpleForLoopRanges<2>
makeLoopRanges(Int32 n1, Int32 n2)
{
  using BoundsType = SimpleForLoopRanges<2>::ArrayBoundsType;
  using ArrayExtentType = BoundsType::ArrayExtentType;

  return BoundsType(ArrayExtentType(n1, n2));
}

//! Creates an iteration range [0,n1[, [0,n2[, [0,n3[
inline SimpleForLoopRanges<3>
makeLoopRanges(Int32 n1, Int32 n2, Int32 n3)
{
  using BoundsType = SimpleForLoopRanges<3>::ArrayBoundsType;
  using ArrayExtentType = BoundsType::ArrayExtentType;

  return BoundsType(ArrayExtentType(n1, n2, n3));
}

//! Creates an iteration range [0,n1[, [0,n2[, [0,n3[, [0,n4[
inline SimpleForLoopRanges<4>
makeLoopRanges(Int32 n1, Int32 n2, Int32 n3, Int32 n4)
{
  using BoundsType = SimpleForLoopRanges<4>::ArrayBoundsType;
  using ArrayExtentType = BoundsType::ArrayExtentType;

  return BoundsType(ArrayExtentType(n1, n2, n3, n4));
}

//! Creates an iteration range in N.
inline ComplexForLoopRanges<1>
makeLoopRanges(ForLoopRange<Int32> n1)
{
  using BoundsType = ComplexForLoopRanges<1>::ArrayBoundsType;
  using ArrayExtentType = BoundsType::ArrayExtentType;

  BoundsType lower_bounds(ArrayExtentType(n1.lowerBound()));
  BoundsType sizes(ArrayExtentType(n1.size()));
  return { lower_bounds, sizes };
}

//! Creates an iteration range in N^2.
inline ComplexForLoopRanges<2>
makeLoopRanges(ForLoopRange<Int32> n1, ForLoopRange<Int32> n2)
{
  using BoundsType = ComplexForLoopRanges<2>::ArrayBoundsType;
  using ArrayExtentType = BoundsType::ArrayExtentType;

  BoundsType lower_bounds(ArrayExtentType(n1.lowerBound(), n2.lowerBound()));
  BoundsType sizes(ArrayExtentType(n1.size(), n2.size()));
  return { lower_bounds, sizes };
}

//! Creates an iteration range in N^3.
inline ComplexForLoopRanges<3>
makeLoopRanges(ForLoopRange<Int32> n1, ForLoopRange<Int32> n2, ForLoopRange<Int32> n3)
{
  using BoundsType = ComplexForLoopRanges<3>::ArrayBoundsType;
  using ArrayExtentType = BoundsType::ArrayExtentType;

  BoundsType lower_bounds(ArrayExtentType(n1.lowerBound(), n2.lowerBound(), n3.lowerBound()));
  BoundsType sizes(ArrayExtentType(n1.size(), n2.size(), n3.size()));
  return { lower_bounds, sizes };
}

//! Creates an iteration range in N^4.
inline ComplexForLoopRanges<4>
makeLoopRanges(ForLoopRange<Int32> n1, ForLoopRange<Int32> n2, ForLoopRange<Int32> n3, ForLoopRange<Int32> n4)
{
  using BoundsType = ComplexForLoopRanges<4>::ArrayBoundsType;
  using ArrayExtentType = BoundsType::ArrayExtentType;

  BoundsType lower_bounds(ArrayExtentType(n1.lowerBound(), n2.lowerBound(), n3.lowerBound(), n4.lowerBound()));
  BoundsType sizes(ArrayExtentType(n1.size(), n2.size(), n3.size(), n4.size()));
  return { lower_bounds, sizes };
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // namespace Arcane

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#endif
