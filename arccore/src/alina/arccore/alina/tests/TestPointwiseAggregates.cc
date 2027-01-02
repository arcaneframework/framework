// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2027 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* TestPointwiseAggregates.cc                                  (C) 2000-2027 */
/*                                                                           */
/* Tests for pointwise_matrix() and pointwise_aggregates with block structure.*/
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include <gtest/gtest.h>

#include "arccore/alina/CSRMatrix.h"
#include "arccore/alina/CSRMatrixOperations.h"
#include "arccore/alina/Coarsening.h"
#include "arccore/alina/PoissonProblemGenerator.h"

#include <vector>
#include <cmath>

using namespace Arcane;
using namespace Arcane::Alina;

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace
{

// Build a CSRMatrix from raw arrays.
template <typename V, typename C, typename P>
std::shared_ptr<CSRMatrix<V, C, P>> make_matrix(size_t nrows, size_t ncols,
                                                const std::vector<P>& ptr,
                                                const std::vector<C>& col,
                                                const std::vector<V>& val)
{
  auto A = std::make_shared<CSRMatrix<V, C, P>>();
  A->set_size(nrows, ncols);
  for (size_t i = 0; i <= nrows; ++i)
    A->ptr[i] = ptr[i];
  A->set_nonzeros(val.size());
  for (size_t i = 0; i < val.size(); ++i) {
    A->col[i] = col[i];
    A->val[i] = val[i];
  }
  return A;
}

// Create a block-diagonal matrix from a scalar matrix:
// each scalar entry becomes a block_size x block_size diagonal block.
// The copies are decoupled, so the block problem should behave like the scalar one.
struct BlockProblem
{
  Int32 n; // scalar problem size
  Int32 block_size;
  std::vector<ptrdiff_t> ptr, col, bptr, bcol;
  std::vector<double> val, rhs, bval, brhs;

  BlockProblem(Int32 m, Int32 bs)
  : block_size(bs)
  {
    // scalar problem size
    n = PoissonProblemGenerator::createSequentialMatrix(m, val, col, ptr, rhs);

    bptr.push_back(0);
    for (Int32 i = 0; i < n; ++i) {
      for (Int32 k = 0; k < block_size; ++k) {
        for (ptrdiff_t j = ptr[i]; j < ptr[i + 1]; ++j) {
          bcol.push_back(col[j] * block_size + k);
          bval.push_back(val[j]);
        }
        bptr.push_back(static_cast<ptrdiff_t>(bcol.size()));
        brhs.push_back(rhs[i]);
      }
    }
  }
};

} // namespace

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

// Test pointwise_matrix() with a known small matrix.
// Two by two blocks:
//    4  0 |  0  0 |  5  0
//    0  4 |  1 -2 |  0  0
//   ------+-------+------
//    0  0 |  4  0 |  0  0
//    0  0 |  0  4 | -3  1
//   ------+-------+------
//    0  0 |  0  0 |  4  0
//    0  0 |  0  0 |  0  4
TEST(alina_test_pointwise_aggregates, pointwise_matrix_known_result)
{
  std::vector<ptrdiff_t> ptr = { 0, 2, 5, 6, 9, 10, 11 };
  std::vector<ptrdiff_t> col = { 0, 4, 1, 2, 3, 2, 3, 4, 5, 4, 5 };
  std::vector<double> val = { 4, 5, 4, 1, -2, 4, 4, -3, 1, 4, 4 };

  auto A = make_matrix<double, ptrdiff_t, ptrdiff_t>(6, 6, ptr, col, val);

  auto Ap = pointwise_matrix(*A, 2);

  // Expected pointwise matrix (3x3 blocks):
  //   4  2  5
  //   0  4  3
  //   0  0  4
  std::vector<ptrdiff_t> expected_ptr = { 0, 3, 5, 6 };
  std::vector<ptrdiff_t> expected_col = { 0, 1, 2, 1, 2, 2 };
  std::vector<double> expected_val = { 4, 2, 5, 4, 3, 4 };

  ASSERT_EQ(Ap->nbRow(), 3u);
  ASSERT_EQ(Ap->ncols, 3u);
  ASSERT_EQ(Ap->nbNonZero(), expected_col.size());

  for (size_t i = 0; i <= 3; ++i)
    EXPECT_EQ(Ap->ptr[i], expected_ptr[i]) << "ptr mismatch at row " << i;

  for (size_t i = 0; i < expected_col.size(); ++i) {
    EXPECT_EQ(Ap->col[i], expected_col[i]) << "col mismatch at index " << i;
    EXPECT_DOUBLE_EQ(Ap->val[i], expected_val[i]) << "val mismatch at index " << i;
  }
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

// Test that pointwise_aggregates produces correct strong connections
// for block matrices. A block-diagonal matrix made of decoupled copies
// of a scalar problem should have the same aggregation structure as the
// scalar problem (scaled by block_size).
TEST(alina_test_pointwise_aggregates, strong_connections_block_vs_scalar)
{
  for (Int32 block_size = 2; block_size < 5; ++block_size) {
    BlockProblem p(8, block_size);

    // Scalar problem aggregates.
    auto A_scalar = make_matrix<double, ptrdiff_t, ptrdiff_t>(
    p.n, p.n, p.ptr, p.col, p.val);

    plain_aggregates::params prm_scalar;
    plain_aggregates aggr_scalar(*A_scalar, prm_scalar);

    // Block problem aggregates.
    auto A_block = make_matrix<double, ptrdiff_t, ptrdiff_t>(
    p.n * block_size, p.n * block_size, p.bptr, p.bcol, p.bval);

    pointwise_aggregates::params prm_block;
    prm_block.block_size = block_size;
    pointwise_aggregates aggr_block(*A_block, prm_block, 1);

    // The block problem should have block_size times more aggregates.
    EXPECT_EQ(aggr_block.count, aggr_scalar.count * static_cast<size_t>(block_size))
      << "aggregate count mismatch for block_size=" << block_size;

    // Check that each block row gets the correct aggregate id and
    // strong connections match the scalar problem.
    size_t wrong_id = 0;
    size_t wrong_connection = 0;

    for (Int32 i = 0, ib = 0; i < p.n; ++i) {
      for (Int32 k = 0; k < block_size; ++k, ++ib) {
        // Aggregate id should be scalar_id * block_size + k.
        if (aggr_block.id[ib] != aggr_scalar.id[i] * block_size + k)
          ++wrong_id;

        // Strong connections should match the scalar problem.
        for (ptrdiff_t j = p.ptr[i], jb = p.bptr[ib]; j < p.ptr[i + 1]; ++j, ++jb) {
          if (aggr_block.strong_connection[jb] != aggr_scalar.strong_connection[j])
            ++wrong_connection;
        }
      }
    }

    EXPECT_EQ(wrong_id, 0u) << "wrong aggregate ids for block_size=" << block_size;
    EXPECT_EQ(wrong_connection, 0u) << "wrong strong connections for block_size=" << block_size;
  }
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

// Test that pointwise_matrix() produces consistent results for
// block-diagonal matrices made of decoupled scalar copies.
TEST(alina_test_pointwise_aggregates, pointwise_matrix_block_diagonal)
{
  for (Int32 block_size = 2; block_size < 5; ++block_size) {
    BlockProblem p(6, block_size);

    // Scalar pointwise matrix (block_size=1 is identity).
    auto A_scalar = make_matrix<double, ptrdiff_t, ptrdiff_t>(p.n, p.n, p.ptr, p.col, p.val);
    auto Ap_scalar = pointwise_matrix(*A_scalar, 1);

    // Block pointwise matrix.
    auto A_block = make_matrix<double, ptrdiff_t, ptrdiff_t>(p.n * block_size, p.n * block_size, p.bptr, p.bcol, p.bval);
    auto Ap_block = pointwise_matrix(*A_block, block_size);

    // The block pointwise matrix should have the same structure as the
    // scalar one (same number of rows/cols/nnz, same values).
    ASSERT_EQ(Ap_block->nbRow(), Ap_scalar->nbRow()) << "nbRow mismatch for block_size=" << block_size;
    ASSERT_EQ(Ap_block->ncols, Ap_scalar->ncols) << "ncols mismatch for block_size=" << block_size;
    ASSERT_EQ(Ap_block->nbNonZero(), Ap_scalar->nbNonZero()) << "nnz mismatch for block_size=" << block_size;

    for (size_t i = 0; i <= Ap_scalar->nbRow(); ++i)
      EXPECT_EQ(Ap_block->ptr[i], Ap_scalar->ptr[i]) << "ptr mismatch at row " << i << " for block_size=" << block_size;

    for (size_t i = 0; i < Ap_scalar->nbNonZero(); ++i) {
      EXPECT_EQ(Ap_block->col[i], Ap_scalar->col[i]) << "col mismatch at index " << i << " for block_size=" << block_size;
      EXPECT_DOUBLE_EQ(Ap_block->val[i], Ap_scalar->val[i]) << "val mismatch at index " << i << " for block_size=" << block_size;
    }
  }
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/
