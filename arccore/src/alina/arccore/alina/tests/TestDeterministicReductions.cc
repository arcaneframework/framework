// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2027 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* TestDeterministicReductions.cc                              (C) 2000-2027 */
/*                                                                           */
/* Tests for ARCCORE_ALINA_DETERMINISTIC_REDUCTIONS macro.                   */
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/
/*
 * This file is based on the work on AMGCL library (version march 2026)
 * which can be found at https://github.com/ddemidov/amgcl.
 *
 * Copyright (c) 2012-2022 Denis Demidov <dennis.demidov@gmail.com>
 * SPDX-License-Identifier: MIT
 */
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include <gtest/gtest.h>

#include "arccore/alina/BuiltinBackend.h"
#include "arccore/alina/CSRMatrixOperations.h"
#include "arccore/alina/SparseMatrixMatrixProduct.h"
#include "arccore/alina/NumaVector.h"
#include "arccore/alina/PoissonProblemGenerator.h"

#include <vector>
#include <cmath>
#include <cstring>

using namespace Arcane;
using namespace Arcane::Alina;

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#ifndef ARCCORE_ALINA_DETERMINISTIC_REDUCTIONS
#error "This test must be compiled with ARCCORE_ALINA_DETERMINISTIC_REDUCTIONS defined"
#endif

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace
{

// Reference sequential inner product with Kahan compensation.
template <typename V>
double sequential_inner_product(const V& x, const V& y)
{
  const size_t n = x.size();
  double s = 0.0;
  double c = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double d = static_cast<double>(x[i] * y[i]) - c;
    double t = s + d;
    c = (t - s) - d;
    s = t;
  }
  return s;
}

// Fill a vector with deterministic pseudo-random values.
void fill_vector(numa_vector<double>& v, double seed)
{
  const size_t n = v.size();
  for (size_t i = 0; i < n; ++i) {
    // Simple deterministic pseudo-random generator.
    double val = std::sin(seed + static_cast<double>(i) * 0.1) * std::cos(seed * 0.5 + static_cast<double>(i) * 0.07);
    v[i] = val;
  }
}

} // namespace

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

// Test that inner_product gives bit-identical results to a plain sequential sum
// for sizes below, at, and above the block size (4096).
TEST(alina_test_deterministic_reductions, inner_product_matches_sequential)
{
  // Test sizes: below block size, at block size, above block size.
  const size_t sizes[] = { 100, 4096, 4097, 10000, 20000 };

  for (size_t n : sizes) {
    numa_vector<double> x(n, false);
    numa_vector<double> y(n, false);
    fill_vector(x, 1.0);
    fill_vector(y, 2.0);

    double result = backend::inner_product(x, y);
    double expected = sequential_inner_product(x, y);

    // Results must be bit-identical.
    EXPECT_EQ(std::memcmp(&result, &expected, sizeof(double)), 0)
      << "inner_product mismatch at size " << n
      << ": got " << result << ", expected " << expected;
  }
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

// Test that multiple calls to inner_product give bit-identical results.
TEST(alina_test_deterministic_reductions, inner_product_is_deterministic)
{
  const size_t n = 10000;
  numa_vector<double> x(n, false);
  numa_vector<double> y(n, false);
  fill_vector(x, 3.0);
  fill_vector(y, 4.0);

  double first = backend::inner_product(x, y);

  // Call multiple times and verify bit-identical results.
  for (int i = 0; i < 10; ++i) {
    double result = backend::inner_product(x, y);
    EXPECT_EQ(std::memcmp(&first, &result, sizeof(double)), 0)
      << "inner_product not deterministic at iteration " << i
      << ": first=" << first << ", got=" << result;
  }
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

// Test that inner_product works correctly for empty vectors.
TEST(alina_test_deterministic_reductions, inner_product_empty)
{
  numa_vector<double> x(0, false);
  numa_vector<double> y(0, false);

  double result = backend::inner_product(x, y);
  EXPECT_EQ(result, 0.0);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

// Test that inner_product works correctly for single-element vectors.
TEST(alina_test_deterministic_reductions, inner_product_single_element)
{
  numa_vector<double> x(1, false);
  numa_vector<double> y(1, false);
  x[0] = 3.0;
  y[0] = 7.0;

  double result = backend::inner_product(x, y);
  EXPECT_EQ(result, 21.0);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

// Test that product() gives bit-identical results to direct spgemm_saad call.
// When ARCCORE_ALINA_DETERMINISTIC_REDUCTIONS is defined, product() must
// always use spgemm_saad regardless of thread count.
TEST(alina_test_deterministic_reductions, product_uses_saad)
{
  // Generate a small Poisson matrix for testing.
  std::vector<double> val;
  std::vector<int> col;
  std::vector<int> ptr;
  std::vector<double> rhs;

  const int n = 5; // 5x5x5 = 125 rows
  int nb_row = PoissonProblemGenerator::createSequentialMatrix(n, val, col, ptr, rhs);

  // Build CSRMatrix A from the generated data.
  CSRMatrix<double, int, int> A;
  A.set_size(nb_row, nb_row);
  for (int i = 0; i <= nb_row; ++i)
    A.ptr[i] = ptr[i];
  A.set_nonzeros(val.size());
  for (size_t i = 0; i < val.size(); ++i) {
    A.col[i] = col[i];
    A.val[i] = val[i];
  }

  // Compute C1 = product(A, A) using the public API.
  auto C1 = product(A, A, true);

  // Compute C2 = spgemm_saad(A, A) directly.
  CSRMatrix<double, int, int> C2;
  spgemm_saad(A, A, C2, true);

  // Results must be bit-identical.
  ASSERT_EQ(C1->nbRow(), C2.nbRow());
  ASSERT_EQ(C1->ncols, C2.ncols);
  ASSERT_EQ(C1->nbNonZero(), C2.nbNonZero());

  for (size_t i = 0; i <= C1->nbRow(); ++i) {
    EXPECT_EQ(C1->ptr[i], C2.ptr[i]) << "ptr mismatch at row " << i;
  }

  for (size_t i = 0; i < C1->nbNonZero(); ++i) {
    EXPECT_EQ(C1->col[i], C2.col[i]) << "col mismatch at index " << i;
    EXPECT_EQ(std::memcmp(&C1->val[i], &C2.val[i], sizeof(double)), 0)
      << "val mismatch at index " << i
      << ": got " << C1->val[i] << ", expected " << C2.val[i];
  }
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

// Test that product() is deterministic across multiple calls.
TEST(alina_test_deterministic_reductions, product_is_deterministic)
{
  std::vector<double> val;
  std::vector<int> col;
  std::vector<int> ptr;
  std::vector<double> rhs;

  const int n = 4; // 4x4x4 = 64 rows
  int nb_row = PoissonProblemGenerator::createSequentialMatrix(n, val, col, ptr, rhs);

  CSRMatrix<double, int, int> A;
  A.set_size(nb_row, nb_row);
  for (int i = 0; i <= nb_row; ++i)
    A.ptr[i] = ptr[i];
  A.set_nonzeros(val.size());
  for (size_t i = 0; i < val.size(); ++i) {
    A.col[i] = col[i];
    A.val[i] = val[i];
  }

  auto C_first = product(A, A, true);

  for (int iter = 0; iter < 5; ++iter) {
    auto C = product(A, A, true);

    ASSERT_EQ(C->nbRow(), C_first->nbRow());
    ASSERT_EQ(C->nbNonZero(), C_first->nbNonZero());

    for (size_t i = 0; i < C->nbNonZero(); ++i) {
      EXPECT_EQ(C->col[i], C_first->col[i]);
      EXPECT_EQ(std::memcmp(&C->val[i], &C_first->val[i], sizeof(double)), 0)
        << "product not deterministic at iter " << iter << ", index " << i;
    }
  }
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/
