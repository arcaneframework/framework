// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2027 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* TestSolverCuda.cc                                           (C) 2000-2027 */
/*                                                                           */
/* Unit tests for the CUDA backend.                                          */
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

// NOTE: This file is only valid when Arccore is compiled with CUDA support.

#include <gtest/gtest.h>

#include "arccore/base/ArccoreGlobal.h"

#include "arccore/alina/CudaBackend.h"
#include "arccore/accelerator/internal/Initializer.h"

#include "TestSolverCommon.h"

#include <cusparse_v2.h>

void _doTestSolverCuda(bool use_accelerator, Int32 max_allowed_thread)
{
  Accelerator::Initializer x(use_accelerator, max_allowed_thread);
  Alina::AlinaContext context;

  Alina::backend::cuda<double>::params bprm;
  cusparseCreate(&bprm.cusparse_handle);

  test_backend< Alina::backend::cuda<double> >(context, false, 0, bprm);

  cusparseDestroy(bprm.cusparse_handle);
}

ARCCORE_ALINA_TEST_DO_TEST_ACCELERATOR(alina_test_solvers, test_cuda_backend, _doTestSolverCuda);
