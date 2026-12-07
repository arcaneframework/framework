// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------

#pragma once

#include <arccore/collections/Array2.h>

#include <alien/kernels/sycl/data/SYCLSendRecvOp.h>
/*---------------------------------------------------------------------------*/

namespace Alien::SYCLInternal
{

/*---------------------------------------------------------------------------*/

template <typename ValueT>
SYCLBEllPackMatrixMultT<ValueT>::SYCLBEllPackMatrixMultT(const MatrixType& matrix)
: m_matrix_impl(matrix)
{}

/*---------------------------------------------------------------------------*/

template <typename ValueT>
void SYCLBEllPackMatrixMultT<ValueT>::mult(const VectorType& x, VectorType& y) const
{
  if (m_matrix_impl.m_is_parallel)
    _parallelMult(x, y);
  else
    _seqMult(x, y);
}

template <typename ValueT>
void SYCLBEllPackMatrixMultT<ValueT>::addLMult(Real alpha, const VectorType& x, VectorType& y) const
{
#ifdef ALIEN_USE_PERF_TIMER
  typename MatrixType::SentryType sentry(m_matrix_impl.timer(), "SYCL-AddLMult");
#endif

  if (m_matrix_impl.m_is_parallel)
    lowerUpperSynchronize(x,const_cast<VectorType&>(x)) ;

  m_matrix_impl.addLMult(alpha, x, y);

  if (m_matrix_impl.m_is_parallel)
    m_matrix_impl.endDistLMult(alpha, x, y) ;
}

template <typename ValueT>
void SYCLBEllPackMatrixMultT<ValueT>::addUMult(Real alpha, const VectorType& x, VectorType& y) const
{
#ifdef ALIEN_USE_PERF_TIMER
  typename MatrixType::SentryType sentry(m_matrix_impl.timer(), "SYCL-AddUMult");
#endif

  if (m_matrix_impl.m_is_parallel)
    upperLowerSynchronize(x,const_cast<VectorType&>(x)) ;

  m_matrix_impl.addUMult(alpha, x, y);

  if (m_matrix_impl.m_is_parallel)
    m_matrix_impl.endDistUMult(alpha, x, y) ;
}

template <typename ValueT>
void SYCLBEllPackMatrixMultT<ValueT>::mult(const UniqueArray<Real>& x, UniqueArray<Real>& y) const
{
#ifdef ALIEN_USE_PERF_TIMER
  typename MatrixType::SentryType sentry(m_matrix_impl.timer(), "SYCL-SPMV");
#endif
  if (m_matrix_impl.m_is_parallel)
    _parallelMult(x, y);
  else
    _seqMult(x, y);
}

/*---------------------------------------------------------------------------*/

template <typename ValueT>
void SYCLBEllPackMatrixMultT<ValueT>::_parallelMult(
const VectorType& x_impl, VectorType& y_impl) const
{
  //Alien::alien_debug([&] {Alien::cout() << "SYCL PARALLEL MULT : "<<m_matrix_impl.getGhostSize();});
  //Universe().traceMng()->flush() ;
  int block_size = m_matrix_impl.blockSize() ;

  SYCLSendRecvOp<ValueT> op(x_impl.internal()->values(),
                            m_matrix_impl.m_matrix_dist_info.m_send_info,
                            m_matrix_impl.internal()->getSendIds(),
                            m_matrix_impl.m_send_policy,
                            x_impl.internal()->ghostValues(m_matrix_impl.getGhostSize()*block_size),
                            m_matrix_impl.m_matrix_dist_info.m_recv_info,
                            m_matrix_impl.internal()->getRecvIds(),
                            m_matrix_impl.m_recv_policy,
                            m_matrix_impl.m_parallel_mng,
                            m_matrix_impl.m_trace,
                            block_size);

  op.start();

  m_matrix_impl.mult(x_impl, y_impl);

  op.end();

  m_matrix_impl.endDistMult(x_impl, y_impl);

  //Alien::alien_debug([&] {Alien::cout() << "End SYCL PARALLEL MULT";});
  //Universe().traceMng()->flush() ;
}

template <typename ValueT>
void SYCLBEllPackMatrixMultT<ValueT>::_parallelMult(
[[maybe_unused]] const UniqueArray<Real>& x_impl, [[maybe_unused]] UniqueArray<Real>& y_impl) const
{
#ifdef ENABLE_MPI_SYCL
  Real* y_ptr = dataPtr(y_impl);
  Real* x_ptr = (Real*)dataPtr(x_impl);
  ConstArrayView<Real> matrix = m_matrix_impl.m_matrix.getValues();
  ConstArrayView<Integer> cols = m_matrix_impl.getDistStructInfo().m_cols;
  ConstArrayView<Integer> row_offset =
  m_matrix_impl.m_matrix.getProfile().getRowOffset();
  SendRecvOp<Real> op(x_ptr, m_matrix_impl.m_matrix_dist_info.m_send_info,
                      m_matrix_impl.m_send_policy, x_ptr, m_matrix_impl.m_matrix_dist_info.m_recv_info,
                      m_matrix_impl.m_recv_policy, m_matrix_impl.m_parallel_mng, m_matrix_impl.m_trace);
  op.start();
#endif

  //m_matrix_impl.mult(x_impl,y_impl) ;

#ifdef ENABLE_MPI_SYCL
  op.end();

  Integer interface_nrow = m_matrix_impl.m_matrix_dist_info.m_interface_nrow;
  ConstArrayView<Integer> row_ids = m_matrix_impl.m_matrix_dist_info.m_interface_rows;
  for (Integer i = 0; i < interface_nrow; ++i) {
    Integer irow = row_ids[i];
    Integer off = row_offset[irow] + local_row_size[irow];
    Integer off2 = row_offset[irow + 1];
    Real tmpy = 0.;
    for (Integer j = off; j < off2; ++j) {
      tmpy += matrix[j] * x_ptr[cols[j]];
    }
    y_ptr[irow] += tmpy;
  }
#endif
}
/*---------------------------------------------------------------------------*/

template <typename ValueT>
void SYCLBEllPackMatrixMultT<ValueT>::_seqMult(const VectorType& x_impl, VectorType& y_impl) const
{
  m_matrix_impl.mult(x_impl, y_impl);
}

template <typename ValueT>
void SYCLBEllPackMatrixMultT<ValueT>::_seqMult([[maybe_unused]] const UniqueArray<Real>& x_impl,
                                               [[maybe_unused]] UniqueArray<Real>& y_impl) const
{
}

template <typename ValueT>
void SYCLBEllPackMatrixMultT<ValueT>::lowerRecv(const VectorType& x_impl, VectorType& y_impl) const
{
  int block_size = m_matrix_impl.blockSize() ;
  //alien_info([&]{cout()<<"BEGIN lowerUpperSynchronize "<<block_size;}) ;

  SYCLSendRecvOp<ValueT> op(x_impl.internal()->values(),
                            m_matrix_impl.m_matrix_dist_info.m_send_info,
                            m_matrix_impl.internal()->getSendIds(),
                            m_matrix_impl.m_send_policy,
                            y_impl.internal()->ghostValues(m_matrix_impl.getGhostSize()*block_size),
                            m_matrix_impl.m_matrix_dist_info.m_recv_info,
                            m_matrix_impl.internal()->getRecvIds(),
                            m_matrix_impl.m_recv_policy,
                            m_matrix_impl.m_parallel_mng,
                            m_matrix_impl.m_trace,
                            block_size);

  op.lowerRecv();
  //alien_info([&]{cout()<<"AFTER lowerUpperSynchronize "<<block_size;}) ;
}

template <typename ValueT>
void SYCLBEllPackMatrixMultT<ValueT>::upperSend(const VectorType& x_impl, VectorType& y_impl) const
{
  int block_size = m_matrix_impl.blockSize() ;
  //alien_info([&]{cout()<<"BEGIN lowerUpperSynchronize "<<block_size;}) ;

  SYCLSendRecvOp<ValueT> op(x_impl.internal()->values(),
                            m_matrix_impl.m_matrix_dist_info.m_send_info,
                            m_matrix_impl.internal()->getSendIds(),
                            m_matrix_impl.m_send_policy,
                            y_impl.internal()->ghostValues(m_matrix_impl.getGhostSize()*block_size),
                            m_matrix_impl.m_matrix_dist_info.m_recv_info,
                            m_matrix_impl.internal()->getRecvIds(),
                            m_matrix_impl.m_recv_policy,
                            m_matrix_impl.m_parallel_mng,
                            m_matrix_impl.m_trace,
                            block_size);

  op.upperSend();
  //alien_info([&]{cout()<<"AFTER lowerUpperSynchronize "<<block_size;}) ;
}

template <typename ValueT>
void SYCLBEllPackMatrixMultT<ValueT>::lowerUpperSynchronize(const VectorType& x_impl, VectorType& y_impl) const
{
  int block_size = m_matrix_impl.blockSize() ;
  //alien_info([&]{cout()<<"BEGIN lowerUpperSynchronize "<<block_size;}) ;

  SYCLSendRecvOp<ValueT> op(x_impl.internal()->values(),
                            m_matrix_impl.m_matrix_dist_info.m_send_info,
                            m_matrix_impl.internal()->getSendIds(),
                            m_matrix_impl.m_send_policy,
                            y_impl.internal()->ghostValues(m_matrix_impl.getGhostSize()*block_size),
                            m_matrix_impl.m_matrix_dist_info.m_recv_info,
                            m_matrix_impl.internal()->getRecvIds(),
                            m_matrix_impl.m_recv_policy,
                            m_matrix_impl.m_parallel_mng,
                            m_matrix_impl.m_trace,
                            block_size);

  op.lowerRecv();
  op.upperSend();
  //alien_info([&]{cout()<<"AFTER lowerUpperSynchronize "<<block_size;}) ;
}


template <typename ValueT>
void SYCLBEllPackMatrixMultT<ValueT>::upperRecv(const VectorType& x_impl, VectorType& y_impl) const
{
  int block_size = m_matrix_impl.blockSize() ;
  //alien_debug([&]{cout()<<"BEGIN upperLowerSynchronize "<<block_size;}) ;

  SYCLSendRecvOp<ValueT> op(x_impl.internal()->values(),
                            m_matrix_impl.m_matrix_dist_info.m_send_info,
                            m_matrix_impl.internal()->getSendIds(),
                            m_matrix_impl.m_send_policy,
                            y_impl.internal()->ghostValues(m_matrix_impl.getGhostSize()*block_size),
                            m_matrix_impl.m_matrix_dist_info.m_recv_info,
                            m_matrix_impl.internal()->getRecvIds(),
                            m_matrix_impl.m_recv_policy,
                            m_matrix_impl.m_parallel_mng,
                            m_matrix_impl.m_trace,
                            block_size);

  op.upperRecv();
  //alien_debug([&]{cout()<<"END upperLowerSynchronize "<<block_size;}) ;
}

template <typename ValueT>
void SYCLBEllPackMatrixMultT<ValueT>::lowerSend(const VectorType& x_impl, VectorType& y_impl) const
{
  int block_size = m_matrix_impl.blockSize() ;
  //alien_debug([&]{cout()<<"BEGIN upperLowerSynchronize "<<block_size;}) ;

  SYCLSendRecvOp<ValueT> op(x_impl.internal()->values(),
                            m_matrix_impl.m_matrix_dist_info.m_send_info,
                            m_matrix_impl.internal()->getSendIds(),
                            m_matrix_impl.m_send_policy,
                            y_impl.internal()->ghostValues(m_matrix_impl.getGhostSize()*block_size),
                            m_matrix_impl.m_matrix_dist_info.m_recv_info,
                            m_matrix_impl.internal()->getRecvIds(),
                            m_matrix_impl.m_recv_policy,
                            m_matrix_impl.m_parallel_mng,
                            m_matrix_impl.m_trace,
                            block_size);

  op.lowerSend();
  //alien_debug([&]{cout()<<"END upperLowerSynchronize "<<block_size;}) ;
}

template <typename ValueT>
void SYCLBEllPackMatrixMultT<ValueT>::upperLowerSynchronize(const VectorType& x_impl, VectorType& y_impl) const
{
  int block_size = m_matrix_impl.blockSize() ;
  //alien_debug([&]{cout()<<"BEGIN upperLowerSynchronize "<<block_size;}) ;

  SYCLSendRecvOp<ValueT> op(x_impl.internal()->values(),
                            m_matrix_impl.m_matrix_dist_info.m_send_info,
                            m_matrix_impl.internal()->getSendIds(),
                            m_matrix_impl.m_send_policy,
                            y_impl.internal()->ghostValues(m_matrix_impl.getGhostSize()*block_size),
                            m_matrix_impl.m_matrix_dist_info.m_recv_info,
                            m_matrix_impl.internal()->getRecvIds(),
                            m_matrix_impl.m_recv_policy,
                            m_matrix_impl.m_parallel_mng,
                            m_matrix_impl.m_trace,
                            block_size);

  op.upperRecv();
  op.lowerSend();
  //alien_debug([&]{cout()<<"END upperLowerSynchronize "<<block_size;}) ;
}


/*---------------------------------------------------------------------------*/
template <typename ValueT>
void SYCLBEllPackMatrixMultT<ValueT>::multDiag(VectorType const& y, VectorType& z) const
{
  m_matrix_impl.multDiag(y,z);
}

template <typename ValueT>
void SYCLBEllPackMatrixMultT<ValueT>::multDiag(VectorType& y) const
{
  m_matrix_impl.multDiag(y);
}

template <typename ValueT>
void SYCLBEllPackMatrixMultT<ValueT>::computeDiag(VectorType& y) const
{
  m_matrix_impl.computeDiag(y);
}

template <typename ValueT>
void SYCLBEllPackMatrixMultT<ValueT>::multInvDiag(VectorType& y) const
{
  m_matrix_impl.multInvDiag(y);
}

template <typename ValueT>
void SYCLBEllPackMatrixMultT<ValueT>::computeInvDiag(VectorType& y) const
{
  m_matrix_impl.computeInvDiag(y);
}

/*---------------------------------------------------------------------------*/

/*---------------------------------------------------------------------------*/

} // namespace Alien::SYCLInternal

/*---------------------------------------------------------------------------*/
