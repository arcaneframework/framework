﻿﻿﻿﻿// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------


#pragma once

#include <alien/kernels/sycl/SYCLPrecomp.h>

#ifdef USE_SYCL2020
#include <sycl/sycl.hpp>
#else
#include <CL/sycl.hpp>
#endif

#include <alien/kernels/sycl/data/SYCLSendRecvOp.h>
#include <alien/kernels/sycl/data/SYCLLUSendRecvOp.h>

#include <alien/kernels/sycl/data/BEllPackStructInfo.h>

/*---------------------------------------------------------------------------*/

namespace Alien::SYCLInternal
{

#ifndef USE_SYCL2020
  using namespace cl ;
#endif

template <int EllPackSize, typename IndexT>
struct ALIEN_EXPORT StructInfoInternal
{
  // clang-format off
  static constexpr int ellpack_size = EllPackSize ;
  using index_type              = IndexT;
  using IndexType               = IndexT;
  using index_buffer_type       = sycl::buffer<index_type, 1>;
  using IndexBufferType         = sycl::buffer<index_type, 1>;
  using MaskBufferType          = sycl::buffer<uint8_t, 1>;
  // clang-format on

  StructInfoInternal(std::size_t nrows,
                     std::size_t nnz,
                     std::size_t block_nrows,
                     std::size_t block_nnz,
                     int const* h_kcol,
                     int const* h_cols,
                     int const* h_block_row_offset,
                     int const* h_local_row_size);

  StructInfoInternal(std::size_t nrows,
                     std::size_t nnz,
                     std::size_t block_nrows,
                     std::size_t block_nnz,
                     IndexBufferType& kcol,
                     IndexBufferType& cols,
                     IndexBufferType& bkcol);

  IndexBufferType& getBlockRowOffset() const { return m_block_row_offset; }

  IndexBufferType& getBlockCols() const { return m_block_cols; }

  IndexBufferType& getKCol() const { return m_kcol; }

  int const* kcol() const
  {
    return m_h_kcol.data();
  }

  int const* cols() const
  {
    return m_h_cols.data();
  }

  int const* dcol() const
  {
    getUpperDiagOffset();
    return m_h_dcol.data();
  }

  static std::size_t computeBlockRowOffset( std::vector<int>& block_row_offset,
                                            std::size_t nrows,
                                            std::size_t block_nrows,
                                            IndexBufferType& kcol);

  static std::size_t computeBlockRowOffset( IndexBufferType& block_row_offset,
                                            std::size_t nrows,
                                            std::size_t block_nrows,
                                            IndexBufferType& kcol);

  void getUpperDiagOffset() const;
  void computeLowerUpperMask() const;

  MaskBufferType& getLowerMask() const;
  MaskBufferType& getUpperMask() const;

  // clang-format off
  std::size_t m_nrows       = 0 ;
  std::size_t m_nnz         = 0 ;
  std::size_t m_block_nrows = 0 ;
  std::size_t m_block_nnz   = 0 ;

  std::vector<index_type> m_h_kcol ;
  std::vector<index_type> m_h_cols ;
  std::vector<index_type> m_h_block_cols ;

  mutable IndexBufferType                   m_block_row_offset ;
  mutable IndexBufferType                   m_block_cols ;
  mutable IndexBufferType                   m_kcol ;

  mutable bool                              m_lower_upper_mask_ready = false ;
  mutable std::vector<index_type>           m_h_dcol ;
  mutable std::unique_ptr<MaskBufferType>   m_lower_mask ;
  mutable std::unique_ptr<MaskBufferType>   m_upper_mask ;
  // clang-format on
};

/*---------------------------------------------------------------------------*/
template <int N> class MultNKernel;
template <int N> class AddUMultNKernel;
template <int N> class AddLMultNKernel;
template <int N> class AddExtMultNKernel;

template <int Nmin, typename F, int... Is>
bool dispatchN(int n, F&& f, std::integer_sequence<int, Is...>)
{
    return ((n == Nmin + Is
                 ? (f(std::integral_constant<int, Nmin + Is>{}), true)
                 : false) || ...);
}

template <int Nmin, int Nmax, typename F>
bool dispatchN(int n, F&& f)
{
    static_assert(Nmax >= Nmin, "plage invalide");
    return dispatchN<Nmin>(n, std::forward<F>(f),
                           std::make_integer_sequence<int, Nmax - Nmin + 1>{});
}

template <typename ValueT, int EllPackSize>
class MatrixInternal
{
 public:
  // clang-format off
  using ThisType = MatrixInternal<ValueT,EllPackSize>;

  static constexpr int ellpack_size = EllPackSize ;

  using ValueType           = ValueT;
  using value_type          = ValueT;

  using ProfileType         = BEllPackStructInfo<EllPackSize,int>;
  using InternalProfileType = typename ProfileType::InternalType;
  using IndexType           = typename InternalProfileType::IndexType;
  using IndexBufferType     = typename InternalProfileType::IndexBufferType;
  using IndexBufferPtrType  = std::unique_ptr<IndexBufferType>;

  using value_buffer_type   = sycl::buffer<value_type, 1>;
  using ValueBufferType     = sycl::buffer<value_type, 1>;
  using ValueBufferPtrType  = std::unique_ptr<ValueBufferType>;

  using QueueType           = sycl::queue;
  // clang-format onMultNKernel

  template<int N>
  struct TileT
  {
    static constexpr int NxN = N*N ;
    inline std::size_t ijk(std::size_t k, int i, int j) const
    {
      return (k*NxN + i*N + j)*ellpack_size;
    }

    inline std::size_t ij(std::size_t local_id,int i, int j) const
    {
      return local_id*NxN+ i*N + j;
    }
  };

  struct Tile
  {
    static const int ellpack_size = EllPackSize ;
    int m_N = 0 ;
    int m_NxN = 0 ;

    Tile(int N)
    : m_N(N)
    , m_NxN(N*N)
    {}

    inline std::size_t _ijk(std::size_t k, int i, int j) const
    {
      return (k*m_NxN + i*m_N + j)*ellpack_size;
    }

    inline std::size_t _ij(std::size_t local_id,int i, int j) const
    {
      return local_id*m_NxN+ i*m_N + j;
    }

    template<typename MatrixValueAccessorT,
             typename MatrixColAccessorT,
             typename VectorAccessorT>
    ValueType mult(int ieq,
                std::size_t local_id,
                std::size_t k,
                MatrixColAccessorT& cols,
                MatrixValueAccessorT& matrix,
                VectorAccessorT& x) const
    {
      ValueType value = 0. ;
      auto x_offset = cols[k*ellpack_size+local_id]*m_N ;
      if(x_offset>=0)
      {
        for(int j=0;j<m_N;++j)
        {
          auto mat_offset = _ijk(k,ieq,j)+local_id ;
          value += matrix[mat_offset]*x[x_offset+j] ;
          //printf("\n %d %d %d %d : %f += %f*%f ",ieq,j,int(k),int(mat_offset),value,matrix[mat_offset],x[x_offset+j]) ;
        }
      }
      return value ;
    }

    template<typename MatrixValueAccessorT,
             typename MatrixColAccessorT,
             typename MaskAccessorT,
             typename VectorAccessorT>
    ValueType mult(int ieq,
                   std::size_t local_id,
                   std::size_t k,
                   MatrixColAccessorT& cols,
                   MaskAccessorT& mask,
                   MatrixValueAccessorT& matrix,
                   VectorAccessorT& x) const
    {
      ValueType value = 0. ;
      auto x_offset = cols[k*ellpack_size+local_id]*m_N ;
      auto ma = mask[k*ellpack_size+local_id] ;
      if(x_offset>=0 && ma==1)
      {
        for(int j=0;j<m_N;++j)
        {
          auto mat_offset = _ijk(k,ieq,j)+local_id ;
          value += matrix[mat_offset]*x[x_offset+j] ;
          //printf("\n %d %d %d %d : %f += %f*%f ",ieq,j,int(k),int(mat_offset),value,matrix[mat_offset],x[x_offset+j]) ;
        }
      }
      return value ;
    }
  };

  template<typename MatrixAccT,
           typename VectorAccT,
           typename LUAccT>
  struct LU
  {
    static constexpr int ellpack_size = EllPackSize ;
    int                  m_N          = 0 ;
    int                  m_NxN        = 0 ;
    MatrixAccT           m_matrix;

    LU(int N, MatrixAccT& matrix)
    : m_N(N)
    , m_NxN(N*N)
    , m_matrix(matrix)
    {}

     inline std::size_t _ijk(std::size_t k, int i, int j) const
     {
       return (k*m_NxN + i*m_N + j)*ellpack_size;
     }

     inline std::size_t _ij(std::size_t local_id,int i, int j) const
     {
       return local_id*m_NxN+ i*m_N + j;
     }

     void factorize([[maybe_unused]] std::size_t global_id,
                    std::size_t local_id,
                    std::size_t block_id,
                    std::size_t kcol,
                    LUAccT      m_LU) const
    {
      // Copy Diag Matrix in A
      for(int i=0;i<m_N;++i)
        for(int j=0;j<m_N;++j)
          m_LU[_ijk(block_id,i,j)+local_id] = m_matrix[_ijk(kcol,i,j)+local_id] ;

      //Factorize A = LU
      for (int k = 0; k < m_N; ++k)
      {
        //assert(m_LU[_ijk(block_id,k,k)+local_id] != 0);
        m_LU[_ijk(block_id,k,k)+local_id] = 1 / m_LU[_ijk(block_id,k,k)+local_id];
        for (int i = k + 1; i < m_N; ++i) {
          m_LU[_ijk(block_id,i,k)+local_id] *= m_LU[_ijk(block_id,k,k)+local_id];
        }
        for (int i = k + 1; i < m_N; ++i) {
          for (int j = k + 1; j < m_N; ++j) {
            m_LU[_ijk(block_id,i,j)+local_id] -= m_LU[_ijk(block_id,i,k)+local_id] * m_LU[_ijk(block_id,k,j)+local_id];
          }
        }
      }
    }

    void inverse(std::size_t global_id,
                 std::size_t local_id,
                 std::size_t block_id,
                 LUAccT      m_LU,
                 VectorAccT  m_y) const
    {
      // SET Y to Id
      for(int i=0;i<m_N;++i)
        for(int j=0;j<m_N;++j)
          m_y[_ij(global_id,i,j)] = 0. ;
      for(int i=0;i<m_N;++i)
        m_y[_ij(global_id,i,i)] = 1. ;

      // L solve
      for (int i = 1; i < m_N; ++i)
      {
        for (int j = 0; j < i; ++j)
        {
          for(int k=0;k<m_N;++k)
            m_y[_ij(global_id,i,k)] -= m_LU[_ijk(block_id,i,j)+local_id] * m_y[_ij(global_id,j,k)];
        }
      }

      // U solve
      for (int i = m_N - 1; i >= 0; --i)
      {
        for (int j = m_N - 1; j > i; --j)
        {
          for(int k=0;k<m_N;++k)
            m_y[_ij(global_id,i,k)] -= m_LU[_ijk(block_id,i,j)+local_id] * m_y[_ij(global_id,j,k)];
        }
        for(int k=0;k<m_N;++k)
          m_y[_ij(global_id,i,k)] *= m_LU[_ijk(block_id,i,i)+local_id];
      }
    }
  };

 public:
  MatrixInternal(ProfileType const* profile, int blk_size=1);

  ~MatrixInternal() {}

  bool setMatrixValues(ValueType const* values, bool only_host);
  bool setMatrixValuesFromHost();

  bool setMatrixValues(ValueBufferType& values);
  bool setMatrixValues(ValueBufferType& values,
                       ValueBufferType& ext_values);

  bool copy(std::size_t nb_blocks,
            Integer block_size,
            ValueBufferType& rhs_values,
            Integer rhs_block_size);

  bool copy(std::size_t nb_blocks,
            Integer block_size,
            ValueBufferType& rhs_values,
            Integer rhs_block_size,
            IndexBufferType& kcol,
            IndexBufferType& cols,
            IndexBufferType& p_bkcol,
            IndexBufferType& parent_lids,
            IndexBufferType& filter);

  bool copy(std::size_t nb_blocks,
            Integer block_size,
            ValueBufferType& rhs_values,
            ValueBufferType& rhs_ext_values,
            Integer rhs_block_size);

  bool copy(std::size_t nb_blocks,
            Integer block_size,
            ValueBufferType& rhs_values,
            ValueBufferType& rhs_ext_values,
            Integer rhs_block_size,
            IndexBufferType& kcol,
            IndexBufferType& cols,
            IndexBufferType& p_bkcol,
            IndexBufferType& ext_kcol,
            IndexBufferType& ext_cols,
            IndexBufferType& p_ext_bkcol,
            IndexBufferType& parent_lids,
            IndexBufferType& filter);

  bool needUpdate();
  void notifyChanges();
  void endUpdate();

  template <int N>
  void multN(ValueBufferType& x, ValueBufferType& y, QueueType& queue) const
  {
    auto device = queue.get_device();

    auto num_groups = queue.get_device().get_info<sycl::info::device::max_compute_units>();
    // getting the maximum work group size per thread
    auto max_work_group_size = queue.get_device().get_info<sycl::info::device::max_work_group_size>();
    // building the best number of global thread

    // clang-format off
    std::size_t pack_size  = ellpack_size;
    auto nrows             = m_profile->getNRows();
    auto nnz               = m_profile->getNnz();

    auto internal_profile  = m_profile->internal();
    auto& kcol             = internal_profile->getKCol();
    auto& block_row_offset = internal_profile->getBlockRowOffset();
    auto& block_cols       = internal_profile->getBlockCols();

    auto blocks_needed     = (nrows + pack_size - 1) / pack_size;
    auto blocks_target     = std::max(blocks_needed, num_groups * 4UL);
    auto total_threads     = blocks_target * pack_size;
    std::size_t wg_size    = std::min<std::size_t>(pack_size, 128);

    queue.submit(
        [&](sycl::handler& cgh)
        {
          auto access_block_row_offset = block_row_offset.template get_access<sycl::access::mode::read>(cgh);
          auto access_cols             = block_cols.template get_access<sycl::access::mode::read>(cgh);
          auto access_values           = m_values.template get_access<sycl::access::mode::read>(cgh);

          auto access_x                = x.template get_access<sycl::access::mode::read>(cgh);
          auto access_y                = y.template get_access<sycl::access::mode::discard_write>(cgh);

          auto tile = TileT<N>() ;

          //sycl::local_accessor<ValueType, 1> lds_x{pack_size*N, cgh};
          sycl::nd_range<1> r{sycl::range<1>{total_threads},sycl::range<1>{wg_size}};
          cgh.parallel_for<MultNKernel<N>>(r,
              [=](sycl::nd_item<1> item_id)
              {
                 //const std::size_t local_id  = item_id.get_local_id(0);
                 const std::size_t global_id = item_id.get_global_id(0);
                 const std::size_t stride     = item_id.get_global_range(0);

                 for (auto i = global_id; i < nrows; i += stride)
                 {
                    std::size_t block_id = i / pack_size ;
                    std::size_t local_id = i % pack_size;

                    int begin           = access_block_row_offset[block_id] ;
                    int end             = access_block_row_offset[block_id+1] ;

                    ValueType value[N];
                    #pragma unroll
                    for (int ieq = 0; ieq < N; ++ieq)
                      value[ieq] = 0;

                    for (int k = begin; k < end; ++k)
                    {
                      const int col = access_cols[k * pack_size + local_id];
                      if (col >= 0)
                      {
                        ValueType xl[N];
                        #pragma unroll
                        for (int ju = 0; ju < N; ++ju)
                          xl[ju] = access_x[col * N + ju];

                        #pragma unroll
                        for (int ieq = 0; ieq < N; ++ieq)
                        {
                          #pragma unroll
                          for (int ju = 0; ju < N; ++ju)
                            value[ieq] += access_values[tile.ijk(k, ieq, ju) + local_id] * xl[ju];
                        }
                      }
                    }

                    #pragma unroll
                    for (int ieq = 0; ieq < N; ++ieq)
                      access_y[i * N + ieq] = value[ieq];

                 }
               });
        });
  }
  void mult(ValueBufferType& x, ValueBufferType& y) const;
  void mult(ValueBufferType& x, ValueBufferType& y, QueueType& queue) const;

  template <int N>
  void addExtMultN(ValueType alpha,
                   ValueBufferType& x,
                   ValueBufferType& y,
                   QueueType& queue) const
  {
    auto device = queue.get_device();

    auto num_groups = queue.get_device().get_info<sycl::info::device::max_compute_units>();
    // getting the maximum work group size per thread
    auto max_work_group_size = queue.get_device().get_info<sycl::info::device::max_work_group_size>();

    const std::size_t pack_size      = ellpack_size;
    const std::size_t interface_nrow = m_ext_profile->getNRows();

    auto ext_profile       = m_ext_profile->internal();
    auto& block_row_offset = ext_profile->getBlockRowOffset();
    auto& block_cols       = ext_profile->getBlockCols();

    const std::size_t blocks_needed = (interface_nrow + pack_size - 1) / pack_size;
    const std::size_t blocks_target = std::max<std::size_t>(blocks_needed, num_groups * 4);
    const std::size_t total_threads = blocks_target * pack_size;
    const std::size_t wg_size       = std::min<std::size_t>(pack_size, 128);

    queue.submit([&](sycl::handler& cgh)
    {
      auto access_block_row_offset = block_row_offset.template get_access<sycl::access::mode::read>(cgh);
      auto access_cols             = block_cols.template get_access<sycl::access::mode::read>(cgh);
      auto access_values           = m_ext_values->template get_access<sycl::access::mode::read>(cgh);
      auto access_row_ids          = m_interface_row_ids->template get_access<sycl::access::mode::read>(cgh);
      auto access_x                = x.template get_access<sycl::access::mode::read>(cgh);
      auto access_y                = y.template get_access<sycl::access::mode::read_write>(cgh);

      const auto tile = TileT<N>();

      cgh.parallel_for<AddExtMultNKernel<N>>(
          sycl::nd_range<1>{ sycl::range<1>{total_threads}, sycl::range<1>{wg_size} },
          [=](sycl::nd_item<1> item)
          {
            const std::size_t stride = item.get_global_range(0);
            for (std::size_t i = item.get_global_id(0); i < interface_nrow; i += stride)
            {
              const std::size_t block_id = i / pack_size;
              const std::size_t local_id = i % pack_size;

              const int begin = access_block_row_offset[block_id];
              const int end   = access_block_row_offset[block_id + 1];

              ValueT value[N];
              #pragma unroll
              for (int e = 0; e < N; ++e) value[e] = 0;

              for (int k = begin; k < end; ++k)
              {
                const int col = access_cols[k * pack_size + local_id];
                if (col >= 0)                                  // ignore le padding
                {
                  ValueT xl[N];
                  #pragma unroll
                  for (int ju = 0; ju < N; ++ju) xl[ju] = access_x[col * N + ju];
                  #pragma unroll
                  for (int ieq = 0; ieq < N; ++ieq)
                    #pragma unroll
                    for (int ju = 0; ju < N; ++ju)
                      value[ieq] += access_values[tile.ijk(k, ieq, ju) + local_id] * xl[ju];
                }
              }
              const std::size_t row = access_row_ids[i];
              #pragma unroll
              for (int e = 0; e < N; ++e) access_y[row * N + e] += alpha * value[e];
            }
          });
    });
  }

  void addExtMult(ValueBufferType& x, ValueBufferType& y) const;
  void addExtMult(ValueBufferType& x, ValueBufferType& y, QueueType& queue) const;

  template<int N>
  void addLMultN(ValueType alpha, ValueBufferType& x, ValueBufferType& y, QueueType& queue) const
  {
    auto device = queue.get_device();

    auto num_groups = queue.get_device().get_info<sycl::info::device::max_compute_units>();
    // getting the maximum work group size per thread
    auto max_work_group_size = queue.get_device().get_info<sycl::info::device::max_work_group_size>();
    // building the best number of global thread

    std::size_t pack_size  = ellpack_size;
    auto nrows             = m_profile->getNRows();
    auto nnz               = m_profile->getNnz();

    auto internal_profile  = m_profile->internal();
    auto& kcol             = internal_profile->getKCol();
    auto& block_row_offset = internal_profile->getBlockRowOffset();
    auto& block_cols       = internal_profile->getBlockCols();

    auto& mask             = internal_profile->getLowerMask();
    // clang-format on
    // clang-format off
    queue.submit(
       [&](sycl::handler& cgh)
       {
         auto access_block_row_offset = block_row_offset.template get_access<sycl::access::mode::read>(cgh);
         auto access_cols             = block_cols.template get_access<sycl::access::mode::read>(cgh);
         auto access_mask             = mask.template get_access<sycl::access::mode::read>(cgh);
         auto access_values           = m_values.template get_access<sycl::access::mode::read>(cgh);


         auto access_x                = x.template get_access<sycl::access::mode::read>(cgh);
         auto access_y                = y.template get_access<sycl::access::mode::read_write>(cgh);

         auto blocks_needed = (nrows + pack_size - 1) / pack_size;
         auto blocks_target = std::max(blocks_needed, num_groups * 4UL);
         auto total_threads = blocks_target * pack_size;
         std::size_t wg_size    = std::min<std::size_t>(pack_size, 128);

         auto tile = TileT<N>() ;
         //sycl::local_accessor<ValueType, 1> lds_x{pack_size*N, cgh};
         sycl::nd_range<1> r{sycl::range<1>{total_threads},sycl::range<1>{wg_size}};
         cgh.parallel_for<AddLMultNKernel<N>>(r,
             [=](sycl::nd_item<1> item_id)
             {
                  const std::size_t global_id = item_id.get_global_id(0);
                  const std::size_t stride   = item_id.get_global_range(0);

                  for (auto i = global_id; i < nrows; i += stride)
                  {
                     auto block_id       = i / pack_size ;
                     auto local_id        = i % pack_size ;

                     int begin           = access_block_row_offset[block_id] ;
                     int end             = access_block_row_offset[block_id+1] ;

                     ValueType value[N];
                     #pragma unroll
                     for (int ieq = 0; ieq < N; ++ieq)
                       value[ieq] = 0;

                     for (int k = begin; k < end; ++k)
                     {
                       const int col = access_cols[k * pack_size + local_id];
                       if (col >= 0 && access_mask[k * pack_size + local_id])
                       {
                         ValueType xl[N];
                         #pragma unroll
                         for (int ju = 0; ju < N; ++ju)
                           xl[ju] = access_x[col * N + ju];

                         #pragma unroll
                         for (int ieq = 0; ieq < N; ++ieq)
                         {
                           #pragma unroll
                           for (int ju = 0; ju < N; ++ju)
                             value[ieq] += access_values[tile.ijk(k, ieq, ju) + local_id] * xl[ju];
                         }
                       }
                     }

                     #pragma unroll
                     for (int ieq = 0; ieq < N; ++ieq)
                       access_y[i * N + ieq] += alpha * value[ieq];


                     /* OLD
                     #pragma unroll
                     for(int ieq=0;ieq<N;++ieq)
                     {
                       ValueType value = 0. ;
                       for(int k=begin;k<end;++k)
                       {
                         //auto k = block_row_offset+j*ellpack_size+local_id ;
                         const int col = access_cols[k * pack_size + local_id];
                         if(col>=0)
                           #pragma unroll
                           for(int ju=0;ju<N;++ju)
                             lds_x[N*local_id+ju] = access_x[N*col+ju];
                         item_id.barrier(sycl::access::fence_space::local_space);
                         if(access_mask[k * pack_size + local_id])
                           #pragma unroll
                           for(int ju=0;ju<N;++ju)
                             value += access_values[tile.ijk(k,ieq,ju) + local_id] * lds_x[N*local_id+ju] ;
                         item_id.barrier(sycl::access::fence_space::local_space);
                       }
                       access_y[i*N+ieq] += alpha*value ;
                     }
                     */
                  }
              });
       });
  }

  template<int N>
  void addUMultN(ValueType alpha, ValueBufferType& x, ValueBufferType& y, QueueType& queue) const
  {
    auto device = queue.get_device();

    auto num_groups = queue.get_device().get_info<sycl::info::device::max_compute_units>();
    // getting the maximum work group size per thread
    auto max_work_group_size = queue.get_device().get_info<sycl::info::device::max_work_group_size>();
    // building the best number of global thread
    //auto total_threads = num_groups * ellpack_size;

    // clang-format off
    std::size_t pack_size  = ellpack_size;
    auto nrows = m_profile->getNRows() ;
    auto nnz   = m_profile->getNnz() ;

    auto blocks_needed     = (nrows + pack_size - 1) / pack_size;
    auto blocks_target     = std::max(blocks_needed, num_groups * 4UL);
    auto total_threads     = blocks_target * pack_size;
    std::size_t wg_size    = std::min<std::size_t>(pack_size, 128);

    auto internal_profile  = m_profile->internal() ;
    auto& kcol             = internal_profile->getKCol() ;
    auto& block_row_offset = internal_profile->getBlockRowOffset() ;
    auto& block_cols       = internal_profile->getBlockCols() ;
    auto& mask             = internal_profile->getUpperMask() ;
    // COMPUTE VALUES
    queue.submit(
       [&](sycl::handler& cgh)
       {
         auto access_block_row_offset = block_row_offset.template get_access<sycl::access::mode::read>(cgh);
         auto access_cols             = block_cols.template get_access<sycl::access::mode::read>(cgh);
         auto access_mask             = mask.template get_access<sycl::access::mode::read>(cgh);
         auto access_values           = m_values.template get_access<sycl::access::mode::read>(cgh);


         auto access_x                = x.template get_access<sycl::access::mode::read>(cgh);
         auto access_y                = y.template get_access<sycl::access::mode::read_write>(cgh);

         auto tile = TileT<N>() ;
         //sycl::local_accessor<ValueType, 1> lds_x{pack_size*N, cgh};
         sycl::nd_range<1> r{sycl::range<1>{total_threads},sycl::range<1>{wg_size}};
         cgh.parallel_for<AddUMultNKernel<N>>(
             r,
             [=](sycl::nd_item<1> item_id)
             {

                const std::size_t global_id = item_id.get_global_id(0);
                const std::size_t stride   = item_id.get_global_range(0);

                for (auto i = global_id; i < nrows; i += stride)
                {
                   auto block_id = i / pack_size ;
                   auto local_id = i % pack_size ;

                   auto begin    = access_block_row_offset[block_id] ;
                   auto end      = access_block_row_offset[block_id+1] ;

                   ValueType value[N];
                   #pragma unroll
                   for (int ieq = 0; ieq < N; ++ieq)
                     value[ieq] = 0;

                   for (int k = begin; k < end; ++k)
                   {
                     const int col = access_cols[k * pack_size + local_id];
                     if (col >= 0 && access_mask[k * pack_size + local_id])
                     {
                       ValueType xl[N];
                       #pragma unroll
                       for (int ju = 0; ju < N; ++ju)
                         xl[ju] = access_x[col * N + ju];

                       #pragma unroll
                       for (int ieq = 0; ieq < N; ++ieq)
                       {
                         #pragma unroll
                         for (int ju = 0; ju < N; ++ju)
                           value[ieq] += access_values[tile.ijk(k, ieq, ju) + local_id] * xl[ju];
                       }
                     }
                   }

                   #pragma unroll
                   for (int ieq = 0; ieq < N; ++ieq)
                     access_y[i * N + ieq] += alpha * value[ieq];


                   /*
                   #pragma unroll
                   for(int ieq=0;ieq<N;++ieq)
                   {
                     ValueType value = 0. ;
                     for(int k=begin;k<end;++k)
                     {
                       const int col = access_cols[k * pack_size + local_id];
                       if(col>=0)
                         #pragma unroll
                         for(int ju=0;ju<N;++ju)
                           lds_x[local_id*N+ju] = access_x[col*N+ju];
                       item_id.barrier(sycl::access::fence_space::local_space);
                       if(access_mask[k * pack_size + local_id])
                         #pragma unroll
                         for(int ju=0;ju<N;++ju)
                           value += access_values[tile.ijk(k,ieq,ju) + local_id] * lds_x[local_id*N+ju] ;
                       item_id.barrier(sycl::access::fence_space::local_space);
                     }
                     access_y[i*N+ieq] += alpha*value ;
                   }*/
                }
             });
       });
  }

  void addLMult(ValueType alpha, ValueBufferType& x, ValueBufferType& y) const;
  void addUMult(ValueType alpha, ValueBufferType& x, ValueBufferType& y) const;

  void addLMult(ValueType alpha, ValueBufferType& x, ValueBufferType& y, QueueType& queue) const;
  void addUMult(ValueType alpha, ValueBufferType& x, ValueBufferType& y, QueueType& queue) const;


  template<int N>
  void addExtLMultN(ValueType alpha, ValueBufferType& x, ValueBufferType& y, QueueType& queue) const
  {
    auto device = queue.get_device();

    auto num_groups = queue.get_device().get_info<sycl::info::device::max_compute_units>();
    // getting the maximum work group size per thread
    auto max_work_group_size = queue.get_device().get_info<sycl::info::device::max_work_group_size>();
    // building the best number of global thread
    //auto total_threads = num_groups * ellpack_size;

    std::size_t pack_size  = ellpack_size;

    auto nrows             = m_profile->getNRows();
    auto nnz               = m_profile->getNnz();

    auto interface_nrow    = m_ext_profile->getNRows();
    auto first_upper_ghost = m_first_upper_ghost_index ;
    auto ext_profile       = m_ext_profile->internal();
    auto& kcol             = ext_profile->getKCol();
    auto& block_row_offset = ext_profile->getBlockRowOffset();
    auto& block_cols       = ext_profile->getBlockCols();

    auto blocks_needed     = (interface_nrow + pack_size - 1) / pack_size;
    auto blocks_target     = std::max(blocks_needed, num_groups * 4UL);
    auto total_threads     = blocks_target * pack_size;
    std::size_t wg_size    = std::min<std::size_t>(pack_size, 128);

    {
     // clang-format off

     queue.submit([&](sycl::handler& cgh)
                  {
                    auto access_block_row_offset = block_row_offset.template get_access<sycl::access::mode::read>(cgh);
                    auto access_cols             = block_cols.template get_access<sycl::access::mode::read>(cgh);
                    auto access_values           = m_ext_values->template get_access<sycl::access::mode::read>(cgh);

                    auto access_row_ids          = m_interface_row_ids->template get_access<sycl::access::mode::read>(cgh);

                    auto access_x                = x.template get_access<sycl::access::mode::read>(cgh);
                    auto access_y                = y.template get_access<sycl::access::mode::read_write>(cgh);

                    auto tile = TileT<N>() ;
                    //sycl::local_accessor<ValueType, 1> lds_x{pack_size*N, cgh};
                    sycl::nd_range<1> r{sycl::range<1>{total_threads},sycl::range<1>{wg_size}};
                    cgh.parallel_for<class compute_ext_lmult>(
                       r,
                       [=] (sycl::nd_item<1> item_id)
                       {
                         const std::size_t global_id = item_id.get_global_id(0);
                         const std::size_t stride   = item_id.get_global_range(0);

                         for (auto i = global_id; i < interface_nrow; i += stride)
                         {
                            auto block_id = i / pack_size ;
                            auto local_id = i % pack_size ;

                            auto begin    = access_block_row_offset[block_id] ;
                            auto end      = access_block_row_offset[block_id+1] ;


                            ValueType value[N];
                            #pragma unroll
                            for (int ieq = 0; ieq < N; ++ieq)
                              value[ieq] = 0;


                            for (int k = begin; k < end; ++k)
                            {
                              const int col = access_cols[k * pack_size + local_id];
                              if (col >= 0 && col < first_upper_ghost)
                              {
                                ValueType xl[N];
                                #pragma unroll
                                for (int ju = 0; ju < N; ++ju)
                                  xl[ju] = access_x[col * N + ju];

                                #pragma unroll
                                for (int ieq = 0; ieq < N; ++ieq)
                                {
                                  #pragma unroll
                                  for (int ju = 0; ju < N; ++ju)
                                    value[ieq] += access_values[tile.ijk(k, ieq, ju) + local_id] * xl[ju];
                                }
                              }
                            }

                            #pragma unroll
                            for (int ieq = 0; ieq < N; ++ieq)
                              access_y[access_row_ids[i] * N + ieq] += alpha * value[ieq];

                            /*
                            int block_row_offset   = access_block_row_offset[block_id] * pack_size ;
                            auto block_row_size    = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;
                            for(int ieq=0;ieq<N;++ieq)
                            {
                              ValueType value = 0. ;
                              for(std::size_t k=block_row_offset;k<block_row_offset+block_row_size;++k)
                              {
                                // value += access_values[k]* access_x[access_cols[k]] ;
                                if(access_cols[k]<first_upper_ghost)
                                  value += tile.mult(ieq,
                                                     local_id,
                                                     k,
                                                     access_cols,
                                                     access_values,
                                                     access_x) ;
                              }
                              access_y[access_row_ids[i]*N+ieq] += alpha * value;
                            }*/
                         }
                     });
                  });
    // clang-format on
    }
  }
  void addExtLMult(ValueType alpha, ValueBufferType& x, ValueBufferType& y) const;
  void addExtLMult(ValueType alpha, ValueBufferType& x, ValueBufferType& y, QueueType& queue) const;

  template<int N>
  void addExtUMultN(ValueType alpha, ValueBufferType& x, ValueBufferType& y, QueueType& queue) const
  {
    auto device = queue.get_device();

    auto num_groups = queue.get_device().get_info<sycl::info::device::max_compute_units>();
    // getting the maximum work group size per thread
    auto max_work_group_size = queue.get_device().get_info<sycl::info::device::max_work_group_size>();
    // building the best number of global thread
    //auto total_threads = num_groups * ellpack_size;

    std::size_t pack_size  = ellpack_size;


    auto nrows             = m_profile->getNRows();
    auto nnz               = m_profile->getNnz();

    auto interface_nrow    = m_ext_profile->getNRows();
    auto first_upper_ghost = m_first_upper_ghost_index ;
    auto ext_profile       = m_ext_profile->internal();
    auto& kcol             = ext_profile->getKCol();
    auto& block_row_offset = ext_profile->getBlockRowOffset();
    auto& block_cols       = ext_profile->getBlockCols();

    auto blocks_needed     = (interface_nrow + pack_size - 1) / pack_size;
    auto blocks_target     = std::max(blocks_needed, num_groups * 4UL);
    auto total_threads     = blocks_target * pack_size;
    {
     // clang-format off

     queue.submit([&](sycl::handler& cgh)
                  {
                    auto access_block_row_offset = block_row_offset.template get_access<sycl::access::mode::read>(cgh);
                    auto access_cols             = block_cols.template get_access<sycl::access::mode::read>(cgh);
                    auto access_values           = m_ext_values->template get_access<sycl::access::mode::read>(cgh);

                    auto access_row_ids          = m_interface_row_ids->template get_access<sycl::access::mode::read>(cgh);

                    auto access_x                = x.template get_access<sycl::access::mode::read>(cgh);
                    auto access_y                = y.template get_access<sycl::access::mode::read_write>(cgh);

                    auto tile = TileT<N>() ;
                    sycl::nd_range<1> r{sycl::range<1>{total_threads},sycl::range<1>{pack_size}};
                    cgh.parallel_for<class compute_ext_lmult>(
                       r,
                       [=] (sycl::nd_item<1> item_id)
                       {
                         const std::size_t global_id = item_id.get_global_id(0);
                         const std::size_t stride   = item_id.get_global_range(0);

                         for (auto i = global_id; i < interface_nrow; i += stride)
                         {
                            auto block_id = i / pack_size ;
                            auto local_id = i % pack_size ;


                            auto begin    = access_block_row_offset[block_id] ;
                            auto end      = access_block_row_offset[block_id+1] ;


                            ValueType value[N];
                            #pragma unroll
                            for (int ieq = 0; ieq < N; ++ieq)
                              value[ieq] = 0;


                            for (int k = begin; k < end; ++k)
                            {
                              const int col = access_cols[k * pack_size + local_id];
                              if (col >= 0 && col >= first_upper_ghost)
                              {
                                ValueType xl[N];
                                #pragma unroll
                                for (int ju = 0; ju < N; ++ju)
                                  xl[ju] = access_x[col * N + ju];

                                #pragma unroll
                                for (int ieq = 0; ieq < N; ++ieq)
                                {
                                  #pragma unroll
                                  for (int ju = 0; ju < N; ++ju)
                                    value[ieq] += access_values[tile.ijk(k, ieq, ju) + local_id] * xl[ju];
                                }
                              }
                            }

                            #pragma unroll
                            for (int ieq = 0; ieq < N; ++ieq)
                              access_y[access_row_ids[i] * N + ieq] += alpha * value[ieq];

                            /*

                            int block_row_offset   = access_block_row_offset[block_id] * pack_size ;
                            auto block_row_size    = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;
                            for(int ieq=0;ieq<N;++ieq)
                            {
                              ValueType value = 0. ;
                              for(std::size_t k=block_row_offset;k<block_row_offset+block_row_size;++k)
                              {
                                // value += access_values[k]* access_x[access_cols[k]] ;
                                if(access_cols[k]<first_upper_ghost)
                                  value += tile.mult(ieq,
                                                     local_id,
                                                     k,
                                                     access_cols,
                                                     access_values,
                                                     access_x) ;
                              }
                              access_y[access_row_ids[i]*N+ieq] += alpha * value;
                            }*/
                         }
                     });
                  });
    // clang-format on
    }

  }
  void addExtUMult(ValueType alpha, ValueBufferType& x, ValueBufferType& y) const;
  void addExtUMult(ValueType alpha, ValueBufferType& x, ValueBufferType& y, QueueType& queue) const;

  void multDiag(ValueBufferType& x, ValueBufferType& y) const;
  void multDiag(ValueBufferType& x, ValueBufferType& y, QueueType& queue) const;

  void multDiag(ValueBufferType& y) const;
  void multDiag(ValueBufferType& y, QueueType& queue) const;

  void computeDiag(ValueBufferType& y) const;
  void computeDiag(ValueBufferType& y, QueueType& queue) const;

  void computeBlockDiag(ValueBufferType& y) const;
  void computeBlockDiag(ValueBufferType& y, QueueType& queue) const;

  void multInvDiag(ValueBufferType& y) const;
  void multInvDiag(ValueBufferType& y, QueueType& queue) const;

  void computeInvDiag(ValueBufferType& y) const;
  void computeInvDiag(ValueBufferType& y, QueueType& queue) const;

  void computeInvBlockDiag(ValueBufferType& y) const;
  void computeInvBlockDiag(ValueBufferType& y, QueueType& queue) const;

  void scal(ValueBufferType& y);

  void scal(ValueBufferType& y, QueueType& queue);

  void copyDevicePointers(int local_offset,
                          std::size_t nrows,
                          std::size_t nnz,
                          int* rows,
                          int* ncols,
                          int* cols,
                          ValueT* values) const ;

  ValueBufferType& getValues() { return m_values; }

  ValueBufferType const getValues() const { return m_values; }

  //ProfileType* getProfile() { return m_profile; }

  ProfileType const* getProfile() const { return m_profile; }

  ValueType const* getHCsrData() const
  {
    return m_h_csr_values.data();
  }

  ValueType* getHCsrData()
  {
    return m_h_csr_values.data();
  }

  IndexBufferType& getSendIds() const
  {
    return *m_send_ids;
  }
  IndexBufferType& getRecvIds() const
  {
    return *m_recv_ids;
  }

  // clang-format off
  int                        m_N           = 1;
  int                        m_NxN         = 1;
  ProfileType const*         m_profile     = nullptr;
  ProfileType const*         m_ext_profile = nullptr;
  int                        m_first_upper_ghost_index = 0 ;

  std::vector<ValueType>     m_h_csr_values ;
  //std::vector<ValueType>     m_h_values ;
  mutable ValueBufferType    m_values ;

  std::vector<ValueType>     m_h_csr_ext_values ;
  std::vector<ValueType>     m_h_ext_values ;
  mutable ValueBufferPtrType m_ext_values ;
  bool                       m_values_is_update = false ;

  int const*                 m_h_interface_row_ids = nullptr;
  mutable IndexBufferPtrType m_interface_row_ids ;
  mutable IndexBufferPtrType m_send_ids ;
  mutable IndexBufferPtrType m_recv_ids ;
  mutable IndexBufferPtrType m_recv_uids ;
  // clang-format on
};


/*---------------------------------------------------------------------------*/

} // namespace Alien::SYCLInternal

/*---------------------------------------------------------------------------*/
