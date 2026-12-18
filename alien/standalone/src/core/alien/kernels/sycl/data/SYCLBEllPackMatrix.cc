// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*
 * Copyright 2020 IFPEN-CEA
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cassert>
#include <fstream>
#include <string>

#include <alien/kernels/sycl/data/SYCLEnvInternal.h>
#include <alien/kernels/sycl/data/SYCLEnv.h>

#include <alien/kernels/sycl/data/SYCLVectorInternal.h>
#include <alien/kernels/sycl/data/SYCLVector.h>

#include <alien/kernels/sycl/data/SYCLBEllPackInternal.h>
#include <alien/kernels/sycl/data/SYCLBEllPackMatrix.h>

#include "alien/kernels/sycl/algebra/SYCLKernelInternal.h"

inline long memMB(const char* key)          // "VmRSS:" = courant, "VmHWM:" = pic
{
  std::ifstream f("/proc/self/status");
  std::string l;
  while (std::getline(f, l))
    if (l.rfind(key, 0) == 0) return std::stol(l.substr(std::string(key).size())) / 1024;
  return -1;
}
#define ALIEN_MEM_TRACE(tag) \
  alien_info([&] { cout() << "[MEM] " << tag << " RSS=" << memMB("VmRSS:") \
                          << " MB  PEAK=" << memMB("VmHWM:") << " MB"; })
/*---------------------------------------------------------------------------*/

namespace Alien
{

SYCLEnv::SYCLEnv()
{
  SYCLInternal::EnvInternal::printPlatformInfo() ;
  m_internal.reset(new SYCLInternal::EnvInternal{});
}

SYCLEnv::SYCLEnv(int device_id)
{
  SYCLInternal::EnvInternal::printPlatformInfo() ;
  auto gpu_devices = sycl::device::get_devices(sycl::info::device_type::gpu);
  if(device_id < gpu_devices.size())
  {
    sycl::device selected_device = gpu_devices[device_id];
    m_internal.reset(new SYCLInternal::EnvInternal{selected_device,device_id});
  }
  else
    m_internal.reset(new SYCLInternal::EnvInternal{});
}


SYCLEnv::~SYCLEnv()
{
}

SYCLEnv* SYCLEnv::m_instance = nullptr;

SYCLEnv* SYCLEnv::instance()
{
  if (!m_instance)
    m_instance = new SYCLEnv{};
  return m_instance;
}

SYCLEnv* SYCLEnv::instance(int device_id)
{
  if (!m_instance)
    m_instance = new SYCLEnv{device_id};
  if (m_instance->deviceId()!= device_id)
  {
    delete m_instance ;
    m_instance = new SYCLEnv{device_id};
  }
  return m_instance;
}

int SYCLEnv::deviceId()
{
  return m_internal->deviceId() ;
}

std::size_t SYCLEnv::maxNumGroups()
{
  return m_internal->maxNumGroups();
}

std::size_t SYCLEnv::maxWorkGroupSize()
{
  return m_internal->maxWorkGroupSize();
}

std::size_t SYCLEnv::maxNumThreads()
{
  return m_internal->maxNumThreads();
}

template <int EllpackSize, typename IndexT>
std::size_t BEllPackStructInfo<EllpackSize, IndexT>::computeBlockRowOffset(std::vector<int>& block_row_offset,
                                                                   std::size_t nrows,
                                                                   int const* kcol)
{
  std::size_t block_nrows = BEllPackStructInfo<EllpackSize, IndexT>::nbBlocks(nrows);
  block_row_offset.resize(block_nrows + 1);
  std::size_t offset = 0;
  for (std::size_t ib = 0; ib < block_nrows; ++ib) {
    block_row_offset[ib] = offset;
    int max_row_size = 0;
    for (int i = 0; i < std::min(EllpackSize, int(nrows - ib * EllpackSize)); ++i) {
      auto irow = ib * EllpackSize + i;
      int row_size = kcol[irow + 1] - kcol[irow];
      max_row_size = std::max(max_row_size, row_size);
    }
    offset += max_row_size;
  }
  block_row_offset[block_nrows] = offset;
  return offset;
}

template <int EllpackSize, typename IndexT>
SYCLInternal::StructInfoInternal<EllpackSize, IndexT>::
StructInfoInternal(std::size_t nrows,
                   std::size_t nnz,
                   std::size_t block_nrows,
                   std::size_t block_nnz,
                   int const* h_kcol,
                   int const* h_cols,
                   int const* h_block_row_offset,
                   int const* h_local_row_size)
: m_nrows(nrows)
, m_nnz(nnz)
, m_block_nrows(block_nrows)
, m_block_nnz(block_nnz)
, m_h_kcol(h_kcol, h_kcol + nrows + 1)
, m_h_cols(h_cols, h_cols + nnz)
//, m_h_block_cols(block_nnz * ellpack_size)
, m_block_row_offset(h_block_row_offset, sycl::range<1>(m_block_nrows + 1))
//, m_block_cols(m_h_block_cols.data(), sycl::range<1>(m_block_nnz * ellpack_size))
, m_block_cols(sycl::range<1>(m_block_nnz * ellpack_size))
, m_kcol(m_h_kcol.data(), sycl::range<1>(m_nrows + 1))
{
  auto env = SYCLEnv::instance();

  auto& queue = env->internal()->queue();

  auto num_groups = env->internal()->maxNumGroups();

  auto max_work_group_size = env->internal()->maxWorkGroupSize();

  // building the best number of global thread
  auto total_threads = num_groups * ellpack_size;

  // clang-format off
  if(h_local_row_size==nullptr)
  {
    IndexBufferType cols_buffer(m_h_cols.data(), sycl::range<1>(m_nnz));

    // padding lanes beyond the last row must read as -1
    queue.submit([&](sycl::handler& cgh)
                 {
                   auto access_fill = m_block_cols.template get_access<sycl::access::mode::discard_write>(cgh);
                   cgh.fill(access_fill, -1);
                 });
    queue.submit([&](sycl::handler& cgh)
                 {
                   auto access_kcol_buffer      = m_kcol.template get_access<sycl::access::mode::read>(cgh);
                   auto access_block_row_offset = m_block_row_offset.template get_access<sycl::access::mode::read>(cgh);

                   auto access_cols_buffer      = cols_buffer.template get_access<sycl::access::mode::read>(cgh);
                   auto access_block_cols       = m_block_cols.template get_access<sycl::access::mode::write>(cgh);

                   cgh.parallel_for<class struct_info_sycl>(sycl::range<1>{total_threads},
                                                     [=] (sycl::item<1> itemId)
                                                     {
                                                         auto id = itemId.get_id(0);

                                                         for (auto i = id; i < nrows; i += itemId.get_range()[0])
                                                         {
                                                           auto block_id = i/ellpack_size ;
                                                           auto local_id = i%ellpack_size ;

                                                           int begin              = access_kcol_buffer[i] ;
                                                           int end                = access_kcol_buffer[i+1] ;
                                                           int row_size           = end - begin ;

                                                           int block_row_offset   = access_block_row_offset[block_id]*ellpack_size ;
                                                           auto block_row_size = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;

                                                           //access_rx[i] = row_size;
                                                            /*
                                                            access_brs[i] = block_row_size ;
                                                            access_begin[i] = begin ;
                                                            access_end[i] = end ;
                                                            access_first_cols[i] = access_cols_buffer[begin] ;
                                                            */
                                                            for(int k=begin;k<end;++k)
                                                            {
                                                              access_block_cols[block_row_offset+(k-begin)*ellpack_size+local_id] = access_cols_buffer[k] ;
                                                            }
                                                            for(int k=row_size;k<block_row_size;++k)
                                                            {
                                                              access_block_cols[block_row_offset+k*ellpack_size+local_id] = -1 ;
                                                            }

                                                         }
                                                      });
                 });
  }
  else
  {
    IndexBufferType cols_buffer(m_h_cols.data(), sycl::range<1>(m_nnz));
    IndexBufferType lrowsize_buffer(h_local_row_size, sycl::range<1>(nrows));
    // clang-format off
    // padding lanes beyond the last row must read as -1
    queue.submit([&](sycl::handler& cgh)
                 {
                   auto access_fill = m_block_cols.template get_access<sycl::access::mode::discard_write>(cgh);
                   cgh.fill(access_fill, -1);
                 });
    queue.submit([&](sycl::handler& cgh)
                 {
                   auto access_kcol_buffer      = m_kcol.template get_access<sycl::access::mode::read>(cgh);
                   auto access_block_row_offset = m_block_row_offset.template get_access<sycl::access::mode::read>(cgh);
                   auto access_lrowsize_buffer  = lrowsize_buffer.template get_access<sycl::access::mode::read>(cgh);

                   auto access_cols_buffer      = cols_buffer.template get_access<sycl::access::mode::read>(cgh);
                   auto access_block_cols       = m_block_cols.template get_access<sycl::access::mode::write>(cgh);

                   cgh.parallel_for<class struct_info_sycl2>(sycl::range<1>{total_threads},
                                                     [=] (sycl::item<1> itemId)
                                                     {
                                                         auto id = itemId.get_id(0);

                                                         for (auto i = id; i < nrows; i += itemId.get_range()[0])
                                                         {
                                                           auto block_id = i/ellpack_size ;
                                                           auto local_id = i%ellpack_size ;

                                                           int begin              = access_kcol_buffer[i] ;
                                                           int lrow_size          = access_lrowsize_buffer[i] ;

                                                           int block_row_offset   = access_block_row_offset[block_id]*ellpack_size ;
                                                           auto block_row_size = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;

                                                            for(int k=begin;k<begin+lrow_size;++k)
                                                            {
                                                              access_block_cols[block_row_offset+(k-begin)*ellpack_size+local_id] = access_cols_buffer[k] ;
                                                            }
                                                            for(int k=lrow_size;k<block_row_size;++k)
                                                            {
                                                              access_block_cols[block_row_offset+k*ellpack_size+local_id] = -1 ;
                                                            }
                                                         }
                                                      });
                 });
  }
  // clang-format on
}

template <int EllpackSize, typename IndexT>
SYCLInternal::StructInfoInternal<EllpackSize, IndexT>::
StructInfoInternal(std::size_t nrows,
                   std::size_t nnz,
                   std::size_t block_nrows,
                   std::size_t block_nnz,
                   IndexBufferType& kcol,
                   IndexBufferType& cols,
                   IndexBufferType& bkcol)
: m_nrows(nrows)
, m_nnz(nnz)
, m_block_nrows(block_nrows)
, m_block_nnz(block_nnz)
, m_block_row_offset(sycl::range<1>(m_block_nrows + 1))
, m_block_cols(sycl::range<1>(m_block_nnz * ellpack_size))
, m_kcol(sycl::range<1>(m_nrows + 1))
{
  auto env = SYCLEnv::instance();

  auto& queue = env->internal()->queue();

  auto num_groups = env->internal()->maxNumGroups();

  auto max_work_group_size = env->internal()->maxWorkGroupSize();

  // building the best number of global thread
  auto total_threads = num_groups * ellpack_size;
  auto pack_size     = ellpack_size;

  // clang-format off
  {
    // padding lanes beyond the last row must read as -1
    queue.submit([&](sycl::handler& cgh)
                 {
                   auto access_fill = m_block_cols.template get_access<sycl::access::mode::discard_write>(cgh);
                   cgh.fill(access_fill, -1);
                 });
    queue.submit([&](sycl::handler& cgh)
                 {
                   auto access_kcol             = kcol.template get_access<sycl::access::mode::read>(cgh);
                   auto access_cols             = cols.template get_access<sycl::access::mode::read>(cgh);
                   auto access_bkcol            = bkcol.template get_access<sycl::access::mode::read>(cgh);

                   auto access_row_offset       = m_kcol.template get_access<sycl::access::mode::discard_write>(cgh);
                   auto access_block_row_offset = m_block_row_offset.template get_access<sycl::access::mode::discard_write>(cgh);
                   auto access_block_cols       = m_block_cols.template get_access<sycl::access::mode::write>(cgh);

                   cgh.parallel_for<class struct_info_sycl_from_buffer>(sycl::range<1>{total_threads},
                                                     [=] (sycl::item<1> itemId)
                                                     {
                                                         const std::size_t id     = itemId.get_id(0);
                                                         const std::size_t stride = itemId.get_range()[0];


                                                         for (std::size_t ib = id; ib <= block_nrows; ib += stride)
                                                           access_block_row_offset[ib] = access_bkcol[ib];

                                                         for (std::size_t i = id; i <= nrows; i += stride)
                                                           access_row_offset[i] = access_kcol[i];

                                                         for (auto irow = id; irow < nrows; irow += stride)
                                                         {
                                                            auto block_id = irow / pack_size ;
                                                            auto local_id = irow % pack_size ;

                                                            int start              = access_kcol[irow] ;
                                                            int end                = access_kcol[irow+1] ;
                                                            int bstart             = access_bkcol[block_id];
                                                            int bend               = access_bkcol[block_id+1];

                                                            int bk = bstart ;
                                                            for(int k=start;k<end;++k, ++bk)
                                                            {
                                                              access_block_cols[bk*pack_size+local_id] = access_cols[k] ;
                                                            }
                                                            for(int k=bk;k<bend;++k)
                                                            {
                                                              access_block_cols[k*pack_size+local_id] = -1 ;
                                                            }
                                                         }
                                                         if(id==0)
                                                           access_row_offset[nrows] = access_kcol[nrows] ;
                                                      });
                 });
  }
}

template <int EllpackSize, typename IndexT>
static std::size_t
SYCLInternal::StructInfoInternal<EllpackSize, IndexT>::
computeBlockRowOffset(std::vector<int>& h_block_row_offset,
                      std::size_t nrows,
                      std::size_t block_nrows,
                      IndexBufferType& kcol)
{
  /*
  block_row_offset.resize(block_nrows + 1);
  int offset = 0;
  for (std::size_t ib = 0; ib < block_nrows; ++ib) {
    block_row_offset[ib] = offset;
    int max_row_size = 0;
    for (int i = 0; i < std::min(EllpackSize, int(nrows - ib * ellpack_size)); ++i) {
      auto irow = ib * EllpackSize + i;
      int row_size = kcol[irow + 1] - kcol[irow];
      max_row_size = std::max(max_row_size, row_size);
    }
    offset += max_row_size;
  }
  block_row_offset[block_nrows] = offset;*/
  h_block_row_offset.resize(block_nrows + 1);
  {
    sycl::buffer<int> block_row_offset{ h_block_row_offset.data(), sycl::range<1>{ block_nrows + 1 } };

    constexpr size_t WG = 128;      // indépendant de EllpackSize : chaque thread boucle sur ses lignes
    auto env = SYCLEnv::instance() ;
    auto& q = env->internal()->queue() ;

    // ── 1. max de row_size par bloc ─────────────────────────────────────
    q.submit([&](sycl::handler& cgh)
             {
                sycl::accessor k  { kcol,             cgh, sycl::read_only };
                sycl::accessor off{ block_row_offset, cgh, sycl::write_only, sycl::no_init };

                cgh.parallel_for(
                  sycl::nd_range<1>{ std::max<size_t>(block_nrows, 1) * WG, WG },
                  [=](sycl::nd_item<1> it)
                  {
                    const size_t ib  = it.get_group(0);
                    const size_t lid = it.get_local_id(0);

                    int local_max = 0;
                    if (ib < block_nrows) {
                      const size_t first = ib * EllpackSize;
                      const size_t rows  = std::min<size_t>(EllpackSize, nrows - first);
                      for (size_t i = lid; i < rows; i += WG) {
                        const size_t irow = first + i;
                        local_max = sycl::max(local_max, int(k[irow + 1] - k[irow]));
                      }
                    }
                    // tous les threads du groupe appellent la collective
                    const int mx = sycl::reduce_over_group(it.get_group(), local_max, sycl::maximum<int>());

                    if (lid == 0) {
                      if (ib < block_nrows)  off[ib] = mx;
                      if (ib == 0)           off[block_nrows] = 0;   // case du total, avant le scan
                    }
                  });
             });

    // ── 2. scan exclusif : off[ib] = somme des max des blocs < ib ─────────
    auto kernel = SYCLInternal::KernelInternal{} ;
    kernel.exclusiveScanInPlace(block_row_offset, block_nrows + 1);
    // block_row_offset[block_nrows] = offset total
  }
  return h_block_row_offset[block_nrows];
}

template <int EllpackSize, typename IndexT>
static std::size_t
SYCLInternal::StructInfoInternal<EllpackSize, IndexT>::
computeBlockRowOffset(IndexBufferType& block_row_offset,
                      std::size_t nrows,
                      std::size_t block_nrows,
                      IndexBufferType& kcol)
{
    constexpr size_t WG = 128;      // indépendant de EllpackSize : chaque thread boucle sur ses lignes
    auto env = SYCLEnv::instance() ;
    auto& q = env->internal()->queue() ;

    // ── 1. max de row_size par bloc ─────────────────────────────────────
    q.submit([&](sycl::handler& cgh)
             {
                sycl::accessor k  { kcol,             cgh, sycl::read_only };
                sycl::accessor off{ block_row_offset, cgh, sycl::write_only, sycl::no_init };

                cgh.parallel_for(
                  sycl::nd_range<1>{ std::max<size_t>(block_nrows, 1) * WG, WG },
                  [=](sycl::nd_item<1> it)
                  {
                    const size_t ib  = it.get_group(0);
                    const size_t lid = it.get_local_id(0);

                    int local_max = 0;
                    if (ib < block_nrows) {
                      const size_t first = ib * EllpackSize;
                      const size_t rows  = std::min<size_t>(EllpackSize, nrows - first);
                      for (size_t i = lid; i < rows; i += WG) {
                        const size_t irow = first + i;
                        local_max = sycl::max(local_max, int(k[irow + 1] - k[irow]));
                      }
                    }
                    // tous les threads du groupe appellent la collective
                    const int mx = sycl::reduce_over_group(it.get_group(), local_max, sycl::maximum<int>());

                    if (lid == 0) {
                      if (ib < block_nrows)  off[ib] = mx;
                      if (ib == 0)           off[block_nrows] = 0;   // case du total, avant le scan
                    }
                  });
             });

    // ── 2. scan exclusif : off[ib] = somme des max des blocs < ib ─────────
    auto kernel = SYCLInternal::KernelInternal{} ;
    kernel.exclusiveScanInPlace(block_row_offset, block_nrows + 1);
    // block_row_offset[block_nrows] = offset total

    return kernel.getCounts(block_row_offset);
}

template <int EllpackSize, typename IndexT>
void SYCLInternal::StructInfoInternal<EllpackSize, IndexT>::getUpperDiagOffset() const
{
  if (m_h_dcol.size() == 0) {
    m_h_dcol.resize(m_nrows);
    for (std::size_t irow = 0; irow < m_nrows; ++irow) {
      int index = m_h_kcol[irow];
      for (int k = m_h_kcol[irow]; k < m_h_kcol[irow + 1]; ++k) {
        if ((std::size_t)m_h_cols[k] < irow)
          ++index;
        else
          break;
      }
      m_h_dcol[irow] = index;
    }
  }
}

template <int EllpackSize, typename IndexT>
void SYCLInternal::StructInfoInternal<EllpackSize, IndexT>::computeLowerUpperMask() const
{

  if (not m_lower_upper_mask_ready) {
    m_lower_mask.reset(new MaskBufferType(sycl::range<1>(m_block_nnz * ellpack_size)));
    m_upper_mask.reset(new MaskBufferType(sycl::range<1>(m_block_nnz * ellpack_size)));

    auto env = SYCLEnv::instance();

    auto& queue = env->internal()->queue();

    auto num_groups = env->internal()->maxNumGroups();

    auto max_work_group_size = env->internal()->maxWorkGroupSize();

    // building the best number of global thread
    auto total_threads = num_groups * ellpack_size;

    {
      IndexBufferType dcol_buffer(m_h_dcol.data(), sycl::range<1>(m_nrows));

      auto nrows = m_nrows;

      // clang-format off
      queue.submit([&](sycl::handler& cgh)
                   {
                     auto access_dcol_buffer      = dcol_buffer.template get_access<sycl::access::mode::read>(cgh);

                     auto access_kcol_buffer      = m_kcol.template get_access<sycl::access::mode::read>(cgh);
                     auto access_block_row_offset = m_block_row_offset.template get_access<sycl::access::mode::read>(cgh);

                     auto access_lower_mask       = sycl::accessor { *m_lower_mask, cgh, sycl::write_only, sycl::property::no_init{}};
                     auto access_upper_mask       = sycl::accessor { *m_upper_mask, cgh, sycl::write_only, sycl::property::no_init{}};


                     cgh.parallel_for<class lower_upper_mask>(sycl::range<1>{total_threads},
                                                       [=] (sycl::item<1> itemId)
                                                       {
                                                           auto id = itemId.get_id(0);

                                                           for (auto i = id; i < nrows; i += itemId.get_range()[0])
                                                           {
                                                             auto block_id = i/ellpack_size ;
                                                             auto local_id = i%ellpack_size ;

                                                             int begin              = access_kcol_buffer[i] ;
                                                             int end                = access_kcol_buffer[i+1] ;
                                                             int diag               = access_dcol_buffer[i] ;
                                                             int row_size           = end - begin ;

                                                             int block_row_offset   = access_block_row_offset[block_id]*ellpack_size ;
                                                             auto block_row_size    = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;

                                                             access_lower_mask[block_row_offset+(diag-begin)*ellpack_size+local_id] = 0 ;
                                                             access_upper_mask[block_row_offset+(diag-begin)*ellpack_size+local_id] = 0 ;

                                                             for(int k=begin;k<diag;++k)
                                                             {
                                                                access_lower_mask[block_row_offset+(k-begin)*ellpack_size+local_id] = 1 ;
                                                                access_upper_mask[block_row_offset+(k-begin)*ellpack_size+local_id] = 0 ;
                                                             }
                                                             for(int k=diag+1;k<end;++k)
                                                             {
                                                                access_lower_mask[block_row_offset+(k-begin)*ellpack_size+local_id] = 0 ;
                                                                access_upper_mask[block_row_offset+(k-begin)*ellpack_size+local_id] = 1 ;
                                                             }
                                                             for(int k=row_size;k<block_row_size;++k)
                                                             {
                                                                access_lower_mask[block_row_offset+k*ellpack_size+local_id] = 0 ;
                                                                access_upper_mask[block_row_offset+k*ellpack_size+local_id] = 0 ;
                                                             }

                                                           }
                                                        });
                   });
      // clang-format on
    }
    m_lower_upper_mask_ready = true;
  }
}

template <int EllpackSize, typename IndexT>
typename SYCLInternal::StructInfoInternal<EllpackSize, IndexT>::MaskBufferType&
SYCLInternal::StructInfoInternal<EllpackSize, IndexT>::getLowerMask() const
{
  computeLowerUpperMask();
  return *m_lower_mask;
}

template <int EllpackSize, typename IndexT>
typename SYCLInternal::StructInfoInternal<EllpackSize, IndexT>::MaskBufferType&
SYCLInternal::StructInfoInternal<EllpackSize, IndexT>::getUpperMask() const
{
  computeLowerUpperMask();
  return *m_upper_mask;
}
template <int EllpackSize, typename IndexT>
BEllPackStructInfo<EllpackSize, IndexT>::BEllPackStructInfo(std::size_t nrows,
                                                            std::size_t nnz,
                                                            std::size_t block_nrows,
                                                            std::size_t block_nnz)

: BaseBEllPackStructInfo(nrows, nnz)
, m_block_nrows(block_nrows)
, m_block_nnz(block_nnz)
, m_h_local_row_size(nullptr)
{
  // clang-format off
  alien_info( [&]
               {
                 cout() << "COMPUTE BELLPACK PROFILE";
                 cout() << "       NROWS : "<<this->m_nrows;
                 cout() << "       NNZ   : "<<this->m_nnz;
                 cout() << " BLOCK NROWS : "<<m_block_nrows;
                 cout()  <<" BLOCK NNZ   : "<<m_block_nnz;
               });
}

template <int EllpackSize, typename IndexT>
BEllPackStructInfo<EllpackSize, IndexT>::BEllPackStructInfo(std::size_t nrows,
                                                          int const* kcol,
                                                          int const* cols,
                                                          int const* h_block_row_offset,
                                                          int const* h_local_row_size)

: BaseBEllPackStructInfo(nrows, kcol[nrows])
, m_block_nrows(BEllPackStructInfo<EllpackSize, IndexT>::nbBlocks(nrows))
, m_block_nnz(h_block_row_offset[m_block_nrows])
, m_h_local_row_size(h_local_row_size)
{
  // clang-format off
  alien_info( [&]
              {
                cout() << "COMPUTE BELLPACK PROFILE";
                cout() << "       NROWS : "<<this->m_nrows;
                cout() << "       NNZ   : "<<this->m_nnz;
                cout() << " BLOCK NROWS : "<<m_block_nrows;
                cout()  <<" BLOCK NNZ   : "<<m_block_nnz;
              });
  // clang-format on

  //m_h_block_cols.assign(m_block_nnz*ellpack_size,-1) ;
  m_internal = new InternalType{ this->m_nrows,
                                 this->m_nnz,
                                 m_block_nrows,
                                 m_block_nnz,
                                 kcol,
                                 cols,
                                 h_block_row_offset,
                                 h_local_row_size };
}

template <int EllpackSize, typename IndexT>
BEllPackStructInfo<EllpackSize, IndexT>::~BEllPackStructInfo()
{
  delete m_internal ;
}


template <int EllpackSize, typename IndexT>
Integer
BEllPackStructInfo<EllpackSize, IndexT>::
computeRowSizes(ArrayView<Integer> row_sizes, Integer block_size) const
{
  auto kcol = m_internal->kcol() ;
  if(kcol && this->m_nrows <EllpackSize)
  {
    Arccore::Integer max_line_size = 0;
    if(block_size==1)
    {
      for (Integer row = 0; row < this->m_nrows; ++row)
      {
        auto row_size = (kcol[row+1] - kcol[row]) ;
        row_sizes[row] = row_size;
        max_line_size = std::max(max_line_size, row_size);
      }
    }
    else
    {
      Integer pos = 0 ;
      for (Integer row = 0; row < this->m_nrows; ++row)
      {
        auto row_size = (kcol[row+1] - kcol[row]) * block_size ;
        for(int j=0;j<block_size;++j)
          row_sizes[pos++] = row_size;
        max_line_size = std::max(max_line_size, row_size);
      }
    }
  }
  else
  {

    auto env = SYCLEnv::instance();
    auto& queue = env->internal()->queue();

    auto max_num_groups = env->internal()->maxNumGroups();
    auto max_work_group_size = env->internal()->maxWorkGroupSize();
    constexpr size_t WG  = 256;

    std::size_t nrows = this->m_nrows ;
    const std::size_t num_groups =
        std::max<std::size_t>(1, std::min((nrows + WG - 1) / WG, max_num_groups * 8));

    auto& kcol_buffer = m_internal->getKCol() ;

    int zero = 0;
    using IndexBufferType = sycl::buffer<int> ;
    IndexBufferType max_row_size_buffer{ &zero,            sycl::range<1>{ 1 }  };
    IndexBufferType row_sizes_buffer   { row_sizes.data(), sycl::range<1>{nrows * block_size} };
    IndexBufferType block_max          {                   sycl::range<1>{ num_groups } };

    if(block_size==1)
    {
      queue.submit([&](sycl::handler& cgh)
                   {
                     sycl::accessor acc_kcol      { kcol_buffer,         cgh, sycl::read_only };
                     sycl::accessor acc_max       { block_max,           cgh, sycl::write_only, sycl::no_init };
                     sycl::accessor acc_row_sizes { row_sizes_buffer,    cgh, sycl::write_only, sycl::no_init };
                     sycl::accessor mx            { max_row_size_buffer, cgh, sycl::read_write };

                     cgh.parallel_for<class compute_row_sizes>(
                       sycl::nd_range<1>{ num_groups * WG, WG },
                       [=](sycl::nd_item<1> it)
                       {

                         const std::size_t stride = it.get_global_range(0);

                         int local_max = 0;
                         for (std::size_t irow = it.get_global_id(0); irow < nrows; irow += stride)
                         {
                           const int row_size =  (acc_kcol[irow+1] - acc_kcol[irow]) ;
                           acc_row_sizes[irow] = row_size ;
                           local_max = sycl::max(local_max, row_size);
                         }
                         // réduction dans le groupe (shuffles de warp/wave en interne)
                         const int gmax = sycl::reduce_over_group(it.get_group(), local_max,
                                                                 sycl::maximum<int>());

                         // un seul atomique par groupe
                         if (it.get_local_id(0) == 0) {
                          sycl::atomic_ref<int,
                                           sycl::memory_order::relaxed,
                                           sycl::memory_scope::device,
                                           sycl::access::address_space::global_space> a{ mx[0] };
                          a.fetch_max(gmax);
                         }
                       });
                   });
    }
    else
    {
      queue.submit([&](sycl::handler& cgh)
                   {
                     sycl::accessor acc_kcol      { kcol_buffer,         cgh, sycl::read_only };
                     sycl::accessor acc_max       { block_max,           cgh, sycl::write_only, sycl::no_init };
                     sycl::accessor acc_row_sizes { row_sizes_buffer,    cgh, sycl::write_only, sycl::no_init };
                     sycl::accessor mx            { max_row_size_buffer, cgh, sycl::read_write };

                     cgh.parallel_for<class compute_row_sizes>(
                       sycl::nd_range<1>{ num_groups * WG, WG },
                       [=](sycl::nd_item<1> it)
                       {

                         const std::size_t stride = it.get_global_range(0);

                         int local_max = 0;
                         for (std::size_t irow = it.get_global_id(0); irow < nrows; irow += stride)
                         {
                           const int row_size =  (acc_kcol[irow+1] - acc_kcol[irow]) * block_size ;
                           for(int j=0;j<block_size;++j)
                             acc_row_sizes[irow*block_size+j] = row_size ;
                           local_max = sycl::max(local_max, row_size);
                         }
                         // réduction dans le groupe (shuffles de warp/wave en interne)
                         const int gmax = sycl::reduce_over_group(it.get_group(), local_max,
                                                                 sycl::maximum<int>());

                         // un seul atomique par groupe
                         if (it.get_local_id(0) == 0) {
                          sycl::atomic_ref<int,
                                           sycl::memory_order::relaxed,
                                           sycl::memory_scope::device,
                                           sycl::access::address_space::global_space> a{ mx[0] };
                          a.fetch_max(gmax);
                         }
                       });
                   });
    }

    int max_row_size;
    {
      sycl::host_accessor h{ max_row_size_buffer, sycl::read_only };   // attend la fin du kernel
      max_row_size = h[0];
    }
    return max_row_size;
  }
}

template <int EllpackSize, typename IndexT>
typename BEllPackStructInfo<EllpackSize, IndexT>::IndexType const*
BEllPackStructInfo<EllpackSize, IndexT>::kcol() const
{
  return m_internal->kcol();
}

template <int EllpackSize, typename IndexT>
typename BEllPackStructInfo<EllpackSize, IndexT>::IndexType const*
BEllPackStructInfo<EllpackSize, IndexT>::cols() const
{
  return m_internal->cols();
}

template <int EllpackSize, typename IndexT>
typename BEllPackStructInfo<EllpackSize, IndexT>::IndexType const*
BEllPackStructInfo<EllpackSize, IndexT>::dcol() const
{
  return m_internal->dcol();
}

namespace SYCLInternal
{
  template <typename ValueT, int EllpackSize>
  MatrixInternal<ValueT, EllpackSize>::MatrixInternal(ProfileType const* profile, int N)
  : m_profile(profile)
  , m_N(N)
  , m_NxN(N*N)
  , m_values(sycl::range<1>(profile->getBlockNnz() * ellpack_size * N*N))
  //, m_h_values(profile->getBlockNnz() * ellpack_size * N*N)
  //, m_values(m_h_values.data(), sycl::range<1>(profile->getBlockNnz() * ellpack_size * N*N))
  {
    //m_values.set_final_data(nullptr);
    alien_info([&] { cout() << "SYCL InternalMATRIX" << profile->getBlockNnz() * ellpack_size<< "N="<<m_N; });
    alien_info([&] {
      auto bnnz = profile->getBlockNnz();
      auto nnz  = profile->getNnz();
      cout() << "BELLPACK nnz=" << nnz << " block_nnz=" << bnnz
             << " fill=" << double(bnnz) * ellpack_size / std::max<size_t>(nnz, 1)
             << " values=" << bnnz * ellpack_size * N * N * sizeof(ValueT) / (1024 * 1024) << " MB";
    });
  }

  template <typename ValueT, int EllpackSize>
  bool MatrixInternal<ValueT, EllpackSize>::setMatrixValuesFromHost()
  {
    //alien_debug([&] { cout() << "SYCLMatrix setMatrixValuesFromHost "; });
    auto env = SYCLEnv::instance();
    auto& queue = env->internal()->queue();
    auto num_groups = env->internal()->maxNumGroups();
    auto max_work_group_size = env->internal()->maxWorkGroupSize();
    auto total_threads = num_groups * ellpack_size;

    int N          = this->m_N;
    int NxN        = this->m_NxN;
    int pack_size  = ellpack_size ;
    auto nrows     = m_profile->getNRows();
    auto nnz       = m_profile->getNnz();
    auto block_nnz = m_profile->getBlockNnz();

    auto internal_profile  = m_profile->internal();
    auto& kcol             = internal_profile->getKCol();
    auto& block_row_offset = internal_profile->getBlockRowOffset();
    auto& block_cols       = internal_profile->getBlockCols();
    auto local_row_size    = m_profile->localRowSize();
    if(N==1)
    {
      if (local_row_size == nullptr)
      {
        assert(m_h_csr_values.size()>=nnz) ;
        ValueBufferType values_buffer(m_h_csr_values.data(), sycl::range<1>(nnz));
        // COMPUTE COLS
        // clang-format off
          queue.submit([&](sycl::handler& cgh)
                       {
                         auto access_kcol_buffer      = kcol.template get_access<sycl::access::mode::read>(cgh);
                         auto access_block_row_offset = block_row_offset.template get_access<sycl::access::mode::read>(cgh);
                         auto access_values_buffer    = values_buffer.template get_access<sycl::access::mode::read>(cgh);
                         auto access_block_values     = m_values.template get_access<sycl::access::mode::read_write>(cgh);

                         //cgh.parallel_for<class vector_axpy>(sycl::nd_range<1>{sycl::range<1>{total_threads},sycl::range<1>{ellpack_size}},[=](sycl::nd_item<1> item_id)
                         cgh.parallel_for<class set_matrix_values>(
                             sycl::range<1>{total_threads},
                             [=] (sycl::item<1> item_id)
                             {
                               auto id = item_id.get_id(0);
                               //auto local_id  = item_id.get_local_id(0);
                               //auto block_id  = item_id.get_group(0) ;
                               //auto global_id = item_id.get_global_id(0);

                               for (auto i = id; i < nrows; i += item_id.get_range()[0])
                               {
                                  auto block_id = i/ellpack_size ;
                                  auto local_id = i%ellpack_size ;

                                  auto begin              = access_kcol_buffer[i] ;
                                  auto end                = access_kcol_buffer[i+1] ;
                                  auto row_size           = end - begin ;

                                  int block_row_offset   = access_block_row_offset[block_id];
                                  auto block_row_size    = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;

                                  for(int k=0;k<row_size;++k)
                                  {
                                     access_block_values[(block_row_offset+k)*ellpack_size+local_id] = access_values_buffer[begin+k] ;
                                  }
                                  for(int k=row_size;k<block_row_size;++k)
                                  {
                                     access_block_values[(block_row_offset+k)*ellpack_size+local_id] = 0 ;
                                  }
                               }
                            });
                       }) ;
        // clang-format on
        m_values_is_update = true;
      }
      else
      {
        ValueBufferType values_buffer(m_h_csr_values.data(), sycl::range<1>(nnz));
        IndexBufferType lrowsize_buffer(local_row_size, sycl::range<1>(nrows));
        // COMPUTE COLS
        // clang-format off
        queue.submit([&](sycl::handler& cgh)
                     {
                       auto access_kcol_buffer      = internal_profile->getKCol().template get_access<sycl::access::mode::read>(cgh);
                       auto access_lrowsize_buffer  = lrowsize_buffer.template get_access<sycl::access::mode::read>(cgh);

                       auto access_block_row_offset = internal_profile->getBlockRowOffset().template get_access<sycl::access::mode::read>(cgh);
                       auto access_values_buffer    = values_buffer.template get_access<sycl::access::mode::read>(cgh);
                       auto access_block_values     = m_values.template get_access<sycl::access::mode::read_write>(cgh);

                       //cgh.parallel_for<class vector_axpy>(sycl::nd_range<1>{sycl::range<1>{total_threads},sycl::range<1>{ellpack_size}},[=](sycl::nd_item<1> item_id)
                       cgh.parallel_for<class set_matrix_values2>(
                           sycl::range<1>{total_threads},
                           [=] (sycl::item<1> item_id)
                           {
                             auto id = item_id.get_id(0);
                             //auto local_id  = item_id.get_local_id(0);
                             //auto block_id  = item_id.get_group(0) ;
                             //auto global_id = item_id.get_global_id(0);

                             for (auto i = id; i < nrows; i += item_id.get_range()[0])
                             {
                                auto block_id = i/pack_size ;
                                auto local_id = i%pack_size ;

                                auto begin              = access_kcol_buffer[i] ;
                                auto lrow_size          = access_lrowsize_buffer[i] ;
                                auto end                = begin + lrow_size ;

                                int block_row_offset   = access_block_row_offset[block_id];
                                auto block_row_size    = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;

                                for(int k=0;k<lrow_size;++k)
                                {
                                   access_block_values[(block_row_offset+k)*pack_size+local_id] = access_values_buffer[begin+k] ;
                                }
                                for(int k=lrow_size;k<block_row_size;++k)
                                {
                                   access_block_values[(block_row_offset+k)*pack_size+local_id] = 0. ;
                                }
                             }
                          });
                     }) ;

        auto interface_nrows = m_ext_profile->getNRows();
        auto ext_nnz         = m_ext_profile->getNnz();
        auto ext_block_nnz   = m_ext_profile->getBlockNnz();

        auto ext_internal_profile  = m_ext_profile->internal();
        auto& ext_kcol             = ext_internal_profile->getKCol();
        auto& ext_block_row_offset = ext_internal_profile->getBlockRowOffset();
        //m_h_ext_values.resize(ext_block_nnz) ;
        m_ext_values.reset(new ValueBufferType(ext_block_nnz * ellpack_size * NxN)) ;
        {
          ValueBufferType ext_csr_values_buffer(m_h_csr_ext_values.data(), sycl::range<1>(ext_nnz * NxN));
          queue.submit([&](sycl::handler& cgh)
                       {
                         auto access_kcol_buffer      = ext_kcol.template get_access<sycl::access::mode::read>(cgh);
                         auto access_block_row_offset = ext_block_row_offset.template get_access<sycl::access::mode::read>(cgh);
                         auto access_values_buffer    = ext_csr_values_buffer.template get_access<sycl::access::mode::read>(cgh);
                         //auto access_block_values     = m_ext_values->template get_access<sycl::access::mode::read_write>(cgh);
                         auto access_block_values     = sycl::accessor { *m_ext_values, cgh, sycl::write_only, sycl::property::no_init{}};

                         cgh.parallel_for<class set_matrix_values3>(
                             sycl::range<1>{total_threads},
                             [=] (sycl::item<1> item_id)
                             {
                               auto id = item_id.get_id(0);

                               for (auto i = id; i < interface_nrows; i += item_id.get_range()[0])
                               {
                                  auto block_id = i/ellpack_size ;
                                  auto local_id = i%ellpack_size ;
                                  auto begin              = access_kcol_buffer[i] ;
                                  auto end                = access_kcol_buffer[i+1] ;
                                  auto row_size           = end - begin ;

                                  int block_row_offset   = access_block_row_offset[block_id]*ellpack_size*NxN ;
                                  auto block_row_size    = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;

                                  for(int k=begin*NxN;k<end*NxN;++k)
                                  {
                                    access_block_values[block_row_offset+(k-begin*NxN)*ellpack_size+local_id] = access_values_buffer[k] ;
                                  }
                                  for(int k=row_size*NxN;k<block_row_size*NxN;++k)
                                  {
                                    access_block_values[block_row_offset+k*ellpack_size+local_id] = 0 ;
                                  }
                               }
                            });
                         }).wait() ;
          // clang-format on
        }
        m_values_is_update = true;
      }
    }
    else
    {
      if (local_row_size == nullptr)
      {
        assert(m_h_csr_values.size()>=nnz*NxN) ;
        ValueBufferType values_buffer(m_h_csr_values.data(), sycl::range<1>(nnz*NxN));
        // COMPUTE COLS
        // clang-format off
          queue.submit([&](sycl::handler& cgh)
                       {
                         auto access_kcol_buffer      = kcol.template get_access<sycl::access::mode::read>(cgh);
                         auto access_cols_buffer      = block_cols.template get_access<sycl::access::mode::read>(cgh);
                         auto access_block_row_offset = block_row_offset.template get_access<sycl::access::mode::read>(cgh);
                         auto access_values_buffer    = values_buffer.template get_access<sycl::access::mode::read>(cgh);
                         auto access_block_values     = m_values.template get_access<sycl::access::mode::read_write>(cgh);

                         //cgh.parallel_for<class vector_axpy>(sycl::nd_range<1>{sycl::range<1>{total_threads},sycl::range<1>{ellpack_size}},[=](sycl::nd_item<1> item_id)
                         cgh.parallel_for<class set_block_matrix_values>(
                             sycl::range<1>{total_threads},
                             [=] (sycl::item<1> item_id)
                             {
                               auto id = item_id.get_id(0);
                               //auto local_id  = item_id.get_local_id(0);
                               //auto block_id  = item_id.get_group(0) ;
                               //auto global_id = item_id.get_global_id(0);

                               for (std::size_t i = id; i < nrows; i += item_id.get_range()[0])
                               {
                                  auto block_id = i/pack_size ;
                                  auto local_id = i%pack_size ;

                                  int begin               = access_kcol_buffer[i] ;
                                  int end                 = access_kcol_buffer[i+1] ;
                                  int row_size            = end - begin ;

                                  int block_row_offset    = access_block_row_offset[block_id] ;
                                  int block_row_size      = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;

                                  for(int k=0;k<row_size;++k)
                                  {
                                    for(int i=0;i<N;++i)
                                      for(int j=0;j<N;++j)
                                      {
                                        access_block_values[((block_row_offset+k)*NxN+i*N+j)*pack_size+local_id] = access_values_buffer[(begin+k)*NxN + i*N+j] ;
                                      }
                                    /*
                                    printf("MATRIX[%zu,%d] (%d,%d) = (%f,%f,%f,%f)\n",i,k,block_row_offset,begin, access_values_buffer[(begin+k)*NxN], access_values_buffer[(begin+k)*NxN+1], access_values_buffer[(begin+k)*NxN+2], access_values_buffer[(begin+k)*NxN +3]);*/

                                  }
                                  for(int k=row_size;k<block_row_size;++k)
                                  {
                                    for(int i=0;i<N;++i)
                                      for(int j=0;j<N;++j)
                                      {
                                        access_block_values[((block_row_offset+k)*NxN + i*N+j)*pack_size+local_id] = 0. ;
                                      }
                                  }
                               }
                            });
                       }).wait() ;
        // clang-format on
        m_values_is_update = true;
        /*
        {
          sycl::host_accessor<ValueT, 1, sycl::access::mode::read> h_acc(m_values);
          sycl::host_accessor<int, 1, sycl::access::mode::read> kcol_acc(block_row_offset);
          for(int irow=0;irow<nrows;++irow)
          {
            auto ib=irow/ellpack_size ;
            auto il=irow%ellpack_size ;
            std::cout<<"MAT["<<irow<<","<<ib<<","<<il<<"]:";
            for(int k=kcol_acc[ib];k<kcol_acc[ib+1];++k)
            {
                for(int i=0;i<N;++i)
                  for(int j=0;j<N;++j)
                    std::cout<<h_acc[(k*NxN+i*N+j)*ellpack_size+il]<<",";
                std::cout<<std::endl;
            }
          }
        }*/
      }
      else
      {
        /*
        alien_info([&] {
           auto h_kcol = internal_profile->kcol() ;
           auto cols = internal_profile->cols() ;
           for(int irow=0;irow<nrows;++irow)
           {
             cout()<<"ROW["<<irow<<"]:";
             for(int k=h_kcol[irow];k<h_kcol[irow]+local_row_size[irow];++k)
             {
                cout()<<"\t COL "<<cols[k];
                for(int i=0;i<N;++i)
                  for(int j=0;j<N;++j)
                     cout()<<"\t\t MAT["<<i<<" "<<j<<"] "<<m_h_csr_values[k*NxN+i*N+j];
             }
           }
        });*/
        ValueBufferType values_buffer(m_h_csr_values.data(), sycl::range<1>(nnz*NxN));
        IndexBufferType lrowsize_buffer(local_row_size, sycl::range<1>(nrows));
        // COMPUTE COLS
        // clang-format off
        queue.submit([&](sycl::handler& cgh)
                     {
                       auto access_kcol_buffer      = internal_profile->getKCol().template get_access<sycl::access::mode::read>(cgh);
                       auto access_lrowsize_buffer  = lrowsize_buffer.template get_access<sycl::access::mode::read>(cgh);

                       auto access_block_row_offset = internal_profile->getBlockRowOffset().template get_access<sycl::access::mode::read>(cgh);
                       auto access_values_buffer    = values_buffer.template get_access<sycl::access::mode::read>(cgh);
                       auto access_block_values     = m_values.template get_access<sycl::access::mode::read_write>(cgh);

                       //cgh.parallel_for<class vector_axpy>(sycl::nd_range<1>{sycl::range<1>{total_threads},sycl::range<1>{ellpack_size}},[=](sycl::nd_item<1> item_id)
                       cgh.parallel_for<class set_block_matrix_values2>(
                           sycl::range<1>{total_threads},
                           [=] (sycl::item<1> item_id)
                           {
                             auto id = item_id.get_id(0);
                             //auto local_id  = item_id.get_local_id(0);
                             //auto block_id  = item_id.get_group(0) ;
                             //auto global_id = item_id.get_global_id(0);

                             for (auto i = id; i < nrows; i += item_id.get_range()[0])
                             {
                                auto block_id = i/pack_size ;
                                auto local_id = i%pack_size ;

                                auto begin              = access_kcol_buffer[i] ;
                                auto lrow_size          = access_lrowsize_buffer[i] ;
                                auto end                = begin + lrow_size ;

                                auto block_row_offset   = access_block_row_offset[block_id];
                                auto block_row_size     = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;

                                for(int k=0;k<lrow_size;++k)
                                {
                                  for(int i=0;i<N;++i)
                                    for(int j=0;j<N;++j)
                                    {
                                      access_block_values[((block_row_offset+k)*NxN+i*N+j)*pack_size+local_id] = access_values_buffer[(begin+k)*NxN+i*N+j] ;
                                    }
                                }
                                for(int k=lrow_size;k<block_row_size;++k)
                                {
                                  for(int i=0;i<N;++i)
                                    for(int j=0;j<N;++j)
                                    {
                                      access_block_values[((block_row_offset+k)*NxN+i*N+j)*pack_size+local_id] = 0. ;
                                    }
                                }
                             }
                          });
                     });


        auto interface_nrows = m_ext_profile->getNRows();
        auto ext_nnz         = m_ext_profile->getNnz();
        auto ext_block_nnz   = m_ext_profile->getBlockNnz();

        auto ext_internal_profile  = m_ext_profile->internal();
        auto& ext_kcol             = ext_internal_profile->getKCol();
        auto& ext_block_row_offset = ext_internal_profile->getBlockRowOffset();
        auto& ext_block_cols       = ext_internal_profile->getBlockCols();
        //m_h_ext_values.resize(ext_block_nnz) ;
        m_ext_values.reset(new ValueBufferType(ext_block_nnz * ellpack_size * NxN)) ;
        {
          ValueBufferType ext_csr_values_buffer(m_h_csr_ext_values.data(), sycl::range<1>(ext_nnz * NxN));
          queue.submit([&](sycl::handler& cgh)
                       {
                         auto access_kcol_buffer      = ext_kcol.template get_access<sycl::access::mode::read>(cgh);
                         auto access_block_row_offset = ext_block_row_offset.template get_access<sycl::access::mode::read>(cgh);
                         auto access_values_buffer    = ext_csr_values_buffer.template get_access<sycl::access::mode::read>(cgh);
                         //auto access_block_values     = m_ext_values->template get_access<sycl::access::mode::read_write>(cgh);
                         auto access_block_values     = sycl::accessor { *m_ext_values, cgh, sycl::write_only, sycl::property::no_init{}};

                         cgh.parallel_for<class set_matrix_values3>(
                             sycl::range<1>{total_threads},
                             [=] (sycl::item<1> item_id)
                             {
                               auto id = item_id.get_id(0);

                               for (auto i = id; i < interface_nrows; i += item_id.get_range()[0])
                               {
                                  auto block_id        = i/pack_size ;
                                  auto local_id        = i%pack_size ;
                                  auto begin           = access_kcol_buffer[i] ;
                                  auto end             = access_kcol_buffer[i+1] ;
                                  auto row_size        = end - begin ;

                                  int block_row_offset = access_block_row_offset[block_id] ;
                                  auto block_row_size  = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;

                                  for(int k=0;k<row_size;++k)
                                  {
                                    for(int i=0;i<N;++i)
                                      for(int j=0;j<N;++j)
                                      {
                                        access_block_values[((block_row_offset+k)*NxN+i*N+j)*pack_size+local_id] = access_values_buffer[(begin+k)*NxN+i*N+j] ;
                                      }
                                  }
                                  for(int k=row_size;k<block_row_size;++k)
                                  {
                                    for(int i=0;i<N;++i)
                                      for(int j=0;j<N;++j)
                                      {
                                        access_block_values[((block_row_offset+k)*NxN+i*N+j)*pack_size+local_id] = 0 ;
                                      }
                                  }
                               }
                            });
                         }).wait() ;
          // clang-format on
        }
        /*
        {
            sycl::host_accessor<ValueT, 1, sycl::access::mode::read> h_acc(*m_ext_values);
            sycl::host_accessor<int, 1, sycl::access::mode::read> kcol_acc(ext_block_row_offset);
            sycl::host_accessor<int, 1, sycl::access::mode::read> cols_acc(ext_block_cols);

            alien_info([&] {
              for(int i=0;i<interface_nrows;++i)
              {
                auto ib = i / pack_size ;
                auto il = i % pack_size ;
                cout()<<"EXT MAT["<<i<<","<<ib<<","<<il<<"]:";
                for(int k=kcol_acc[ib];k<kcol_acc[ib+1];++k)
                {
                  cout()<<"\t K"<<k<<" "<<cols_acc[k*pack_size+il];
                  for(int i=0;i<N;++i)
                    for(int j=0;j<N;++j)
                      cout()<<"\t\t"<<h_acc[(k*NxN+i*N+j)*pack_size+il];
                  //std::cout<<std::endl;
                }
              }
            });
        }*/
        m_values_is_update = true;
      }
    }
    return true;
  }

  template <typename ValueT, int EllpackSize>
  bool MatrixInternal<ValueT, EllpackSize>::setMatrixValues(ValueBufferType& values_buffer)
  {
    //alien_debug([&] { cout() << "SYCLMatrix setMatrixValues "; });
    ALIEN_MEM_TRACE("MatrixInternal::setMatrixValues-start");
    auto env = SYCLEnv::instance();
    auto& queue = env->internal()->queue();
    auto num_groups = env->internal()->maxNumGroups();
    auto max_work_group_size = env->internal()->maxWorkGroupSize();
    auto total_threads = num_groups * ellpack_size;

    int NxN = this->m_NxN;

    auto nrows = m_profile->getNRows();
    auto nnz = m_profile->getNnz();
    auto block_nnz = m_profile->getBlockNnz();

    auto internal_profile = m_profile->internal();
    auto& kcol = internal_profile->getKCol();
    auto& block_row_offset = internal_profile->getBlockRowOffset();

    auto local_row_size = m_profile->localRowSize();
    if (local_row_size == nullptr)
    {
      //ValueBufferType values_buffer(m_h_csr_values.data(), sycl::range<1>(nnz));
      // COMPUTE COLS
      // clang-format off
        queue.submit([&](sycl::handler& cgh)
                     {
                       auto access_kcol_buffer      = internal_profile->getKCol().template get_access<sycl::access::mode::read>(cgh);
                       auto access_block_row_offset = internal_profile->getBlockRowOffset().template get_access<sycl::access::mode::read>(cgh);
                       auto access_values_buffer    = values_buffer.template get_access<sycl::access::mode::read>(cgh);
                       auto access_block_values     = m_values.template get_access<sycl::access::mode::read_write>(cgh);

                       //cgh.parallel_for<class vector_axpy>(sycl::nd_range<1>{sycl::range<1>{total_threads},sycl::range<1>{ellpack_size}},[=](sycl::nd_item<1> item_id)
                       cgh.parallel_for<class set_matrix_values4>(sycl::range<1>{total_threads},
                                                             [=] (sycl::item<1> item_id)
                                                             {
                                                               auto id = item_id.get_id(0);
                                                               //auto local_id  = item_id.get_local_id(0);
                                                               //auto block_id  = item_id.get_group(0) ;
                                                               //auto global_id = item_id.get_global_id(0);

                                                               for (auto i = id; i < nrows; i += item_id.get_range()[0])
                                                               {
                                                                  auto block_id = i/ellpack_size ;
                                                                  auto local_id = i%ellpack_size ;

                                                                  auto begin              = access_kcol_buffer[i] ;
                                                                  auto end                = access_kcol_buffer[i+1] ;
                                                                  auto row_size           = end - begin ;

                                                                  int block_row_offset   = access_block_row_offset[block_id]*ellpack_size*NxN ;
                                                                  auto block_row_size    = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;

                                                                  for(int k=begin*NxN;k<end*NxN;++k)
                                                                  {
                                                                    access_block_values[block_row_offset+(k-begin*NxN)*ellpack_size+local_id] = access_values_buffer[k] ;
                                                                  }
                                                                  for(int k=row_size*NxN;k<block_row_size*NxN;++k)
                                                                  {
                                                                    access_block_values[block_row_offset+k*ellpack_size+local_id] = 0 ;
                                                                  }
                                                               }
                                                            });
                     }) ;
      // clang-format on
      m_values_is_update = true;
    }
    else
    {
      //ValueBufferType values_buffer(m_h_csr_values.data(), sycl::range<1>(nnz));
      IndexBufferType lrowsize_buffer(local_row_size, sycl::range<1>(nrows));

      // COMPUTE COLS
      // clang-format off
      queue.submit([&](sycl::handler& cgh)
                   {
                     auto access_kcol_buffer      = internal_profile->getKCol().template get_access<sycl::access::mode::read>(cgh);
                     auto access_lrowsize_buffer  = lrowsize_buffer.template get_access<sycl::access::mode::read>(cgh);

                     auto access_block_row_offset = internal_profile->getBlockRowOffset().template get_access<sycl::access::mode::read>(cgh);
                     auto access_values_buffer    = values_buffer.template get_access<sycl::access::mode::read>(cgh);
                     auto access_block_values     = m_values.template get_access<sycl::access::mode::read_write>(cgh);

                     //cgh.parallel_for<class vector_axpy>(sycl::nd_range<1>{sycl::range<1>{total_threads},sycl::range<1>{ellpack_size}},[=](sycl::nd_item<1> item_id)
                     cgh.parallel_for<class set_matrix_values5>(sycl::range<1>{total_threads},
                                                           [=] (sycl::item<1> item_id)
                                                           {
                                                             auto id = item_id.get_id(0);
                                                             //auto local_id  = item_id.get_local_id(0);
                                                             //auto block_id  = item_id.get_group(0) ;
                                                             //auto global_id = item_id.get_global_id(0);

                                                             for (auto i = id; i < nrows; i += item_id.get_range()[0])
                                                             {
                                                                auto block_id = i/ellpack_size ;
                                                                auto local_id = i%ellpack_size ;

                                                                auto begin              = access_kcol_buffer[i] ;
                                                                auto lrow_size          = access_lrowsize_buffer[i] ;
                                                                auto end                = begin + lrow_size ;

                                                                int block_row_offset   = access_block_row_offset[block_id]*ellpack_size*NxN ;
                                                                auto block_row_size    = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;

                                                                for(int k=begin*NxN;k<end*NxN;++k)
                                                                {
                                                                  access_block_values[block_row_offset+(k-begin*NxN)*ellpack_size+local_id] = access_values_buffer[k] ;
                                                                }
                                                                for(int k=lrow_size*NxN;k<block_row_size*NxN;++k)
                                                                {
                                                                  access_block_values[block_row_offset+k*ellpack_size+local_id] = 0 ;
                                                                }
                                                             }
                                                          });
                   }) ;
      auto kcol            = m_profile->kcol() ;
      auto local_row_size  = m_profile->localRowSize() ;

      auto interface_nrows = m_ext_profile->getNRows();
      auto ext_nnz         = m_ext_profile->getNnz();
      auto ext_block_nnz   = m_ext_profile->getBlockNnz();

      auto ext_internal_profile  = m_ext_profile->internal();
      auto& ext_kcol             = ext_internal_profile->getKCol();
      auto& ext_block_row_offset = ext_internal_profile->getBlockRowOffset();
      //m_h_ext_values.resize(ext_block_nnz) ;
      m_ext_values.reset(new ValueBufferType(ext_block_nnz * ellpack_size * NxN)) ;

      // EXTRACT EXTERNAL PROFILE
      {
        ValueBufferType ext_csr_values_buffer(m_h_csr_ext_values.data(), sycl::range<1>(ext_nnz * NxN));

        std::vector<Integer> h_local_row_offset(interface_nrows+1) ;
        {
          Integer offset = 0 ;
          for(std::size_t i=0;i<interface_nrows;++i)
          {
            h_local_row_offset[i] = offset ;
            offset += local_row_size[i] ;
          }
          h_local_row_offset[interface_nrows] = offset ;
        }
        IndexBufferType local_row_offset(h_local_row_offset.data(),sycl::range<1>(interface_nrows+1)) ;

        queue.submit([&](sycl::handler& cgh)
                     {
                        auto access_kcol              = internal_profile->getKCol().template get_access<sycl::access::mode::read>(cgh);
                        auto access_interface_row_ids = m_interface_row_ids->template get_access<sycl::access::mode::read>(cgh);
                        auto access_local_row_size    = lrowsize_buffer.template get_access<sycl::access::mode::read>(cgh);
                        auto access_local_row_offset  = local_row_offset.template get_access<sycl::access::mode::read>(cgh);
                        auto access_csr_values        = values_buffer.template get_access<sycl::access::mode::read>(cgh);
                        auto access_ext_csr_values    = ext_csr_values_buffer.template get_access<sycl::access::mode::read_write>(cgh);
                        cgh.parallel_for<class set_matrix_values6>(sycl::range<1>{total_threads},
                                                                     [=] (sycl::item<1> item_id)
                                                                     {
                                                                        auto id = item_id.get_id(0);
                                                                        for (auto i = id; i < interface_nrows; i += item_id.get_range()[0])
                                                                        {
                                                                            Integer jcol = access_local_row_offset[i] ;
                                                                            for (int k = (access_kcol[i] + access_local_row_size[i])*NxN; k < access_kcol[i + 1] * NxN; ++k)
                                                                                access_ext_csr_values[jcol++] = access_csr_values[k];
                                                                        }
                                                                     });
                     }).wait() ;

        queue.submit([&](sycl::handler& cgh)
                     {
                       auto access_kcol_buffer      = ext_kcol.template get_access<sycl::access::mode::read>(cgh);
                       auto access_block_row_offset = ext_block_row_offset.template get_access<sycl::access::mode::read>(cgh);
                       auto access_values_buffer    = ext_csr_values_buffer.template get_access<sycl::access::mode::read>(cgh);
                       //auto access_block_values     = m_ext_values->template get_access<sycl::access::mode::read_write>(cgh);
                       auto access_block_values     = sycl::accessor { *m_ext_values, cgh, sycl::write_only, sycl::property::no_init{}};

                       cgh.parallel_for<class set_matrix_values7>(sycl::range<1>{total_threads},
                                                                   [=] (sycl::item<1> item_id)
                                                                   {
                                                                     auto id = item_id.get_id(0);

                                                                     for (auto i = id; i < interface_nrows; i += item_id.get_range()[0])
                                                                     {
                                                                        auto block_id = i/ellpack_size ;
                                                                        auto local_id = i%ellpack_size ;
                                                                        auto begin              = access_kcol_buffer[i] ;
                                                                        auto end                = access_kcol_buffer[i+1] ;
                                                                        auto row_size           = end - begin ;

                                                                        int block_row_offset   = access_block_row_offset[block_id]*ellpack_size*NxN ;
                                                                        auto block_row_size    = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;

                                                                        for(int k=begin*NxN;k<end*NxN;++k)
                                                                        {
                                                                          access_block_values[block_row_offset+(k-begin*NxN)*ellpack_size+local_id] = access_values_buffer[k] ;
                                                                        }
                                                                        for(int k=row_size*NxN;k<block_row_size*NxN;++k)
                                                                        {
                                                                          access_block_values[block_row_offset+k*ellpack_size+local_id] = 0 ;
                                                                        }
                                                                     }
                                                                  });
                       }).wait() ;
        // clang-format on
      }
      m_values_is_update = true;
    }

    ALIEN_MEM_TRACE("MatrixInternal::setMatrixValues-end");
    return true;
  }

  template <typename ValueT, int EllpackSize>
  bool MatrixInternal<ValueT, EllpackSize>::setMatrixValues(ValueBufferType& values_buffer,
                                                            ValueBufferType& ext_values_buffer)
  {
    //alien_debug([&] { cout() << "SYCLMatrix setMatrixValues "; });
    ALIEN_MEM_TRACE("MatrixInternal::setMatrixValues-start");
    auto env = SYCLEnv::instance();
    auto& queue = env->internal()->queue();
    auto num_groups = env->internal()->maxNumGroups();
    auto max_work_group_size = env->internal()->maxWorkGroupSize();
    auto total_threads = num_groups * ellpack_size;

    int NxN = this->m_NxN;

    auto nrows = m_profile->getNRows();
    auto nnz = m_profile->getNnz();
    auto block_nnz = m_profile->getBlockNnz();

    auto internal_profile = m_profile->internal();
    auto& kcol = internal_profile->getKCol();
    auto& block_row_offset = internal_profile->getBlockRowOffset();

    auto local_row_size = m_profile->localRowSize();
    if (local_row_size == nullptr)
    {
      //ValueBufferType values_buffer(m_h_csr_values.data(), sycl::range<1>(nnz));
      // COMPUTE COLS
      // clang-format off
        queue.submit([&](sycl::handler& cgh)
                     {
                       auto access_kcol_buffer      = internal_profile->getKCol().template get_access<sycl::access::mode::read>(cgh);
                       auto access_block_row_offset = internal_profile->getBlockRowOffset().template get_access<sycl::access::mode::read>(cgh);
                       auto access_values_buffer    = values_buffer.template get_access<sycl::access::mode::read>(cgh);
                       auto access_block_values     = m_values.template get_access<sycl::access::mode::read_write>(cgh);

                       //cgh.parallel_for<class vector_axpy>(sycl::nd_range<1>{sycl::range<1>{total_threads},sycl::range<1>{ellpack_size}},[=](sycl::nd_item<1> item_id)
                       cgh.parallel_for<class set_matrix_values4>(sycl::range<1>{total_threads},
                                                             [=] (sycl::item<1> item_id)
                                                             {
                                                               auto id = item_id.get_id(0);
                                                               //auto local_id  = item_id.get_local_id(0);
                                                               //auto block_id  = item_id.get_group(0) ;
                                                               //auto global_id = item_id.get_global_id(0);

                                                               for (auto i = id; i < nrows; i += item_id.get_range()[0])
                                                               {
                                                                  auto block_id = i/ellpack_size ;
                                                                  auto local_id = i%ellpack_size ;

                                                                  auto begin              = access_kcol_buffer[i] ;
                                                                  auto end                = access_kcol_buffer[i+1] ;
                                                                  auto row_size           = end - begin ;

                                                                  int block_row_offset   = access_block_row_offset[block_id]*ellpack_size*NxN ;
                                                                  auto block_row_size    = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;

                                                                  for(int k=begin*NxN;k<end*NxN;++k)
                                                                  {
                                                                    access_block_values[block_row_offset+(k-begin*NxN)*ellpack_size+local_id] = access_values_buffer[k] ;
                                                                  }
                                                                  for(int k=row_size*NxN;k<block_row_size*NxN;++k)
                                                                  {
                                                                    access_block_values[block_row_offset+k*ellpack_size+local_id] = 0 ;
                                                                  }
                                                               }
                                                            });
                     }) ;
      // clang-format on
      m_values_is_update = true;
    }
    else
    {
      //ValueBufferType values_buffer(m_h_csr_values.data(), sycl::range<1>(nnz));
      IndexBufferType lrowsize_buffer(local_row_size, sycl::range<1>(nrows));

      // COMPUTE COLS
      // clang-format off
      queue.submit([&](sycl::handler& cgh)
                   {
                     auto access_kcol_buffer      = internal_profile->getKCol().template get_access<sycl::access::mode::read>(cgh);
                     auto access_lrowsize_buffer  = lrowsize_buffer.template get_access<sycl::access::mode::read>(cgh);

                     auto access_block_row_offset = internal_profile->getBlockRowOffset().template get_access<sycl::access::mode::read>(cgh);
                     auto access_values_buffer    = values_buffer.template get_access<sycl::access::mode::read>(cgh);
                     auto access_block_values     = m_values.template get_access<sycl::access::mode::read_write>(cgh);

                     //cgh.parallel_for<class vector_axpy>(sycl::nd_range<1>{sycl::range<1>{total_threads},sycl::range<1>{ellpack_size}},[=](sycl::nd_item<1> item_id)
                     cgh.parallel_for<class set_matrix_values5>(sycl::range<1>{total_threads},
                                                           [=] (sycl::item<1> item_id)
                                                           {
                                                             auto id = item_id.get_id(0);
                                                             //auto local_id  = item_id.get_local_id(0);
                                                             //auto block_id  = item_id.get_group(0) ;
                                                             //auto global_id = item_id.get_global_id(0);

                                                             for (auto i = id; i < nrows; i += item_id.get_range()[0])
                                                             {
                                                                auto block_id = i/ellpack_size ;
                                                                auto local_id = i%ellpack_size ;

                                                                auto begin              = access_kcol_buffer[i] ;
                                                                auto lrow_size          = access_lrowsize_buffer[i] ;
                                                                auto end                = begin + lrow_size ;

                                                                int block_row_offset   = access_block_row_offset[block_id]*ellpack_size*NxN ;
                                                                auto block_row_size    = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;

                                                                for(int k=begin*NxN;k<end*NxN;++k)
                                                                {
                                                                  access_block_values[block_row_offset+(k-begin*NxN)*ellpack_size+local_id] = access_values_buffer[k] ;
                                                                }
                                                                for(int k=lrow_size*NxN;k<block_row_size*NxN;++k)
                                                                {
                                                                  access_block_values[block_row_offset+k*ellpack_size+local_id] = 0 ;
                                                                }
                                                             }
                                                          });
                   }) ;
      auto kcol            = m_profile->kcol() ;
      auto local_row_size  = m_profile->localRowSize() ;

      auto interface_nrows = m_ext_profile->getNRows();
      auto ext_nnz         = m_ext_profile->getNnz();
      auto ext_block_nnz   = m_ext_profile->getBlockNnz();

      auto ext_internal_profile  = m_ext_profile->internal();
      auto& ext_kcol             = ext_internal_profile->getKCol();
      auto& ext_block_row_offset = ext_internal_profile->getBlockRowOffset();
      //m_h_ext_values.resize(ext_block_nnz) ;
      m_ext_values.reset(new ValueBufferType(ext_block_nnz * ellpack_size * NxN)) ;

      // EXTRACT EXTERNAL PROFILE
      {
        ValueBufferType ext_csr_values_buffer(m_h_csr_ext_values.data(), sycl::range<1>(ext_nnz * NxN));

        std::vector<Integer> h_local_row_offset(interface_nrows+1) ;
        {
          Integer offset = 0 ;
          for(std::size_t i=0;i<interface_nrows;++i)
          {
            h_local_row_offset[i] = offset ;
            offset += local_row_size[i] ;
          }
          h_local_row_offset[interface_nrows] = offset ;
        }
        IndexBufferType local_row_offset(h_local_row_offset.data(),sycl::range<1>(interface_nrows+1)) ;

        queue.submit([&](sycl::handler& cgh)
                     {
                        auto access_kcol              = internal_profile->getKCol().template get_access<sycl::access::mode::read>(cgh);
                        auto access_interface_row_ids = m_interface_row_ids->template get_access<sycl::access::mode::read>(cgh);
                        auto access_local_row_size    = lrowsize_buffer.template get_access<sycl::access::mode::read>(cgh);
                        auto access_local_row_offset  = local_row_offset.template get_access<sycl::access::mode::read>(cgh);
                        auto access_csr_values        = values_buffer.template get_access<sycl::access::mode::read>(cgh);
                        auto access_ext_csr_values    = ext_csr_values_buffer.template get_access<sycl::access::mode::read_write>(cgh);
                        cgh.parallel_for<class set_matrix_values6>(sycl::range<1>{total_threads},
                                                                     [=] (sycl::item<1> item_id)
                                                                     {
                                                                        auto id = item_id.get_id(0);
                                                                        for (auto i = id; i < interface_nrows; i += item_id.get_range()[0])
                                                                        {
                                                                            Integer jcol = access_local_row_offset[i] ;
                                                                            for (int k = (access_kcol[i] + access_local_row_size[i])*NxN; k < access_kcol[i + 1] * NxN; ++k)
                                                                                access_ext_csr_values[jcol++] = access_csr_values[k];
                                                                        }
                                                                     });
                     }).wait() ;

        queue.submit([&](sycl::handler& cgh)
                     {
                       auto access_kcol_buffer      = ext_kcol.template get_access<sycl::access::mode::read>(cgh);
                       auto access_block_row_offset = ext_block_row_offset.template get_access<sycl::access::mode::read>(cgh);
                       auto access_values_buffer    = ext_csr_values_buffer.template get_access<sycl::access::mode::read>(cgh);
                       //auto access_block_values     = m_ext_values->template get_access<sycl::access::mode::read_write>(cgh);
                       auto access_block_values     = sycl::accessor { *m_ext_values, cgh, sycl::write_only, sycl::property::no_init{}};

                       cgh.parallel_for<class set_matrix_values7>(sycl::range<1>{total_threads},
                                                                   [=] (sycl::item<1> item_id)
                                                                   {
                                                                     auto id = item_id.get_id(0);

                                                                     for (auto i = id; i < interface_nrows; i += item_id.get_range()[0])
                                                                     {
                                                                        auto block_id = i/ellpack_size ;
                                                                        auto local_id = i%ellpack_size ;
                                                                        auto begin              = access_kcol_buffer[i] ;
                                                                        auto end                = access_kcol_buffer[i+1] ;
                                                                        auto row_size           = end - begin ;

                                                                        int block_row_offset   = access_block_row_offset[block_id]*ellpack_size*NxN ;
                                                                        auto block_row_size    = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;

                                                                        for(int k=begin*NxN;k<end*NxN;++k)
                                                                        {
                                                                          access_block_values[block_row_offset+(k-begin*NxN)*ellpack_size+local_id] = access_values_buffer[k] ;
                                                                        }
                                                                        for(int k=row_size*NxN;k<block_row_size*NxN;++k)
                                                                        {
                                                                          access_block_values[block_row_offset+k*ellpack_size+local_id] = 0 ;
                                                                        }
                                                                     }
                                                                  });
                       }).wait() ;
        // clang-format on
      }
      m_values_is_update = true;
    }

    ALIEN_MEM_TRACE("MatrixInternal::setMatrixValues-end");
    return true;
  }

  template <typename ValueT, int EllpackSize>
  bool MatrixInternal<ValueT, EllpackSize>::setMatrixValues(ValueT const* values, bool only_host)
  {
    //alien_debug([&] { cout() << "SYCLMatrix setMatrixValues " << only_host; });
    ALIEN_MEM_TRACE("MatrixInternal::setMatrixValues-start");

    int NxN = this->m_NxN;

    auto nnz = m_profile->getNnz();
    m_h_csr_values.resize(nnz*NxN);
    std::copy(values, values + nnz*NxN, m_h_csr_values.begin());
    if (m_ext_profile) {
      // clang-format off
      auto kcol            = m_profile->kcol() ;
      auto local_row_size  = m_profile->localRowSize() ;

      auto interface_nrows = m_ext_profile->getNRows() ;
      auto ext_nnz         = m_ext_profile->getNnz();
      // clang-format on

      m_h_csr_ext_values.resize(ext_nnz*NxN);

      // EXTRACT EXTERNAL PROFILE
      {
        int jcol = 0;
        for (std::size_t i = 0; i < interface_nrows; ++i) {
          auto id = m_h_interface_row_ids[i];
          for (int k = (kcol[id] + local_row_size[id])*NxN; k < kcol[id + 1]*NxN; ++k) {
            m_h_csr_ext_values[jcol++] = values[k];
          }
        }
      }
    }
    if (only_host) {
      m_values_is_update = false;
    }
    else {
      setMatrixValuesFromHost();
      m_values_is_update = true;
    }

    ALIEN_MEM_TRACE("MatrixInternal::setMatrixValues-end");
    return true;
  }

  template <typename ValueT, int EllpackSize>
  bool MatrixInternal<ValueT, EllpackSize>::copy(std::size_t nb_blocks,
                                                 int block_size,
                                                 ValueBufferType& values_buffer,
                                                 int rhs_block_size)
  {
    ALIEN_MEM_TRACE("MatrixInternal::copy-start");
    auto env = SYCLEnv::instance();
    auto& queue = env->internal()->queue();
    auto num_groups = env->internal()->maxNumGroups();
    auto max_work_group_size = env->internal()->maxWorkGroupSize();
    auto total_threads = num_groups * ellpack_size;

    int pack_size  = ellpack_size;
    int N1         = block_size ;
    int N1xN1      = N1*N1 ;
    int N2         = rhs_block_size ;
    int N2xN2      = N2*N2 ;
    auto nrows     = m_profile->getNRows();
    auto nnz       = m_profile->getNnz();
    auto block_nnz = m_profile->getBlockNnz();

    auto internal_profile  = m_profile->internal();
    auto& kcol             = internal_profile->getKCol();
    auto& block_row_offset = internal_profile->getBlockRowOffset();

    auto local_row_size    = m_profile->localRowSize();
    if (local_row_size == nullptr)
    {
      //ValueBufferType values_buffer(m_h_csr_values.data(), sycl::range<1>(nnz));
      // COMPUTE COLS
      // clang-format off
        queue.submit([&](sycl::handler& cgh)
                     {
                       auto access_kcol_buffer      = internal_profile->getKCol().template get_access<sycl::access::mode::read>(cgh);
                       auto access_block_row_offset = internal_profile->getBlockRowOffset().template get_access<sycl::access::mode::read>(cgh);
                       auto access_values_buffer    = values_buffer.template get_access<sycl::access::mode::read>(cgh);
                       auto access_block_values     = m_values.template get_access<sycl::access::mode::read_write>(cgh);

                       //cgh.parallel_for<class vector_axpy>(sycl::nd_range<1>{sycl::range<1>{total_threads},sycl::range<1>{ellpack_size}},[=](sycl::nd_item<1> item_id)
                       cgh.parallel_for<class set_matrix_values4>(
                           sycl::range<1>{total_threads},
                           [=] (sycl::item<1> item_id)
                           {
                             auto id = item_id.get_id(0);
                             //auto local_id  = item_id.get_local_id(0);
                             //auto block_id  = item_id.get_group(0) ;
                             //auto global_id = item_id.get_global_id(0);

                             for (auto i = id; i < nrows; i += item_id.get_range()[0])
                             {
                                auto block_id = i/pack_size ;
                                auto local_id = i%pack_size ;

                                auto begin              = access_block_row_offset[block_id] ;
                                auto end                = access_block_row_offset[block_id+1] ;

                                for(int k=begin;k<end;++k)
                                {
                                  for(int i=0;i<N1;++i)
                                    for(int j=0;j<N1;++j)
                                      access_block_values[(k*N1xN1 +i*N1+j)*pack_size+local_id] = access_values_buffer[(k*N2xN2+i*N2+j)*pack_size+local_id] ;
                                }
                             }
                          });
                     }) ;
      // clang-format on
    }
    else
    {
      //ValueBufferType values_buffer(m_h_csr_values.data(), sycl::range<1>(nnz));
      IndexBufferType lrowsize_buffer(local_row_size, sycl::range<1>(nrows));

      // COMPUTE COLS
      // clang-format off
      queue.submit([&](sycl::handler& cgh)
                   {
                     auto access_kcol_buffer      = internal_profile->getKCol().template get_access<sycl::access::mode::read>(cgh);
                     auto access_lrowsize_buffer  = lrowsize_buffer.template get_access<sycl::access::mode::read>(cgh);

                     auto access_block_row_offset = internal_profile->getBlockRowOffset().template get_access<sycl::access::mode::read>(cgh);
                     auto access_values_buffer    = values_buffer.template get_access<sycl::access::mode::read>(cgh);
                     auto access_block_values     = m_values.template get_access<sycl::access::mode::read_write>(cgh);

                     //cgh.parallel_for<class vector_axpy>(sycl::nd_range<1>{sycl::range<1>{total_threads},sycl::range<1>{ellpack_size}},[=](sycl::nd_item<1> item_id)
                     cgh.parallel_for<class set_matrix_values5>(
                         sycl::range<1>{total_threads},
                         [=] (sycl::item<1> item_id)
                         {
                           auto id = item_id.get_id(0);
                           //auto local_id  = item_id.get_local_id(0);
                           //auto block_id  = item_id.get_group(0) ;
                           //auto global_id = item_id.get_global_id(0);

                           for (auto i = id; i < nrows; i += item_id.get_range()[0])
                           {
                              auto block_id = i/pack_size ;
                              auto local_id = i%pack_size ;


                              int block_row_offset   = access_block_row_offset[block_id] ;

                              auto begin              = access_block_row_offset[block_id] ;
                              auto end                = access_block_row_offset[block_id+1] ;
                              auto lrow_size          = access_lrowsize_buffer[i] ;

                              for(int k=begin;k<begin+lrow_size;++k)
                              {
                                for(int i=0;i<N1;++i)
                                  for(int j=0;j<N1;++j)
                                    access_block_values[(k*N1xN1 +i*N1+j)*pack_size+local_id] = access_values_buffer[(k*N2xN2+i*N2+j)*pack_size+local_id] ;
                              }
                              for(int k=begin+lrow_size;k<end;++k)
                              {
                                for(int i=0;i<N1;++i)
                                  for(int j=0;j<N1;++j)
                                    access_block_values[(k*N1xN1 +i*N1+j)*pack_size+local_id] = 0 ;
                              }
                           }
                        });
                   }) ;
      // clang-format on
    }
    m_values_is_update = true;

    ALIEN_MEM_TRACE("MatrixInternal::copy-end");
    return true;
  }

  template <typename ValueT, int EllpackSize>
  bool MatrixInternal<ValueT, EllpackSize>::copy(std::size_t nb_blocks,
                                                 int block_size,
                                                 ValueBufferType& values_buffer,
                                                 int rhs_block_size,
                                                 IndexBufferType& kcol,
                                                 IndexBufferType& cols,
                                                 IndexBufferType& p_bkcol,
                                                 IndexBufferType& parent_lids,
                                                 IndexBufferType& filter)
  {
    ALIEN_MEM_TRACE("MatrixInternal::copy-start");
    /*
    alien_info([&]{cout()<<"CXR COPY : "<<kcol.size()
                               <<" "<<cols.size()
                               <<" "<<p_bkcol.size()
                               <<" "<<parent_lids.size()
                               <<" "<<values_buffer.size()
                               <<" "<<m_values.size();});*/
    auto env = SYCLEnv::instance();
    auto& queue = env->internal()->queue();
    auto num_groups = env->internal()->maxNumGroups();
    auto max_work_group_size = env->internal()->maxWorkGroupSize();
    auto total_threads = num_groups * ellpack_size;

    int pack_size  = ellpack_size;
    int N1         = block_size ;
    int N1xN1      = N1*N1 ;
    int N2         = rhs_block_size ;
    int N2xN2      = N2*N2 ;
    auto nrows     = m_profile->getNRows();
    auto nnz       = m_profile->getNnz();
    auto block_nnz = m_profile->getBlockNnz();

    auto internal_profile  = m_profile->internal();
    auto& block_row_offset = internal_profile->getBlockRowOffset();
    auto& block_cols       = internal_profile->getBlockCols() ;
    alien_info(
        [&]
        { cout()<<" SIZES = "<<block_row_offset.size()
                        <<" "<<block_cols.size()
                        <<" "<<nnz
                        <<" "<<block_nnz;
        });

#ifdef PRINT_DEBUG_INFO
    {
      sycl::host_accessor<int, 1, sycl::access::mode::read> h_kcol(internal_profile->getKCol());
      sycl::host_accessor<int, 1, sycl::access::mode::read> h_plids(parent_lids);
      sycl::host_accessor<int, 1, sycl::access::mode::read> h_p_bkcol(p_bkcol);
      sycl::host_accessor<int, 1, sycl::access::mode::read> h_bkcol(block_row_offset);
      sycl::host_accessor<int, 1, sycl::access::mode::read> h_cols(block_cols);
      sycl::host_accessor<ValueT, 1, sycl::access::mode::read> h_values(values_buffer);
      alien_info(
         [&]
         {
            cout()<<"SYCL CXR COPY : "<<nrows<<" "<<nnz;
            for(std::size_t irow=0;irow<nrows;++irow)
            {
              auto b_id = irow / pack_size;
              auto lid  = irow % pack_size;
              auto bstart = h_bkcol[b_id] ;

              auto p_irow = h_plids[irow] ;
              auto p_b_id = p_irow / pack_size;
              auto p_lid  = p_irow % pack_size;
              auto start  = h_kcol[irow];
              auto end    = h_kcol[irow+1];
              cout()<<"MAT["<<irow<<","<<p_irow<<","<<end-start<<"]";
              for(int k=start;k<end;++k)
              {
                auto offset = (bstart + k -start)*pack_size+lid ;
                auto p_k = h_p_bkcol[k] ;
                cout()<<'\t'<<h_cols[offset]<<" "<<h_values[p_k*pack_size+p_lid]<<" ";
              }
              //std::cout<<std::endl ;
            }
         });
    }
#endif

    auto local_row_size    = m_profile->localRowSize();
    if (local_row_size == nullptr)
    {
      //ValueBufferType values_buffer(m_h_csr_values.data(), sycl::range<1>(nnz));
      // COMPUTE COLS
      // clang-format off
        queue.submit([&](sycl::handler& cgh)
                     {
                       auto access_parent_lids      = parent_lids.template get_access<sycl::access::mode::read>(cgh);
                       auto access_kcol_buffer      = kcol.template get_access<sycl::access::mode::read>(cgh);
                       auto access_cols_buffer      = cols.template get_access<sycl::access::mode::read>(cgh);
                       auto access_p_bkcol_buffer   = p_bkcol.template get_access<sycl::access::mode::read>(cgh);
                       auto access_block_row_offset = block_row_offset.template get_access<sycl::access::mode::read>(cgh);
                       auto access_block_cols       = block_cols.template get_access<sycl::access::mode::read_write>(cgh);
                       auto access_values_buffer    = values_buffer.template get_access<sycl::access::mode::read>(cgh);
                       auto access_block_values     = m_values.template get_access<sycl::access::mode::read_write>(cgh);

                       //cgh.parallel_for<class vector_axpy>(sycl::nd_range<1>{sycl::range<1>{total_threads},sycl::range<1>{ellpack_size}},[=](sycl::nd_item<1> item_id)
                       cgh.parallel_for<class internal_copy_values>(
                           sycl::range<1>{total_threads},
                           [=] (sycl::item<1> item_id)
                           {
                             auto id = item_id.get_id(0);

                             for (auto irow = id; irow < nrows; irow += item_id.get_range()[0])
                             {
                                auto block_id = irow / pack_size ;
                                auto local_id = irow % pack_size ;

                                auto p_irow     = access_parent_lids[irow] ;
                                auto p_block_id = p_irow / pack_size ;
                                auto p_local_id = p_irow % pack_size ;

                                auto begin    = access_kcol_buffer[irow] ;
                                auto end      = access_kcol_buffer[irow+1] ;
                                auto b_begin  = access_block_row_offset[block_id] ;
                                auto b_end    = access_block_row_offset[block_id+1] ;

                                auto bk      = b_begin;
                                for(int k=begin;k<end;++k)
                                {
                                  auto col_uid = access_cols_buffer[k] ;
                                  auto p_bkcol = access_p_bkcol_buffer[k] ;

                                  access_block_cols[bk*pack_size+local_id] = col_uid ;
                                  for(int i=0;i<N1;++i)
                                    for(int j=0;j<N1;++j)
                                      access_block_values[(bk*N1xN1 +i*N1+j)*pack_size+local_id] = access_values_buffer[(p_bkcol*N2xN2+i*N2+j)*pack_size+p_local_id] ;
                                  ++bk;
                                }
                                for(int k=bk;k<b_end;++k)
                                {
                                  access_block_cols[k*pack_size+local_id] = -1 ;
                                  for(int i=0;i<N1;++i)
                                    for(int j=0;j<N1;++j)
                                      access_block_values[(k*N1xN1 +i*N1+j)*pack_size+local_id] = 0.;
                                }
                             }
                          });
                     });
      // clang-format on
    }
    else
    {
      //ValueBufferType values_buffer(m_h_csr_values.data(), sycl::range<1>(nnz));
      IndexBufferType lrowsize_buffer(local_row_size, sycl::range<1>(nrows));

      // COMPUTE COLS
      // clang-format off
      queue.submit([&](sycl::handler& cgh)
                   {
                     auto access_kcol_buffer      = internal_profile->getKCol().template get_access<sycl::access::mode::read>(cgh);
                     auto access_lrowsize_buffer  = lrowsize_buffer.template get_access<sycl::access::mode::read>(cgh);

                     auto access_block_row_offset = internal_profile->getBlockRowOffset().template get_access<sycl::access::mode::read>(cgh);
                     auto access_values_buffer    = values_buffer.template get_access<sycl::access::mode::read>(cgh);
                     auto access_block_values     = m_values.template get_access<sycl::access::mode::read_write>(cgh);

                     //cgh.parallel_for<class vector_axpy>(sycl::nd_range<1>{sycl::range<1>{total_threads},sycl::range<1>{ellpack_size}},[=](sycl::nd_item<1> item_id)
                     cgh.parallel_for<class set_matrix_values5>(
                         sycl::range<1>{total_threads},
                         [=] (sycl::item<1> item_id)
                         {
                           auto id = item_id.get_id(0);
                           //auto local_id  = item_id.get_local_id(0);
                           //auto block_id  = item_id.get_group(0) ;
                           //auto global_id = item_id.get_global_id(0);

                           for (auto i = id; i < nrows; i += item_id.get_range()[0])
                           {
                              auto block_id = i/pack_size ;
                              auto local_id = i%pack_size ;


                              int block_row_offset   = access_block_row_offset[block_id] ;

                              auto begin              = access_block_row_offset[block_id] ;
                              auto end                = access_block_row_offset[block_id+1] ;
                              auto lrow_size          = access_lrowsize_buffer[i] ;

                              for(int k=begin;k<begin+lrow_size;++k)
                              {
                                for(int i=0;i<N1;++i)
                                  for(int j=0;j<N1;++j)
                                    access_block_values[(k*N1xN1 +i*N1+j)*pack_size+local_id] = access_values_buffer[(k*N2xN2+i*N2+j)*pack_size+local_id] ;
                              }
                              for(int k=begin+lrow_size;k<end;++k)
                              {
                                for(int i=0;i<N1;++i)
                                  for(int j=0;j<N1;++j)
                                    access_block_values[(k*N1xN1 +i*N1+j)*pack_size+local_id] = 0 ;
                              }
                           }
                        });
                   }) ;
      // clang-format on
    }
    m_values_is_update = true;

#ifdef PRINT_DEBUG_INFO
    {
      sycl::host_accessor<int, 1, sycl::access::mode::read> h_kcol(internal_profile->getKCol());
      sycl::host_accessor<int, 1, sycl::access::mode::read> h_bkcol(block_row_offset);
      sycl::host_accessor<int, 1, sycl::access::mode::read> h_cols(block_cols);
      sycl::host_accessor<ValueT, 1, sycl::access::mode::read> h_values(m_values);
      alien_info(
         [&]
         {
            cout()<<"SYCL CXR COPY : "<<nrows<<" "<<nnz;
            for(std::size_t irow=0;irow<nrows;++irow)
            {
              auto b_id = irow / pack_size;
              auto lid  = irow % pack_size;
              auto bstart = h_bkcol[b_id] ;
              auto start  = h_kcol[irow];
              auto end    = h_kcol[irow+1];
              cout()<<"MAT["<<irow<<","<<end-start<<"]";
              for(int k=start;k<end;++k)
              {
                auto offset = (bstart + k -start)*pack_size+lid ;
                cout()<<'\t'<<h_cols[offset]<<" "<<h_values[offset]<<" ";
              }
              //std::cout<<std::endl ;
            }
         });
    }
#endif

    ALIEN_MEM_TRACE("MatrixInternal::copy-end");
    return true;
  }


  template <typename ValueT, int EllpackSize>
  bool MatrixInternal<ValueT, EllpackSize>::copy(std::size_t nb_blocks,
                                                 int block_size,
                                                 ValueBufferType& values_buffer,
                                                 ValueBufferType& ext_values_buffer,
                                                 int rhs_block_size)
  {
    ALIEN_MEM_TRACE("MatrixInternal::copy-start");
    copy(nb_blocks,block_size,values_buffer,rhs_block_size) ;

    auto env = SYCLEnv::instance();
    auto& queue = env->internal()->queue();
    auto num_groups = env->internal()->maxNumGroups();
    auto max_work_group_size = env->internal()->maxWorkGroupSize();
    auto total_threads = num_groups * ellpack_size;

    int pack_size  = ellpack_size;
    int N1         = block_size ;
    int N1xN1      = N1*N1 ;
    int N2         = rhs_block_size ;
    int N2xN2      = N2*N2 ;
    auto nrows     = m_profile->getNRows();
    auto nnz       = m_profile->getNnz();
    auto block_nnz = m_profile->getBlockNnz();

    auto internal_profile  = m_profile->internal();
    auto& kcol             = internal_profile->getKCol();
    auto& block_row_offset = internal_profile->getBlockRowOffset();

    assert(m_ext_profile) ;
    auto interface_nrows   = m_ext_profile->getNRows();
    auto ext_nnz           = m_ext_profile->getNnz();
    auto ext_block_nnz     = m_ext_profile->getBlockNnz();
    auto ext_internal_profile  = m_ext_profile->internal();
    auto& ext_kcol             = ext_internal_profile->getKCol();
    auto& ext_block_row_offset = ext_internal_profile->getBlockRowOffset();
    auto& ext_block_cols       = ext_internal_profile->getBlockCols() ;

    //m_h_ext_values.resize(ext_block_nnz*N1xN1) ;
    m_ext_values.reset(new ValueBufferType(ext_block_nnz * N1xN1 * pack_size)) ;
    {
      queue.submit([&](sycl::handler& cgh)
                   {
                     auto access_block_row_offset  = ext_block_row_offset.template get_access<sycl::access::mode::read>(cgh);
                     auto access_ext_values_buffer = ext_values_buffer.template get_access<sycl::access::mode::read>(cgh);
                     auto access_ext_values        = sycl::accessor { *m_ext_values, cgh, sycl::write_only, sycl::property::no_init{}};

                     cgh.parallel_for<class set_matrix_ext_values3>(
                         sycl::range<1>{total_threads},
                         [=] (sycl::item<1> item_id)
                         {
                           auto id     = item_id.get_id(0);
                           auto stride = item_id.get_range()[0];
                           for (auto i = id; i < interface_nrows; i += stride)
                           {
                              auto block_id           = i / pack_size ;
                              auto local_id           = i % pack_size ;

                              auto begin              = access_block_row_offset[block_id] ;
                              auto end                = access_block_row_offset[block_id+1] ;

                              for(int k=begin;k<end;++k)
                              {
                                for(int i=0;i<N1;++i)
                                  for(int j=0;j<N1;++j)
                                    access_ext_values[(k*N1xN1 +i*N1+j)*pack_size+local_id] = access_ext_values_buffer[(k*N2xN2+i*N2+j)*pack_size+local_id] ;
                              }
                           }
                        });
                     }) ;
      // clang-format on
    }
    m_values_is_update = true;

    ALIEN_MEM_TRACE("MatrixInternal::copy-end");
    return true;
  }

  template <typename ValueT, int EllpackSize>
  bool MatrixInternal<ValueT, EllpackSize>::copy(std::size_t nb_blocks,
                                                 int block_size,
                                                 ValueBufferType& values_buffer,
                                                 ValueBufferType& ext_values_buffer,
                                                 int rhs_block_size,
                                                 IndexBufferType& kcol,
                                                 IndexBufferType& cols,
                                                 IndexBufferType& p_bkcol,
                                                 IndexBufferType& ext_kcol,
                                                 IndexBufferType& ext_cols,
                                                 IndexBufferType& p_ext_bkcol,
                                                 IndexBufferType& parent_lids,
                                                 IndexBufferType& filter)
  {
    ALIEN_MEM_TRACE("MatrixInternal::copy-start");
    copy(nb_blocks,block_size,values_buffer,rhs_block_size,kcol,cols,p_bkcol,parent_lids,filter) ;

    auto env = SYCLEnv::instance();
    auto& queue = env->internal()->queue();
    auto num_groups = env->internal()->maxNumGroups();
    auto max_work_group_size = env->internal()->maxWorkGroupSize();
    auto total_threads = num_groups * ellpack_size;

    int pack_size  = ellpack_size;
    int N1         = block_size ;
    int N1xN1      = N1*N1 ;
    int N2         = rhs_block_size ;
    int N2xN2      = N2*N2 ;
    auto nrows     = m_profile->getNRows();
    auto nnz       = m_profile->getNnz();
    auto block_nnz = m_profile->getBlockNnz();

    auto internal_profile  = m_profile->internal();
    auto& block_row_offset = internal_profile->getBlockRowOffset();

    assert(m_ext_profile) ;
    auto interface_nrows   = m_ext_profile->getNRows();
    auto ext_nnz           = m_ext_profile->getNnz();
    auto ext_block_nnz     = m_ext_profile->getBlockNnz();
    auto ext_internal_profile  = m_ext_profile->internal();
    auto& ext_block_row_offset = ext_internal_profile->getBlockRowOffset();
    auto& ext_block_cols       = ext_internal_profile->getBlockCols() ;

    //m_h_ext_values.resize(ext_block_nnz*N1xN1) ;
    m_ext_values.reset(new ValueBufferType(ext_block_nnz * N1xN1 * pack_size)) ;
    {
      queue.submit([&](sycl::handler& cgh)
                   {
                     auto access_block_row_offset  = ext_block_row_offset.template get_access<sycl::access::mode::read>(cgh);
                     auto access_ext_values_buffer = ext_values_buffer.template get_access<sycl::access::mode::read>(cgh);
                     auto access_ext_values        = sycl::accessor { *m_ext_values, cgh, sycl::write_only, sycl::property::no_init{}};

                     cgh.parallel_for<class set_matrix_ext_values3>(
                         sycl::range<1>{total_threads},
                         [=] (sycl::item<1> item_id)
                         {
                           auto id     = item_id.get_id(0);
                           auto stride = item_id.get_range()[0];
                           for (auto i = id; i < interface_nrows; i += stride)
                           {
                              auto block_id           = i / pack_size ;
                              auto local_id           = i % pack_size ;

                              auto begin              = access_block_row_offset[block_id] ;
                              auto end                = access_block_row_offset[block_id+1] ;

                              for(int k=begin;k<end;++k)
                              {
                                for(int i=0;i<N1;++i)
                                  for(int j=0;j<N1;++j)
                                    access_ext_values[(k*N1xN1 +i*N1+j)*pack_size+local_id] = access_ext_values_buffer[(k*N2xN2+i*N2+j)*pack_size+local_id] ;
                              }
                           }
                        });
                     }) ;
      // clang-format on
    }
    m_values_is_update = true;

    ALIEN_MEM_TRACE("MatrixInternal::copy-end");
    return true;
  }



  template <typename ValueT, int EllpackSize>
  bool MatrixInternal<ValueT, EllpackSize>::needUpdate()
  {
    return m_values_is_update != true;
  }

  template <typename ValueT, int EllpackSize>
  void MatrixInternal<ValueT, EllpackSize>::notifyChanges()
  {
    m_values_is_update = false;
  }

  template <typename ValueT, int EllpackSize>
  void MatrixInternal<ValueT, EllpackSize>::endUpdate()
  {
    if (not m_values_is_update) {
      setMatrixValuesFromHost();
    }
  }

  /*
  template<int N>
  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::multN(ValueBufferType& x, ValueBufferType& y, sycl::queue& queue) const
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

    auto blocks_needed     = (nrows + ellpack_size - 1) / ellpack_size;
    auto blocks_target     = std::max(blocks_needed, num_groups * 4UL);
    auto total_threads     = blocks_target * pack_size;

    queue.submit(
        [&](sycl::handler& cgh)
        {
          auto access_block_row_offset = block_row_offset.template get_access<sycl::access::mode::read>(cgh);
          auto access_cols             = block_cols.template get_access<sycl::access::mode::read>(cgh);
          auto access_values           = m_values.template get_access<sycl::access::mode::read>(cgh);

          auto access_x                = x.template get_access<sycl::access::mode::read>(cgh);
          auto access_y                = y.template get_access<sycl::access::mode::discard_write>(cgh);

          auto tile = TileT<N>() ;

          sycl::local_accessor<ValueType, 1> lds_x{pack_size*N, cgh};
          sycl::nd_range<1> r{sycl::range<1>{total_threads},sycl::range<1>{pack_size}};
          cgh.parallel_for<class compute_mult>(r,
              [=](sycl::nd_item<1> item_id)
              {
                 auto local_id  = item_id.get_local_id(0);
                 auto global_id = item_id.get_global_id(0);

                 for (auto i = global_id; i < nrows; i += item_id.get_global_range()[0])
                 {
                    auto block_id = i/pack_size ;

                    int begin           = access_block_row_offset[block_id] ;
                    int end             = access_block_row_offset[block_id+1] ;
                    for(int ieq=0;ieq<N;++ieq)
                    {
                      ValueType value     = 0. ;
                      for(int k=begin;k<end;++k)
                      {
                        //auto k = block_row_offset+j*ellpack_size+local_id ;
                        const int col = access_cols[k * pack_size + local_id];
                        if(col>=0)
                          for(int ju=0;ju<N;++ju)
                            lds_x[N*local_id+ju] = access_x[col*N+ju];
                        item_id.barrier(sycl::access::fence_space::local_space);
                        if(col>=0)
                        {
                          for(int ju=0;ju<N;++ju)
                            value += access_values[tile.ijk(k,ieq,ju) + local_id] * lds_x[local_id*N+ju] ;
                        }
                        item_id.barrier(sycl::access::fence_space::local_space);
                      }
                      access_y[i*N+ieq] = value ;
                    }
                 }
               });
        });
  }*/

  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::mult(ValueBufferType& x, ValueBufferType& y, sycl::queue& queue) const
  {
    // clang-format on
    if(this->m_N==1)
    {
      auto device = queue.get_device();

      auto num_groups = queue.get_device().get_info<sycl::info::device::max_compute_units>();
      // getting the maximum work group size per thread
      auto max_work_group_size = queue.get_device().get_info<sycl::info::device::max_work_group_size>();
      // building the best number of global thread
      //auto total_threads = num_groups * ellpack_size;

      // clang-format off
      //int NxN                = this->m_NxN;
      std::size_t pack_size  = ellpack_size;
      auto nrows             = m_profile->getNRows();
      auto nnz               = m_profile->getNnz();

      auto internal_profile  = m_profile->internal();
      auto& kcol             = internal_profile->getKCol();
      auto& block_row_offset = internal_profile->getBlockRowOffset();
      auto& block_cols       = internal_profile->getBlockCols();

      auto blocks_needed     = (nrows + ellpack_size - 1) / ellpack_size;
      auto blocks_target     = std::max(blocks_needed, num_groups * 4UL);
      auto total_threads     = blocks_target * ellpack_size;

      // COMPUTE VALUES
      // clang-format off
        queue.submit([&](sycl::handler& cgh)
                 {
                   auto access_block_row_offset = block_row_offset.template get_access<sycl::access::mode::read>(cgh);
                   auto access_cols             = block_cols.template get_access<sycl::access::mode::read>(cgh);
                   auto access_values           = m_values.template get_access<sycl::access::mode::read>(cgh);


                   auto access_x                = x.template get_access<sycl::access::mode::read>(cgh);
                   auto access_y                = y.template get_access<sycl::access::mode::read_write>(cgh);
#ifdef OLD
                   //sycl::nd_range<1> r{sycl::range<1>{total_threads},sycl::range<1>{ellpack_size}};
                   //cgh.parallel_for<class compute_mult>(r, [&](sycl::nd_item<1> item_id)
                   cgh.parallel_for<class compute_mult>(
                      sycl::range<1>{total_threads},
                      [=] (sycl::item<1> item_id)
                      {
                        auto id = item_id.get_id(0);
                        //auto local_id  = item_id.get_local_id(0);
                        //auto block_id  = item_id.get_group(0) ;
                        //auto global_id = item_id.get_global_id(0);

                        for (auto i = id; i < nrows; i += item_id.get_range()[0])
                        {
                           auto block_id = i/ellpack_size ;
                           auto local_id = i%ellpack_size ;
                           int block_row_offset   = access_block_row_offset[block_id]*ellpack_size ;
                           auto block_row_size    = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;

                           ValueType value = 0. ;
                           for(int j=0;j<block_row_size;++j)
                           {
                             auto k = block_row_offset+j*ellpack_size+local_id ;
                              value += access_values[k]* access_x[access_cols[k]] ;
                           }
                           access_y[i] = value ;
                        }
                      });

#endif
                   sycl::local_accessor<ValueType, 1> lds_x{pack_size, cgh};
                   sycl::nd_range<1> r{sycl::range<1>{total_threads},sycl::range<1>{pack_size}};
                   cgh.parallel_for<class compute_mult>(r,
                       [=](sycl::nd_item<1> item_id)
                       {
                          //auto id        = item_id.get_id(0);
                          auto local_id  = item_id.get_local_id(0);
                          //auto block_id  = item_id.get_group(0) ;
                          auto global_id = item_id.get_global_id(0);

                          //for (auto i = id; i < nrows; i += item_id.get_range()[0])
                          for (auto i = global_id; i < nrows; i += item_id.get_global_range()[0])
                          {
                             auto block_id = i/pack_size ;
                             //auto local_id = i%ellpack_size ;

                             int begin           = access_block_row_offset[block_id] ;
                             int end             = access_block_row_offset[block_id+1] ;
                             ValueType value     = 0. ;
                             for(int k=begin;k<end;++k)
                             {
                               //auto k = block_row_offset+j*ellpack_size+local_id ;
                               const int col = access_cols[k * pack_size + local_id];
                               if(col>=0)
                                 lds_x[local_id] = access_x[col];
                               item_id.barrier(sycl::access::fence_space::local_space);
                               if(col>=0)
                                 value += access_values[k * pack_size + local_id] * lds_x[local_id] ;
                               item_id.barrier(sycl::access::fence_space::local_space);
                             }
                             access_y[i] = value ;
                          }
                        });
                 });
      // clang-format on
    }
    else
    {
      const bool done = dispatchN<2, 20>(this->m_N, [&](auto N) {
          multN<decltype(N)::value>(x, y, queue);
      });
      if (!done)
      {
        auto device = queue.get_device();

        auto num_groups = queue.get_device().get_info<sycl::info::device::max_compute_units>();
        // getting the maximum work group size per thread
        auto max_work_group_size = queue.get_device().get_info<sycl::info::device::max_work_group_size>();
        // building the best number of global thread
        auto total_threads = num_groups * ellpack_size;

        // clang-format off
        int N                  = this->m_N;
        //int NxN                = this->m_NxN;
        std::size_t pack_size  = ellpack_size;
        auto nrows             = m_profile->getNRows();
        auto nnz               = m_profile->getNnz();

        auto internal_profile  = m_profile->internal();
        auto& kcol             = internal_profile->getKCol();
        auto& block_row_offset = internal_profile->getBlockRowOffset();
        auto& block_cols       = internal_profile->getBlockCols();

        queue.submit(
           [&](sycl::handler& cgh)
           {
             auto access_block_row_offset = block_row_offset.template get_access<sycl::access::mode::read>(cgh);
             auto access_cols             = block_cols.template get_access<sycl::access::mode::read>(cgh);
             auto access_values           = m_values.template get_access<sycl::access::mode::read>(cgh);


             auto access_x                = x.template get_access<sycl::access::mode::read>(cgh);
             auto access_y                = y.template get_access<sycl::access::mode::discard_write>(cgh);

             //sycl::local_accessor<ValueT,1> local_mem(sycl::range<1>(ellpack_size*N), cgh);
             //sycl::nd_range<1> range{sycl::range<1>{total_threads},sycl::range<1>{ellpack_size}};
             sycl::range<1> range{total_threads} ;
             auto tile = Tile(N) ;
             //cgh.parallel_for<class compute_mult>(r, [&](sycl::nd_item<1> item_id)
             cgh.parallel_for<class compute_block_mult>(range,
                  [=] (sycl::item<1> item_id /*sycl::nd_item<1> item_id*/)
                  {
                    auto id        = item_id.get_id(0);
                    //auto local_id  = item_id.get_local_id(0);
                    //auto block_id  = item_id.get_group(0) ;
                    //auto global_id = item_id.get_global_id(0);



                    for (auto i = id; i < nrows; i += item_id.get_range()[0] /*item_id.get_local_range(0)*/)
                    {
                       auto block_id = i/pack_size ;
                       auto local_id = i%pack_size ;

                       std::size_t block_row_offset   = access_block_row_offset[block_id] ;
                       auto block_row_size    = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;

                       for(int ieq=0;ieq<N;++ieq)
                       {
                         ValueType value = 0. ;
                         for(std::size_t k=block_row_offset;k<block_row_offset+block_row_size;++k)
                         {
                           // value += access_values[k]* access_x[access_cols[k]] ;
                           value += tile.mult(ieq,
                                              local_id,
                                              k,
                                              access_cols,
                                              access_values,
                                              access_x) ;
                         }
                         access_y[i*N+ieq] = value;
                       }
                    }
                });
             });
      }

#ifdef OLD
      switch(this->m_N)
      {
      case 2:
        multN<2>(x,y,queue) ;
        break ;
      case 3:
        multN<3>(x,y,queue) ;
        break;
      case 4:
        multN<4>(x,y,queue) ;
        break;
      default:
        auto device = queue.get_device();

        auto num_groups = queue.get_device().get_info<sycl::info::device::max_compute_units>();
        // getting the maximum work group size per thread
        auto max_work_group_size = queue.get_device().get_info<sycl::info::device::max_work_group_size>();
        // building the best number of global thread
        auto total_threads = num_groups * ellpack_size;

        // clang-format off
        int N                  = this->m_N;
        //int NxN                = this->m_NxN;
        std::size_t pack_size  = ellpack_size;
        auto nrows             = m_profile->getNRows();
        auto nnz               = m_profile->getNnz();

        auto internal_profile  = m_profile->internal();
        auto& kcol             = internal_profile->getKCol();
        auto& block_row_offset = internal_profile->getBlockRowOffset();
        auto& block_cols       = internal_profile->getBlockCols();

        queue.submit(
           [&](sycl::handler& cgh)
           {
             auto access_block_row_offset = block_row_offset.template get_access<sycl::access::mode::read>(cgh);
             auto access_cols             = block_cols.template get_access<sycl::access::mode::read>(cgh);
             auto access_values           = m_values.template get_access<sycl::access::mode::read>(cgh);


             auto access_x                = x.template get_access<sycl::access::mode::read>(cgh);
             auto access_y                = y.template get_access<sycl::access::mode::discard_write>(cgh);

             //sycl::local_accessor<ValueT,1> local_mem(sycl::range<1>(ellpack_size*N), cgh);
             //sycl::nd_range<1> range{sycl::range<1>{total_threads},sycl::range<1>{ellpack_size}};
             sycl::range<1> range{total_threads} ;
             auto tile = Tile(N) ;
             //cgh.parallel_for<class compute_mult>(r, [&](sycl::nd_item<1> item_id)
             cgh.parallel_for<class compute_block_mult>(range,
                  [=] (sycl::item<1> item_id /*sycl::nd_item<1> item_id*/)
                  {
                    auto id        = item_id.get_id(0);
                    //auto local_id  = item_id.get_local_id(0);
                    //auto block_id  = item_id.get_group(0) ;
                    //auto global_id = item_id.get_global_id(0);



                    for (auto i = id; i < nrows; i += item_id.get_range()[0] /*item_id.get_local_range(0)*/)
                    {
                       auto block_id = i/pack_size ;
                       auto local_id = i%pack_size ;

                       std::size_t block_row_offset   = access_block_row_offset[block_id] ;
                       auto block_row_size    = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;

                       for(int ieq=0;ieq<N;++ieq)
                       {
                         ValueType value = 0. ;
                         for(std::size_t k=block_row_offset;k<block_row_offset+block_row_size;++k)
                         {
                           // value += access_values[k]* access_x[access_cols[k]] ;
                           value += tile.mult(ieq,
                                              local_id,
                                              k,
                                              access_cols,
                                              access_values,
                                              access_x) ;
                         }
                         access_y[i*N+ieq] = value;
                       }
                    }
                });
             });
      }
#endif
      /*
      {
        int N                  = this->m_N;
        //int NxN                = this->m_NxN;
        std::size_t pack_size  = ellpack_size;
        auto nrows             = m_profile->getNRows();
        auto nnz               = m_profile->getNnz();

        auto internal_profile  = m_profile->internal();
        auto& kcol             = internal_profile->getKCol();
        auto& block_row_offset = internal_profile->getBlockRowOffset();
        auto& block_cols       = internal_profile->getBlockCols();

        sycl::host_accessor<ValueT, 1, sycl::access::mode::read> x_acc(x);
        for(int il=0;il<nrows;++il)
        {
          alien_info([&] { cout()<<"X["<<il<<"]:"; });
          for(int i=0;i<N;++i)
            alien_info([&] { cout()<<x_acc[il*N+i]<<","; });

        }
        sycl::host_accessor<ValueT, 1, sycl::access::mode::read> y_acc(y);
        for(int il=0;il<nrows;++il)
        {
          alien_info([&] { cout()<<"Y["<<il<<"]:";});
          for(int i=0;i<N;++i)
            alien_info([&] { cout()<<y_acc[il*N+i]<<","; });
        }
        Universe().traceMng()->flush() ;

        auto tile = Tile(N) ;
        sycl::host_accessor<ValueT, 1, sycl::access::mode::read> matrix_acc(m_values);
        sycl::host_accessor<int, 1, sycl::access::mode::read> cols_acc(block_cols);
        sycl::host_accessor<int, 1, sycl::access::mode::read> brow_offset_acc(block_row_offset);
        for(std::size_t irow=0;irow<nrows;++irow)
        {
          auto ib = irow/ellpack_size ;
          auto il = irow%ellpack_size ;
          for(int ieq=0;ieq<N;++ieq)
          {
            std::cout<<"LINE["<<il<<","<<ieq<<"] : ";
            ValueType value = 0. ;
            for(std::size_t k=brow_offset_acc[ib];k<brow_offset_acc[ib+1];++k)
            {
              // value += access_values[k]* access_x[access_cols[k]] ;
              value += tile.mult(ieq,
                                 il,
                                 k,
                                 cols_acc,
                                 matrix_acc,
                                 x_acc) ;
            }
            std::cout<<"\nY_CPU["<<irow<<","<<ieq<<"]:"<<value<<std::endl;
          }
        }
      }*/
    // clang-format on
    }
  }

  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::mult(ValueBufferType& x, ValueBufferType& y) const
  {
    this->mult(x, y, SYCLEnv::instance()->internal()->queue());
  }

  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::addExtMult(ValueBufferType& x,
                                                       ValueBufferType& y,
                                                       sycl::queue& queue) const
  {
    auto device = queue.get_device();

    auto num_groups = queue.get_device().get_info<sycl::info::device::max_compute_units>();
    // getting the maximum work group size per thread
    auto max_work_group_size = queue.get_device().get_info<sycl::info::device::max_work_group_size>();
    // building the best number of global thread
    auto total_threads = num_groups * ellpack_size;

    //int N                  = this->m_N;
    //int NxN                = this->m_NxN;
    std::size_t pack_size  = ellpack_size;

    // clang-format off
    auto nrows             = m_profile->getNRows();
    auto nnz               = m_profile->getNnz();

    auto interface_nrow    = m_ext_profile->getNRows();
    auto ext_profile       = m_ext_profile->internal();
    auto& kcol             = ext_profile->getKCol();
    auto& block_row_offset = ext_profile->getBlockRowOffset();
    auto& block_cols       = ext_profile->getBlockCols();
    // clang-format on
    if(this->m_N==1)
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

                     cgh.parallel_for<class compute_ext_mult>(
                        sycl::range<1>{total_threads},
                        [=] (sycl::item<1> item_id)
                        {
                          auto id = item_id.get_id(0);

                          for (auto i = id; i < interface_nrow; i += item_id.get_range()[0])
                          {
                             auto block_id = i / pack_size ;
                             auto local_id = i % pack_size ;

                             int block_row_offset   = access_block_row_offset[block_id]*ellpack_size ;
                             auto block_row_size    = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;

                             ValueType value = 0. ;
                             for(int j=0;j<block_row_size;++j)
                             {
                               auto k = block_row_offset+j*ellpack_size+local_id ;
                               int c_pad = access_cols[k];
                               if (c_pad >= 0) {
                                 value += access_values[k] * access_x[c_pad];
                               }
                             }
                             access_y[access_row_ids[i]] += value ;
                          }
                      });
                   });
      // clang-format on
    }
    else
    {
       const bool done = dispatchN<2, 20>(
           this->m_N,
           [&](auto N)
           {
             addExtMultN<decltype(N)::value>(1., x, y, queue);
           });
       if (!done)
       {
        // clang-format off

        int N                  = this->m_N;
        queue.submit([&](sycl::handler& cgh)
                     {
                       auto access_block_row_offset = block_row_offset.template get_access<sycl::access::mode::read>(cgh);
                       auto access_cols             = block_cols.template get_access<sycl::access::mode::read>(cgh);
                       auto access_values           = m_ext_values->template get_access<sycl::access::mode::read>(cgh);

                       auto access_row_ids          = m_interface_row_ids->template get_access<sycl::access::mode::read>(cgh);

                       auto access_x                = x.template get_access<sycl::access::mode::read>(cgh);
                       auto access_y                = y.template get_access<sycl::access::mode::read_write>(cgh);

                       auto tile = Tile(N) ;
                       cgh.parallel_for<class compute_ext_mult>(
                          sycl::range<1>{total_threads},
                          [=] (sycl::item<1> item_id)
                          {
                            auto id = item_id.get_id(0);

                            for (auto i = id; i < interface_nrow; i += item_id.get_range()[0])
                            {
                               auto block_id = i / pack_size ;
                               auto local_id = i % pack_size ;

                               int block_row_offset   = access_block_row_offset[block_id] * pack_size ;
                               auto block_row_size    = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;

                               for(int ieq=0;ieq<N;++ieq)
                               {
                                 ValueType value = 0. ;
                                 for(std::size_t k=block_row_offset;k<block_row_offset+block_row_size;++k)
                                 {
                                   // value += access_values[k]* access_x[access_cols[k]] ;
                                   value += tile.mult(ieq,
                                                      local_id,
                                                      k,
                                                      access_cols,
                                                      access_values,
                                                      access_x) ;
                                 }
                                 access_y[access_row_ids[i]*N+ieq] += value;
                               }
                            }
                        });
                     });
       // clang-format on
       }
    }
  }

  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::addExtMult(ValueBufferType& x,
                                                     ValueBufferType& y) const
  {
    this->addExtMult(x, y, SYCLEnv::instance()->internal()->queue());
  }

  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::addLMult(ValueType alpha,
                                                     ValueBufferType& x,
                                                     ValueBufferType& y,
                                                     sycl::queue& queue) const
  {

    if(this->m_N==1)
    {
      auto device = queue.get_device();

      auto num_groups = queue.get_device().get_info<sycl::info::device::max_compute_units>();
      // getting the maximum work group size per thread
      auto max_work_group_size = queue.get_device().get_info<sycl::info::device::max_work_group_size>();

      std::size_t pack_size  = ellpack_size;
      auto nrows             = m_profile->getNRows();
      auto nnz               = m_profile->getNnz();

      auto internal_profile  = m_profile->internal();
      auto& kcol             = internal_profile->getKCol();
      auto& block_row_offset = internal_profile->getBlockRowOffset();
      auto& block_cols       = internal_profile->getBlockCols();

      auto& mask             = internal_profile->getLowerMask();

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

           auto blocks_needed = (nrows + ellpack_size - 1) / ellpack_size;
           auto blocks_target = std::max(blocks_needed, num_groups * 4UL);
           auto total_threads = blocks_target * ellpack_size;

           sycl::local_accessor<ValueType, 1> lds_x{pack_size, cgh};
           sycl::nd_range<1> r{sycl::range<1>{total_threads},sycl::range<1>{pack_size}};
           //cgh.parallel_for<class compute_lmult>(sycl::range<1>{total_threads},[=] (sycl::item<1> item_id)
           cgh.parallel_for<class compute_lmult>(r,
               [=](sycl::nd_item<1> item_id)
               {
                    //auto id        = item_id.get_id(0);
                    auto local_id  = item_id.get_local_id(0);
                    //auto block_id  = item_id.get_group(0) ;
                    auto global_id = item_id.get_global_id(0);

                    //for (auto i = id; i < nrows; i += item_id.get_range()[0])
                    for (auto i = global_id; i < nrows; i += item_id.get_global_range()[0])
                    {
                       auto block_id = i/pack_size ;
                       //auto local_id = i%ellpack_size ;

                       int begin           = access_block_row_offset[block_id] ;
                       int end             = access_block_row_offset[block_id+1] ;

                       ValueType value = access_y[i] ;
                       for(int k=begin;k<end;++k)
                       {
                         //auto k = block_row_offset+j*ellpack_size+local_id ;
                         const int col = access_cols[k * pack_size + local_id];
                         if(col>=0)
                           lds_x[local_id] = access_x[col];
                         item_id.barrier(sycl::access::fence_space::local_space);
                         if(access_mask[k * pack_size + local_id])
                           value += alpha * access_values[k * pack_size + local_id] * lds_x[local_id] ;
                         item_id.barrier(sycl::access::fence_space::local_space);
                       }
                       access_y[i] = value ;
                    }
                });
         });
    }
    else
    {
      const bool done = dispatchN<2, 20>(
          this->m_N,
          [&](auto N)
          {
             addLMultN<decltype(N)::value>(alpha,x, y, queue);
          });

      if (!done)
      {
        auto device = queue.get_device();

        auto num_groups = queue.get_device().get_info<sycl::info::device::max_compute_units>();
        // getting the maximum work group size per thread
        auto max_work_group_size = queue.get_device().get_info<sycl::info::device::max_work_group_size>();
        auto total_threads = num_groups * ellpack_size;

        int N                  = this->m_N;
        int NxN                = this->m_NxN;
        std::size_t pack_size  = ellpack_size;
        auto nrows             = m_profile->getNRows();
        auto nnz               = m_profile->getNnz();

        auto internal_profile  = m_profile->internal();
        auto& kcol             = internal_profile->getKCol();
        auto& block_row_offset = internal_profile->getBlockRowOffset();
        auto& block_cols       = internal_profile->getBlockCols();

        auto& mask             = internal_profile->getLowerMask();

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
             sycl::range<1> range{total_threads} ;
             auto tile = Tile(N) ;
             cgh.parallel_for<class compute_block_lmult>(
                 sycl::range<1>{total_threads},
                 [=] (sycl::item<1> item_id)
                 {
                   auto id = item_id.get_id(0);
                   //auto local_id  = item_id.get_local_id(0);
                   //auto block_id  = item_id.get_group(0) ;
                   //auto global_id = item_id.get_global_id(0);

                   for (auto i = id; i < nrows; i += item_id.get_range()[0])
                   {
                      auto block_id = i/ellpack_size ;
                      auto local_id = i%ellpack_size ;

                      int block_row_offset   = access_block_row_offset[block_id] ;
                      auto block_row_size    = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;

                      for(int ieq=0;ieq<N;++ieq)
                      {
                        ValueType value = 0. ;
                        for(std::size_t k=block_row_offset;k<block_row_offset+block_row_size;++k)
                        {
                          // value += access_values[k]* access_x[access_cols[k]] ;
                          value += tile.mult(ieq,
                                             local_id,
                                             k,
                                             access_cols,
                                             access_mask,
                                             access_values,
                                             access_x) ;
                        }
                        access_y[i*N+ieq] += alpha*value;
                      }
                   }
               });
           });
      }
#ifdef OLD
      switch(this->m_N)
      {
      case 2:
        addLMultN<2>(alpha,x,y,queue);
        break;
      case 3:
        addLMultN<3>(alpha,x,y,queue);
        break;
      case 4:
        addLMultN<4>(alpha,x,y,queue);
        break;
      default:
        {
          auto device = queue.get_device();

          auto num_groups = queue.get_device().get_info<sycl::info::device::max_compute_units>();
          // getting the maximum work group size per thread
          auto max_work_group_size = queue.get_device().get_info<sycl::info::device::max_work_group_size>();
          auto total_threads = num_groups * ellpack_size;

          int N                  = this->m_N;
          int NxN                = this->m_NxN;
          std::size_t pack_size  = ellpack_size;
          auto nrows             = m_profile->getNRows();
          auto nnz               = m_profile->getNnz();

          auto internal_profile  = m_profile->internal();
          auto& kcol             = internal_profile->getKCol();
          auto& block_row_offset = internal_profile->getBlockRowOffset();
          auto& block_cols       = internal_profile->getBlockCols();

          auto& mask             = internal_profile->getLowerMask();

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
               sycl::range<1> range{total_threads} ;
               auto tile = Tile(N) ;
               cgh.parallel_for<class compute_block_lmult>(
                   sycl::range<1>{total_threads},
                   [=] (sycl::item<1> item_id)
                   {
                     auto id = item_id.get_id(0);
                     //auto local_id  = item_id.get_local_id(0);
                     //auto block_id  = item_id.get_group(0) ;
                     //auto global_id = item_id.get_global_id(0);

                     for (auto i = id; i < nrows; i += item_id.get_range()[0])
                     {
                        auto block_id = i/ellpack_size ;
                        auto local_id = i%ellpack_size ;

                        int block_row_offset   = access_block_row_offset[block_id] ;
                        auto block_row_size    = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;

                        for(int ieq=0;ieq<N;++ieq)
                        {
                          ValueType value = 0. ;
                          for(std::size_t k=block_row_offset;k<block_row_offset+block_row_size;++k)
                          {
                            // value += access_values[k]* access_x[access_cols[k]] ;
                            value += tile.mult(ieq,
                                               local_id,
                                               k,
                                               access_cols,
                                               access_mask,
                                               access_values,
                                               access_x) ;
                          }
                          access_y[i*N+ieq] += alpha*value;
                        }
                     }
                 });
             });
        }
        break;
      }
#endif
    }

#ifdef PRINT_DEBUG_INFO
    {
      sycl::host_accessor<ValueT, 1, sycl::access::mode::read> h_acc(m_values);
      sycl::host_accessor<int, 1, sycl::access::mode::read> kcol_acc(block_row_offset);
      sycl::host_accessor<uint8_t, 1, sycl::access::mode::read> mask_acc(mask) ;
      sycl::host_accessor<ValueT, 1, sycl::access::mode::read> x_acc(x);
      sycl::host_accessor<ValueT, 1, sycl::access::mode::read> y_acc(y);
      for(int irow=0;irow<nrows;++irow)
      {
        std::cout<<"XK["<<irow<<"]=\n";
        for(int i=0;i<N;++i)
          std::cout<<x_acc[irow*N+i]<<"\n";
      }
      for(int irow=0;irow<nrows;++irow)
      {
        auto ib=irow/ellpack_size ;
        auto il=irow%ellpack_size ;
        std::cout<<"LSOLVE MAT["<<irow<<"]:"<<std::endl;
        for(int k=kcol_acc[ib];k<kcol_acc[ib+1];++k)
        {
          if(mask_acc[k*ellpack_size+il])
          {
            for(int i=0;i<N;++i)
            {
              for(int j=0;j<N;++j)
                std::cout<<h_acc[(k*NxN+i*N+j)*ellpack_size+il]<<" ";
              std::cout<<std::endl;
            }
          }
        }
        std::cout<<"Y ="<<std::endl;
        for(int i=0;i<N;++i)
          std::cout<<y_acc[irow*N+i]<<"\n";
      }
    }
#endif
  }

  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::addLMult(ValueType alpha, ValueBufferType& x, ValueBufferType& y) const
  {
    this->addLMult(alpha, x, y, SYCLEnv::instance()->internal()->queue());
  }

  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::addExtLMult(ValueType alpha,
                                                        ValueBufferType& x,
                                                        ValueBufferType& y,
                                                        sycl::queue& queue) const
  {
    auto device = queue.get_device();

    auto num_groups = queue.get_device().get_info<sycl::info::device::max_compute_units>();
    // getting the maximum work group size per thread
    auto max_work_group_size = queue.get_device().get_info<sycl::info::device::max_work_group_size>();
    // building the best number of global thread
    auto total_threads = num_groups * ellpack_size;

    //int N                  = this->m_N;
    //int NxN                = this->m_NxN;
    std::size_t pack_size  = ellpack_size;

    // clang-format off
    auto nrows             = m_profile->getNRows();
    auto nnz               = m_profile->getNnz();

    auto interface_nrow    = m_ext_profile->getNRows();
    auto first_upper_ghost = m_first_upper_ghost_index ;
    auto ext_profile       = m_ext_profile->internal();
    auto& kcol             = ext_profile->getKCol();
    auto& block_row_offset = ext_profile->getBlockRowOffset();
    auto& block_cols       = ext_profile->getBlockCols();

    if(this->m_N==1)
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

                     cgh.parallel_for<class compute_ext_lmult>(
                        sycl::range<1>{total_threads},
                        [=] (sycl::item<1> item_id)
                        {
                          auto id = item_id.get_id(0);

                          for (auto i = id; i < interface_nrow; i += item_id.get_range()[0])
                          {
                             auto block_id = i / pack_size ;
                             auto local_id = i % pack_size ;

                             auto start = access_block_row_offset[block_id];
                             auto end   = access_block_row_offset[block_id+1];

                             ValueType value = 0. ;
                             for(int k=start;k<end;++k)
                             {
                               auto offset = k * pack_size + local_id ;
                               auto col    = access_cols[offset] ;
                               if(col >= 0 && col < first_upper_ghost)
                                 value += access_values[offset] * access_x[col] ;
                             }
                             access_y[access_row_ids[i]] += alpha * value ;
                          }
                      });
                   });
      // clang-format on
    }
    else
    {
       const bool done = dispatchN<2, 20>(
           this->m_N,
           [&](auto N)
           {
             addExtLMultN<decltype(N)::value>(alpha, x, y, queue);
           });
       if (!done)
       {
        // clang-format off

        int N                  = this->m_N;
        queue.submit([&](sycl::handler& cgh)
                     {
                       auto access_block_row_offset = block_row_offset.template get_access<sycl::access::mode::read>(cgh);
                       auto access_cols             = block_cols.template get_access<sycl::access::mode::read>(cgh);
                       auto access_values           = m_ext_values->template get_access<sycl::access::mode::read>(cgh);

                       auto access_row_ids          = m_interface_row_ids->template get_access<sycl::access::mode::read>(cgh);

                       auto access_x                = x.template get_access<sycl::access::mode::read>(cgh);
                       auto access_y                = y.template get_access<sycl::access::mode::read_write>(cgh);

                       auto tile = Tile(N) ;
                       cgh.parallel_for<class compute_ext_lmult>(
                          sycl::range<1>{total_threads},
                          [=] (sycl::item<1> item_id)
                          {
                            auto id = item_id.get_id(0);

                            for (auto i = id; i < interface_nrow; i += item_id.get_range()[0])
                            {
                               std::size_t  block_id         = i / pack_size ;
                               std::size_t  local_id         = i % pack_size ;

                               std::size_t  block_row_offset = access_block_row_offset[block_id] * pack_size ;
                               std::size_t  block_row_size   = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;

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
                               }
                            }
                        });
                     });
       // clang-format on
       }
    }
  }

  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::addExtLMult(ValueType alpha,
                                                        ValueBufferType& x,
                                                        ValueBufferType& y) const
  {
    this->addExtLMult(alpha, x, y, SYCLEnv::instance()->internal()->queue());
  }

  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::addUMult(ValueType alpha,
                                                     ValueBufferType& x,
                                                     ValueBufferType& y,
                                                     sycl::queue& queue) const
  {
    if(this->m_N==1)
    {
      auto device = queue.get_device();

      auto num_groups = queue.get_device().get_info<sycl::info::device::max_compute_units>();
      auto max_work_group_size = queue.get_device().get_info<sycl::info::device::max_work_group_size>();

      // clang-format off
      int N                  = this->m_N;
      int NxN                = this->m_NxN;
      std::size_t pack_size  = ellpack_size;
      auto nrows = m_profile->getNRows() ;
      auto nnz   = m_profile->getNnz() ;

      auto blocks_needed     = (nrows + ellpack_size - 1) / ellpack_size;
      auto blocks_target     = std::max(blocks_needed, num_groups * 4UL);
      auto total_threads     = blocks_target * ellpack_size;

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

           sycl::local_accessor<ValueType, 1> lds_x{pack_size, cgh};
           sycl::nd_range<1> r{sycl::range<1>{total_threads},sycl::range<1>{pack_size}};
           //cgh.parallel_for<class compute_umult>(sycl::range<1>{total_threads},[=] (sycl::item<1> item_id)
           cgh.parallel_for<class compute_umult>(r,
              [=](sycl::nd_item<1> item_id)
              {
                //auto id = item_id.get_id(0);
                auto local_id  = item_id.get_local_id(0);
                //auto block_id  = item_id.get_group(0) ;
                auto global_id = item_id.get_global_id(0);

                for (auto i = global_id; i < nrows; i += item_id.get_global_range()[0])
                {
                   auto block_id = i/pack_size ;
                   //auto local_id = i%ellpack_size ;

                   auto begin = access_block_row_offset[block_id] ;
                   auto end   = access_block_row_offset[block_id+1] ;
                   //auto block_row_size    = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;

                   ValueType value = access_y[i] ;
                   for(int k=begin;k<end;++k)
                   {
                     //auto k = block_row_offset+j*ellpack_size+local_id ;
                     //value += alpha * access_mask[k] * access_values[k]* access_x[access_cols[k]] ;
                     const int col = access_cols[k * pack_size + local_id];
                     if(col>=0)
                       lds_x[local_id] = access_x[col];
                     item_id.barrier(sycl::access::fence_space::local_space);
                     if(access_mask[k * pack_size + local_id])
                       value += alpha * access_values[k * pack_size + local_id] * lds_x[local_id] ;
                     item_id.barrier(sycl::access::fence_space::local_space);
                   }
                   access_y[i] = value ;
                }
            });
         });
    }
    else
    {
      const bool done = dispatchN<2, 20>(
                this->m_N,
                [&](auto N)
                {
                  addUMultN<decltype(N)::value>(alpha, x, y, queue);
                });

      if (!done)
      {
        auto device = queue.get_device();

        auto num_groups = queue.get_device().get_info<sycl::info::device::max_compute_units>();
        auto max_work_group_size = queue.get_device().get_info<sycl::info::device::max_work_group_size>();
        auto total_threads = num_groups * ellpack_size;

        // clang-format off
        int N                  = this->m_N;
        int NxN                = this->m_NxN;
        std::size_t pack_size  = ellpack_size;
        auto nrows = m_profile->getNRows() ;
        auto nnz   = m_profile->getNnz() ;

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

             auto tile = Tile(N) ;
             cgh.parallel_for<class compute_block_umult>(
                sycl::range<1>{total_threads},
                [=] (sycl::item<1> item_id)
                {
                  auto id = item_id.get_id(0);
                  //auto local_id  = item_id.get_local_id(0);
                  //auto block_id  = item_id.get_group(0) ;
                  //auto global_id = item_id.get_global_id(0);

                  for (auto i = id; i < nrows; i += item_id.get_range()[0])
                  {
                     auto block_id = i/ellpack_size ;
                     auto local_id = i%ellpack_size ;

                     std::size_t block_row_offset  = access_block_row_offset[block_id] ;
                     std::size_t block_row_size    = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;
                     for(int ieq=0;ieq<N;++ieq)
                     {
                       ValueType value = 0. ;
                       for(std::size_t k=block_row_offset;k<block_row_offset+block_row_size;++k)
                       {
                         // value += access_values[k]* access_x[access_cols[k]] ;
                         value += tile.mult(ieq,
                                            local_id,
                                            k,
                                            access_cols,
                                            access_mask,
                                            access_values,
                                            access_x) ;
                       }
                       access_y[i*N+ieq] += alpha*value;
                     }
                  }
              });
         });
      }
#ifdef OLD
      switch(this->m_N)
      {
      case 2:
        addUMultN<2>(alpha,x,y,queue);
        break;
      case 3:
        addUMultN<3>(alpha,x,y,queue);
        break;
      case 4:
        addUMultN<4>(alpha,x,y,queue);
        break;
      default:
        {
          auto device = queue.get_device();

          auto num_groups = queue.get_device().get_info<sycl::info::device::max_compute_units>();
          auto max_work_group_size = queue.get_device().get_info<sycl::info::device::max_work_group_size>();
          auto total_threads = num_groups * ellpack_size;

          // clang-format off
          int N                  = this->m_N;
          int NxN                = this->m_NxN;
          std::size_t pack_size  = ellpack_size;
          auto nrows = m_profile->getNRows() ;
          auto nnz   = m_profile->getNnz() ;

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

               auto tile = Tile(N) ;
               cgh.parallel_for<class compute_block_umult>(
                  sycl::range<1>{total_threads},
                  [=] (sycl::item<1> item_id)
                  {
                    auto id = item_id.get_id(0);
                    //auto local_id  = item_id.get_local_id(0);
                    //auto block_id  = item_id.get_group(0) ;
                    //auto global_id = item_id.get_global_id(0);

                    for (auto i = id; i < nrows; i += item_id.get_range()[0])
                    {
                       auto block_id = i/ellpack_size ;
                       auto local_id = i%ellpack_size ;

                       int block_row_offset   = access_block_row_offset[block_id] ;
                       auto block_row_size    = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;
                       for(int ieq=0;ieq<N;++ieq)
                       {
                         ValueType value = 0. ;
                         for(std::size_t k=block_row_offset;k<block_row_offset+block_row_size;++k)
                         {
                           // value += access_values[k]* access_x[access_cols[k]] ;
                           value += tile.mult(ieq,
                                              local_id,
                                              k,
                                              access_cols,
                                              access_mask,
                                              access_values,
                                              access_x) ;
                         }
                         access_y[i*N+ieq] += alpha*value;
                       }
                    }
                });
           });
        }
      break;
      }
#endif
    }
    // clang-format on

#ifdef PRINT_DEBUG_INFO
    {
      sycl::host_accessor<ValueT, 1, sycl::access::mode::read> h_acc(m_values);
      sycl::host_accessor<int, 1, sycl::access::mode::read> kcol_acc(block_row_offset);
      sycl::host_accessor<uint8_t, 1, sycl::access::mode::read> mask_acc(mask) ;
      sycl::host_accessor<ValueT, 1, sycl::access::mode::read> x_acc(x);
      sycl::host_accessor<ValueT, 1, sycl::access::mode::read> y_acc(y);
      for(int irow=0;irow<nrows;++irow)
      {
        std::cout<<"XK["<<irow<<"]=\n";
        for(int i=0;i<N;++i)
          std::cout<<x_acc[irow*N+i]<<"\n";
      }
      for(int irow=0;irow<nrows;++irow)
      {
        auto ib=irow/ellpack_size ;
        auto il=irow%ellpack_size ;
        std::cout<<"USOLVE MAT["<<irow<<"]:"<<std::endl;
        for(int k=kcol_acc[ib];k<kcol_acc[ib+1];++k)
        {
          if(mask_acc[k*ellpack_size+il])
          {
            for(int i=0;i<N;++i)
            {
              for(int j=0;j<N;++j)
                std::cout<<h_acc[(k*NxN+i*N+j)*ellpack_size+il]<<" ";
              std::cout<<std::endl;
            }
          }
        }
        std::cout<<"Y ="<<std::endl;
        for(int i=0;i<N;++i)
          std::cout<<y_acc[irow*N+i]<<"\n";
      }
    }
#endif
  }

  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::addUMult(ValueType alpha, ValueBufferType& x, ValueBufferType& y) const
  {
    this->addUMult(alpha, x, y, SYCLEnv::instance()->internal()->queue());
  }

  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::addExtUMult(ValueType alpha,
                                                        ValueBufferType& x,
                                                        ValueBufferType& y,
                                                        sycl::queue& queue) const
  {
    auto device = queue.get_device();

    auto num_groups = queue.get_device().get_info<sycl::info::device::max_compute_units>();
    // getting the maximum work group size per thread
    auto max_work_group_size = queue.get_device().get_info<sycl::info::device::max_work_group_size>();
    // building the best number of global thread
    auto total_threads = num_groups * ellpack_size;

    //int N                  = this->m_N;
    //int NxN                = this->m_NxN;
    std::size_t pack_size  = ellpack_size;

    // clang-format off
    auto nrows             = m_profile->getNRows();
    auto nnz               = m_profile->getNnz();

    auto interface_nrow    = m_ext_profile->getNRows();
    auto first_upper_ghost = m_first_upper_ghost_index ;
    auto ext_profile       = m_ext_profile->internal();
    auto& kcol             = ext_profile->getKCol();
    auto& block_row_offset = ext_profile->getBlockRowOffset();
    auto& block_cols       = ext_profile->getBlockCols();
    // clang-format on
    if(this->m_N==1)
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

                     cgh.parallel_for<class compute_ext_umult>(
                        sycl::range<1>{total_threads},
                        [=] (sycl::item<1> item_id)
                        {
                          auto id = item_id.get_id(0);

                          for (auto i = id; i < interface_nrow; i += item_id.get_range()[0])
                          {
                             std::size_t  block_id         = i / pack_size ;
                             std::size_t  local_id         = i % pack_size ;

                             std::size_t  block_row_offset = access_block_row_offset[block_id] * pack_size ;
                             std::size_t  block_row_size   = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;

                             ValueType value = 0. ;
                             for(std::size_t j=0;j<block_row_size;++j)
                             {
                               auto k = block_row_offset+j*pack_size+local_id ;
                               if(access_cols[k]>=first_upper_ghost)
                                 value += access_values[k] * access_x[access_cols[k]] ;
                             }
                             access_y[access_row_ids[i]] += alpha * value ;
                          }
                      });
                   });
      // clang-format on
    }
    else
    {
       const bool done = dispatchN<2, 20>(
           this->m_N,
           [&](auto N)
           {
             addExtUMultN<decltype(N)::value>(alpha, x, y, queue);
           });
       if (!done)
       {
        // clang-format off

        int N                  = this->m_N;
        queue.submit([&](sycl::handler& cgh)
                     {
                       auto access_block_row_offset = block_row_offset.template get_access<sycl::access::mode::read>(cgh);
                       auto access_cols             = block_cols.template get_access<sycl::access::mode::read>(cgh);
                       auto access_values           = m_ext_values->template get_access<sycl::access::mode::read>(cgh);

                       auto access_row_ids          = m_interface_row_ids->template get_access<sycl::access::mode::read>(cgh);

                       auto access_x                = x.template get_access<sycl::access::mode::read>(cgh);
                       auto access_y                = y.template get_access<sycl::access::mode::read_write>(cgh);

                       auto tile = Tile(N) ;
                       cgh.parallel_for<class compute_ext_umult>(
                          sycl::range<1>{total_threads},
                          [=] (sycl::item<1> item_id)
                          {
                            auto id = item_id.get_id(0);

                            for (auto i = id; i < interface_nrow; i += item_id.get_range()[0])
                            {
                               std::size_t block_id         = i / pack_size ;
                               std::size_t local_id         = i % pack_size ;

                               std::size_t block_row_offset = access_block_row_offset[block_id] * pack_size ;
                               std::size_t block_row_size   = access_block_row_offset[block_id+1] -
                                   access_block_row_offset[block_id] ;

                               for(int ieq=0;ieq<N;++ieq)
                               {
                                 ValueType value = 0. ;
                                 for(std::size_t k=block_row_offset;k<block_row_offset+block_row_size;++k)
                                 {
                                   // value += access_values[k]* access_x[access_cols[k]] ;
                                   if(access_cols[k]>=first_upper_ghost)
                                     value += tile.mult(ieq,
                                                        local_id,
                                                        k,
                                                        access_cols,
                                                        access_values,
                                                        access_x) ;
                                 }
                                 access_y[access_row_ids[i]*N+ieq] += alpha * value;
                               }
                            }
                        });
                     });
       // clang-format on
       }
    }
  }

  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::addExtUMult(ValueType alpha, ValueBufferType& x,
                                                     ValueBufferType& y) const
  {
    this->addExtUMult(alpha, x, y, SYCLEnv::instance()->internal()->queue());
  }

  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::multDiag(ValueBufferType& x, ValueBufferType& y, sycl::queue& queue) const
  {
  }

  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::multDiag(ValueBufferType& x, ValueBufferType& y) const
  {
    this->multDiag(x, y, SYCLEnv::instance()->internal()->queue());
  }

  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::multDiag(ValueBufferType& y, sycl::queue& queue) const
  {
    throw NotImplementedException(
      A_FUNCINFO, "MatrixInternal<ValueT, EllPackSize>::multDiag not implemented");
  }

  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::multDiag(ValueBufferType& y) const
  {
    this->multDiag(y, SYCLEnv::instance()->internal()->queue());
  }

  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::computeDiag(ValueBufferType& y, sycl::queue& queue) const
  {

    auto device = queue.get_device();

    auto num_groups = queue.get_device().get_info<sycl::info::device::max_compute_units>();
    // getting the maximum work group size per thread
    auto max_work_group_size = queue.get_device().get_info<sycl::info::device::max_work_group_size>();
    // building the best number of global thread
    auto total_threads = num_groups * ellpack_size;

    // clang-format off
    int N      = this->m_N;
    int NxN    = this->m_NxN;
    int pack_size = ellpack_size ;
    auto nrows = m_profile->getNRows() ;
    auto nnz   = m_profile->getNnz() ;

    auto internal_profile  = m_profile->internal() ;
    auto& kcol             = internal_profile->getKCol() ;
    auto& block_row_offset = internal_profile->getBlockRowOffset() ;
    auto& block_cols       = internal_profile->getBlockCols() ;

      // COMPUTE VALUES
    queue.submit([&](sycl::handler& cgh)
                 {
                   auto access_block_row_offset = block_row_offset.template get_access<sycl::access::mode::read>(cgh);
                   auto access_cols             = block_cols.template get_access<sycl::access::mode::read>(cgh);
                   auto access_values           = m_values.template get_access<sycl::access::mode::read>(cgh);
                   auto access_y                = y.template get_access<sycl::access::mode::read_write>(cgh);
                   if(N==1)
                   {
                     cgh.parallel_for<class compute_diag>(
                        sycl::range<1>{total_threads},
                        [=] (sycl::item<1> item_id)
                        {
                          auto id = item_id.get_id(0);
                          //auto local_id  = item_id.get_local_id(0);
                          //auto block_id  = item_id.get_group(0) ;
                          //auto global_id = item_id.get_global_id(0);

                          for (auto i = id; i < nrows; i += item_id.get_range()[0])
                          {
                             auto block_id = i/pack_size ;
                             auto local_id = i%pack_size ;

                             auto begin  = access_block_row_offset[block_id] ;
                             auto end    = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;
                             for(int k=begin;k<end;++k)
                             {
                               auto kcol = k*pack_size+local_id ;
                               if((access_cols[kcol])==int(i))
                                 access_y[i] = access_values[kcol] ;
                             }
                          }
                        });
                   }
                   else
                   {
                     cgh.parallel_for<class compute_diagN>(
                        sycl::range<1>{total_threads},
                        [=] (sycl::item<1> item_id)
                        {
                          auto id = item_id.get_id(0);
                          //auto local_id  = item_id.get_local_id(0);
                          //auto block_id  = item_id.get_group(0) ;
                          //auto global_id = item_id.get_global_id(0);

                          for (std::size_t i = id; i < nrows; i += item_id.get_range()[0])
                          {
                             auto block_id = i/pack_size ;
                             auto local_id = i%pack_size ;

                             int block_row_offset   = access_block_row_offset[block_id] ;
                             auto block_row_size    = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;
                             for(int k=0;k<block_row_size;++k)
                             {
                               auto kcol = (block_row_offset+k)*pack_size+local_id ;
                               std::size_t col = access_cols[kcol] ;
                               if(col==i)
                               {
                                 for(int ieq=0;ieq<N;++ieq)
                                 {
                                   auto kval = (block_row_offset+k)*NxN + ieq*N + ieq ;
                                   access_y[i*N+ieq] = access_values[kval*pack_size+local_id] ;
                                 }
                               }
                             }
                          }
                        });
                   }
                 });
    /*
    sycl::host_accessor<ValueT, 1, sycl::access::mode::read> h_acc(y);
    sycl::host_accessor<ValueT, 1, sycl::access::mode::read> mat_acc(m_values);
    sycl::host_accessor<int, 1, sycl::access::mode::read> kcol_acc(block_row_offset);
    sycl::host_accessor<int, 1, sycl::access::mode::read> cols_acc(block_cols);
    for(int irow=0;irow<nrows;++irow)
    {
      auto ib=irow/ellpack_size ;
      auto il=irow%ellpack_size ;
      std::cout<<"MAT["<<irow<<","<<ib<<"]:";
      for(int k=kcol_acc[ib];k<kcol_acc[ib+1];++k)
      {
          std::cout<<"("<<cols_acc[k*ellpack_size+il]<<",";
          for(int i=0;i<N;++i)
            for(int j=0;j<N;++j)
              std::cout<<mat_acc[(k*NxN+i*N+j)*ellpack_size+il]<<",";
          std::cout<<")"<<std::endl;
      }
    }
    for(int irow=0;irow<nrows;++irow)
    {
      auto ib=irow/ellpack_size ;
      auto il=irow%ellpack_size ;
      std::cout<<"DIAG["<<irow<<","<<il<<"]:";
      for(int i=0;i<N;++i)
          std::cout<<h_acc[il*N+i]<<",";
      std::cout<<std::endl;
    }*/
    // clang-format on
  }

  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::computeBlockDiag(ValueBufferType& y, sycl::queue& queue) const
  {

    auto device = queue.get_device();

    auto num_groups = queue.get_device().get_info<sycl::info::device::max_compute_units>();
    // getting the maximum work group size per thread
    auto max_work_group_size = queue.get_device().get_info<sycl::info::device::max_work_group_size>();
    // building the best number of global thread
    auto total_threads = num_groups * ellpack_size;

    // clang-format off
    int N      = this->m_N;
    int NxN    = this->m_NxN;
    int pack_size = ellpack_size ;
    auto nrows = m_profile->getNRows() ;
    auto nnz   = m_profile->getNnz() ;

    assert(y.size()>=NxN*nrows) ;

    auto internal_profile  = m_profile->internal() ;
    auto& kcol             = internal_profile->getKCol() ;
    auto& block_row_offset = internal_profile->getBlockRowOffset() ;
    auto& block_cols       = internal_profile->getBlockCols() ;
    {
      ValueBufferType buffer (sycl::range<1>(nrows*NxN)) ;
      // COMPUTE VALUES
      queue.submit([&](sycl::handler& cgh)
                   {
                     auto access_block_row_offset = block_row_offset.template get_access<sycl::access::mode::read>(cgh);
                     auto access_cols             = block_cols.template get_access<sycl::access::mode::read>(cgh);
                     auto matrix                  = m_values.template get_access<sycl::access::mode::read>(cgh);
                     auto access_y                = y.template get_access<sycl::access::mode::read_write>(cgh);
                     auto A                       = buffer.template get_access<sycl::access::mode::read_write>(cgh);

                     auto tile = Tile(N) ;
                     cgh.parallel_for<class compute_block_diag>(
                        sycl::range<1>{total_threads},
                        [=] (sycl::item<1> item_id)
                        {
                          auto id = item_id.get_id(0);
                          //auto local_id  = item_id.get_local_id(0);
                          //auto block_id  = item_id.get_group(0) ;
                          //auto global_id = item_id.get_global_id(0);

                          for (std::size_t global_id = id; global_id < nrows; global_id += item_id.get_range()[0])
                          {
                             auto block_id = global_id/pack_size ;
                             auto local_id = global_id%pack_size ;

                             int block_row_offset   = access_block_row_offset[block_id] ;
                             auto block_row_size    = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;
                             for(int k=0;k<block_row_size;++k)
                             {
                               auto kcol = (block_row_offset+k)*ellpack_size+local_id ;
                               std::size_t col = access_cols[kcol] ;
                               if(col==global_id)
                               {
                                 // Copy Diag Matrix in A
                                 for(int i=0;i<N;++i)
                                   for(int j=0;j<N;++j)
                                     A[tile._ij(local_id,i,j)] = matrix[tile._ijk(k,i,j)+local_id] ;
                               }
                             }
                          }
                        });
        });
    }
    // clang-format on
  }

  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::computeDiag(ValueBufferType& y) const
  {
    this->computeDiag(y, SYCLEnv::instance()->internal()->queue());
  }

  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::computeBlockDiag(ValueBufferType& y) const
  {
    this->computeBlockDiag(y, SYCLEnv::instance()->internal()->queue());
  }


  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::multInvDiag(ValueBufferType& y, sycl::queue& queue) const
  {
    throw NotImplementedException(
      A_FUNCINFO, "MatrixInternal<ValueT, EllPackSize>::multInvDiag not implemented");
  }

  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::multInvDiag(ValueBufferType& y) const
  {
    this->multInvDiag(y, SYCLEnv::instance()->internal()->queue());
  }

  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::computeInvDiag(ValueBufferType& y, sycl::queue& queue) const
  {

    auto device = queue.get_device();

    auto num_groups = queue.get_device().get_info<sycl::info::device::max_compute_units>();
    // getting the maximum work group size per thread
    auto max_work_group_size = queue.get_device().get_info<sycl::info::device::max_work_group_size>();

    // clang-format off
    int N                  = this->m_N;
    int NxN                = this->m_NxN;
    std::size_t pack_size  = ellpack_size ;
    auto nrows             = m_profile->getNRows() ;
    auto nnz               = m_profile->getNnz() ;

    auto internal_profile  = m_profile->internal() ;
    auto& kcol             = internal_profile->getKCol() ;
    auto& block_row_offset = internal_profile->getBlockRowOffset() ;
    auto& block_cols       = internal_profile->getBlockCols() ;

    auto blocks_needed     = (nrows + ellpack_size - 1) / ellpack_size;
    auto blocks_target     = std::max(blocks_needed, num_groups * 4UL);
    auto total_threads     = blocks_target * ellpack_size;

      // COMPUTE VALUES
    queue.submit([&](sycl::handler& cgh)
                 {
                   auto access_block_row_offset = block_row_offset.template get_access<sycl::access::mode::read>(cgh);
                   auto access_cols             = block_cols.template get_access<sycl::access::mode::read>(cgh);
                   auto access_values           = m_values.template get_access<sycl::access::mode::read>(cgh);
                   auto access_y                = y.template get_access<sycl::access::mode::read_write>(cgh);
                   if(N==1)
                   {
                     //sycl::local_accessor<ValueType, 1> lds_x{pack_size, cgh};
                     sycl::nd_range<1> r{sycl::range<1>{total_threads},sycl::range<1>{pack_size}};

                     cgh.parallel_for<class compute_inv_diag>(r,
                        [=](sycl::nd_item<1> item_id)
                        {
                          auto local_id  = item_id.get_local_id(0);
                          auto global_id = item_id.get_global_id(0);
                          for (auto i = global_id; i < nrows; i += item_id.get_global_range()[0])
                          {
                             auto block_id = i/pack_size ;
                             //auto local_id = i%ellpack_size ;

                             int begin = access_block_row_offset[block_id];
                             int end   = access_block_row_offset[block_id+1];
                             for(int k=begin;k<end;++k)
                             {
                               auto kcol = k*pack_size+local_id ;
                               if((access_cols[kcol])==int(i) && (access_values[kcol]!=0) )
                                 access_y[i] = 1./access_values[kcol] ;
                             }
                          }
                        });

                     /*
                     cgh.parallel_for<class compute_inv_diag>(
                        sycl::range<1>{total_threads},
                        [=] (sycl::item<1> item_id)
                        {
                          auto id = item_id.get_id(0);
                          //auto local_id  = item_id.get_local_id(0);
                          //auto block_id  = item_id.get_group(0) ;
                          //auto global_id = item_id.get_global_id(0);

                          for (auto i = id; i < nrows; i += item_id.get_range()[0])
                          {
                             auto block_id = i/ellpack_size ;
                             auto local_id = i%ellpack_size ;*/

                   }
                   else
                   {
                     //sycl::local_accessor<ValueType, 1> lds_x{pack_size, cgh};
                     sycl::nd_range<1> r{sycl::range<1>{total_threads},sycl::range<1>{pack_size}};
                     cgh.parallel_for<class compute_inv_diagN>(r,
                        [=](sycl::nd_item<1> item_id)
                        {
                          auto local_id  = item_id.get_local_id(0);
                          auto global_id = item_id.get_global_id(0);
                          for (auto i = global_id; i < nrows; i += item_id.get_global_range()[0])
                          {
                             auto block_id = i/pack_size ;

                             int begin = access_block_row_offset[block_id];
                             int end   = access_block_row_offset[block_id+1];

                             for(int k=begin;k<end;++k)
                             {
                               auto kcol = k*pack_size+local_id ;
                               std::size_t col = access_cols[kcol] ;
                               if(col==i)
                               {
                                 for(int ieq=0;ieq<N;++ieq)
                                 {
                                   auto kval = k*NxN + ieq*N + ieq ;
                                   auto diag = access_values[kval*pack_size+local_id] ;
                                   if(diag!=0)
                                     access_y[i*N+ieq] = 1./diag;
                                   else
                                     access_y[i*N+ieq] = 1.;
                                 }
                               }
                             }
                          }
                        });

                             /*
                     cgh.parallel_for<class compute_inv_diagN>(
                        sycl::range<1>{total_threads},
                        [=] (sycl::item<1> item_id)
                        {
                          auto id = item_id.get_id(0);
                          //auto local_id  = item_id.get_local_id(0);
                          //auto block_id  = item_id.get_group(0) ;
                          //auto global_id = item_id.get_global_id(0);

                          for (std::size_t i = id; i < nrows; i += item_id.get_range()[0])
                          {
                             auto block_id = i/pack_size ;
                             auto local_id = i%pack_size ;
*/
                   }
                 });
    /*
    sycl::host_accessor<ValueT, 1, sycl::access::mode::read> h_acc(y);
    sycl::host_accessor<ValueT, 1, sycl::access::mode::read> mat_acc(m_values);
    sycl::host_accessor<int, 1, sycl::access::mode::read> kcol_acc(block_row_offset);
    sycl::host_accessor<int, 1, sycl::access::mode::read> cols_acc(block_cols);
    for(int irow=0;irow<nrows;++irow)
    {
      auto ib=irow/ellpack_size ;
      auto il=irow%ellpack_size ;
      std::cout<<"MAT["<<irow<<","<<ib<<"]:";
      for(int k=kcol_acc[ib];k<kcol_acc[ib+1];++k)
      {
          std::cout<<"("<<cols_acc[k*ellpack_size+il]<<",";
          for(int i=0;i<N;++i)
            for(int j=0;j<N;++j)
              std::cout<<mat_acc[(k*NxN+i*N+j)*ellpack_size+il]<<",";
          std::cout<<")"<<std::endl;
      }
    }
    for(int irow=0;irow<nrows;++irow)
    {
      auto ib=irow/ellpack_size ;
      auto il=irow%ellpack_size ;
      std::cout<<"DIAG["<<irow<<","<<il<<"]:";
      for(int i=0;i<N;++i)
          std::cout<<h_acc[il*N+i]<<",";
      std::cout<<std::endl;
    }*/
    // clang-format on
  }

  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::computeInvBlockDiag(ValueBufferType& y, sycl::queue& queue) const
  {

    auto device = queue.get_device();

    auto num_groups = queue.get_device().get_info<sycl::info::device::max_compute_units>();
    // getting the maximum work group size per thread
    auto max_work_group_size = queue.get_device().get_info<sycl::info::device::max_work_group_size>();
    // building the best number of global thread
    auto total_threads = num_groups * ellpack_size;

    // clang-format off
    int N      = this->m_N;
    int NxN    = this->m_NxN;
    int pack_size = ellpack_size ;
    auto nrows = m_profile->getNRows() ;
    auto nnz   = m_profile->getNnz() ;

    assert(y.size()>=NxN*nrows) ;

    auto internal_profile  = m_profile->internal() ;
    auto& kcol             = internal_profile->getKCol() ;
    auto& block_row_offset = internal_profile->getBlockRowOffset() ;
    auto& block_cols       = internal_profile->getBlockCols() ;
    {
      ValueBufferType buffer (sycl::range<1>(internal_profile->m_block_nrows*NxN*pack_size)) ;
      // COMPUTE VALUES
      queue.submit([&](sycl::handler& cgh)
                   {
                     auto access_block_row_offset = block_row_offset.template get_access<sycl::access::mode::read>(cgh);
                     auto access_cols             = block_cols.template get_access<sycl::access::mode::read>(cgh);
                     auto matrix                  = m_values.template get_access<sycl::access::mode::read>(cgh);
                     auto access_y                = y.template get_access<sycl::access::mode::read_write>(cgh);
                     auto A                       = buffer.template get_access<sycl::access::mode::read_write>(cgh);

                     auto lu = LU<decltype(matrix),decltype(access_y),decltype(A)>{N,matrix} ;
                     //sycl::local_accessor<ValueT,1> local_mem(sycl::range<1>(pack_size*NxN), cgh);

                     cgh.parallel_for<class compute_inv_block_diag>(
                        sycl::range<1>{total_threads},
                        [=] (sycl::item<1> item_id)
                        {
                          auto id = item_id.get_id(0);
                          //auto local_id  = item_id.get_local_id(0);
                          //auto block_id  = item_id.get_group(0) ;
                          //auto global_id = item_id.get_global_id(0);

                          for (std::size_t global_id = id; global_id < nrows; global_id += item_id.get_range()[0])
                          {
                             auto block_id = global_id/pack_size ;
                             auto local_id = global_id%pack_size ;

                             int begin  = access_block_row_offset[block_id];
                             int end    = access_block_row_offset[block_id+1];
                             for(int k=begin;k<end;++k)
                             {
                               auto kcol = k*pack_size+local_id ;
                               std::size_t col = access_cols[kcol] ;
                               if(col==global_id)
                               {
                                 lu.factorize(global_id,
                                              local_id,
                                              block_id,
                                              k,
                                              A);

                                 lu.inverse(global_id,
                                            local_id,
                                            block_id,
                                            A,
                                            access_y);
                                 /*
                                 {
                                   // Copy Diag Matrix in A
                                   for(int i=0;i<N;++i)
                                     for(int j=0;j<N;++j)
                                       A[tile._ij(local_id,i,j)] = matrix[tile._ijk(k,i,j)+local_id] ;

                                   //Factorize A = LU
                                   for (int k = 0; k < N; ++k)
                                   {
                                     assert(A[tile._ij(local_id,k,k)] != 0);
                                     A[tile._ij(global_id,k,k)] = 1 / A[tile._ij(global_id,k,k)];
                                     for (int i = k + 1; i < N; ++i) {
                                       A[tile._ij(global_id,i,k)] *= A[tile._ij(global_id,k,k)];
                                     }
                                     for (int i = k + 1; i < N; ++i) {
                                       for (int j = k + 1; j < N; ++j) {
                                         A[tile._ij(global_id,i,j)] -= A[tile._ij(global_id,i,k)] * A[tile._ij(global_id,k,j)];
                                       }
                                     }
                                   }

                                   // SET Y to Id
                                   for(int i=0;i<N;++i)
                                     for(int j=0;j<N;++j)
                                       access_y[tile._ij(global_id,i,j)] = 0. ;
                                   for(int i=0;i<m_N;++i)
                                     access_y[tile._ij(global_id,i,i)] = 1. ;

                                   // L solve
                                   for (int i = 1; i < N; ++i)
                                   {
                                     for (int j = 0; j < i; ++j)
                                     {
                                       for(int k=0;k<N;++k)
                                         access_y[tile._ij(global_id,i,k)] -= A[tile._ij(global_id,i,j)] * access_y[tile._ij(global_id,j,k)];
                                     }
                                   }

                                   // U solve
                                   for (int i = N - 1; i >= 0; --i)
                                   {
                                     for (int j = N - 1; j > i; --j)
                                     {
                                       for(int k=0;k<N;++k)
                                         access_y[tile._ij(global_id,i,k)] -= A[tile._ij(global_id,i,j)] * access_y[tile._ij(global_id,j,k)];
                                     }
                                     for(int k=0;k<N;++k)
                                       access_y[tile._ij(global_id,i,k)] *= A[tile._ij(global_id,i,i)];
                                   }
                                 }*/
                               }
                             }
                          }
                        });
        });
    }
#ifdef PRINT_DEBUG_INFO
    {
      sycl::host_accessor<ValueT, 1, sycl::access::mode::read> h_acc(y);
      sycl::host_accessor<ValueT, 1, sycl::access::mode::read> mat_acc(m_values);
      sycl::host_accessor<int, 1, sycl::access::mode::read> kcol_acc(block_row_offset);
      sycl::host_accessor<int, 1, sycl::access::mode::read> cols_acc(block_cols);
      std::vector<ValueT> test_y(nrows*NxN) ;
      std::vector<ValueT> test_A(internal_profile->m_block_nrows*NxN*pack_size) ;
      auto lu = LU<decltype(mat_acc),decltype(test_y.data()),decltype(test_A.data())>{N,mat_acc} ;
      for(int irow=0;irow<nrows;++irow)
      {
        auto ib=irow/ellpack_size ;
        auto il=irow%ellpack_size ;
        alien_info([&] {
          cout() <<"MAT["<<irow<<","<<ib<<"]:";
        });
        for(int k=kcol_acc[ib];k<kcol_acc[ib+1];++k)
        {
          alien_info([&] {
            cout() <<"\tCOLS["<<k<<"] = "<<cols_acc[k*pack_size+il];
          });
            /*
            for(int i=0;i<N;++i)
            {
              for(int j=0;j<N;++j)
                std::cout<<mat_acc[(k*NxN+i*N+j)*pack_size+il]<<" ";
              std::cout<<std::endl;
            }*/
            if(cols_acc[k*pack_size+il]==irow)
            {

              alien_info([&] {
                cout() <<"\tCOMPUTE INVERSE["<<cols_acc[k*pack_size+il]<<"]" ;
                for(int i=0;i<N;++i)
                {
                  for(int j=0;j<N;++j)
                    cout()<<mat_acc[(k*NxN+i*N+j)*pack_size+il]<<" ";
                }
              });
              lu.factorize(irow,
                          il,
                          ib,
                          k,
                          test_A.data());

              lu.inverse(irow,
                         il,
                         ib,
                         test_A.data(),
                         test_y.data());

              alien_info([&] {
              for(int i=0;i<N;++i)
              {
                for(int j=0;j<N;++j)
                  std::cout<<test_y[irow*NxN+i*N+j]<<",";
                std::cout<<std::endl;
              }
              });
            }
        }
      }
      for(int irow=0;irow<nrows;++irow)
      {
        auto ib=irow/ellpack_size ;
        auto il=irow%ellpack_size ;
        alien_info([&] {
           cout()<<"INV BLOCK DIAG["<<irow<<","<<il<<"]:\n";
            for(int i=0;i<N;++i)
            {
              for(int j=0;j<N;++j)
                cout()<<h_acc[irow*NxN+i*N+j]<<",";
              //std::cout<<std::endl;
            }
        });
      }
    }
#endif
    // clang-format on
  }

  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::computeInvDiag(ValueBufferType& y) const
  {
    this->computeInvDiag(y, SYCLEnv::instance()->internal()->queue());
  }

  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::computeInvBlockDiag(ValueBufferType& y) const
  {
    this->computeInvBlockDiag(y, SYCLEnv::instance()->internal()->queue());
  }


  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::scal(ValueBufferType& y, sycl::queue& queue)
  {

    auto device = queue.get_device();

    auto num_groups = queue.get_device().get_info<sycl::info::device::max_compute_units>();
    // getting the maximum work group size per thread
    auto max_work_group_size = queue.get_device().get_info<sycl::info::device::max_work_group_size>();
    // building the best number of global thread
    auto total_threads = num_groups * ellpack_size;

    // clang-format off
    auto nrows = m_profile->getNRows() ;
    auto nnz   = m_profile->getNnz() ;

    auto internal_profile  = m_profile->internal() ;
    auto& kcol             = internal_profile->getKCol() ;
    auto& block_row_offset = internal_profile->getBlockRowOffset() ;
    auto& block_cols       = internal_profile->getBlockCols() ;
    {
      // COMPUTE VALUES
      queue.submit([&](sycl::handler& cgh)
                   {
                     auto access_block_row_offset = block_row_offset.template get_access<sycl::access::mode::read>(cgh);
                     auto access_cols             = block_cols.template get_access<sycl::access::mode::read>(cgh);
                     auto access_values           = m_values.template get_access<sycl::access::mode::read_write>(cgh);
                     auto access_y                = y.template get_access<sycl::access::mode::read>(cgh);


                     cgh.parallel_for<class scal_matrix>(sycl::range<1>{total_threads},
                                                          [=] (sycl::item<1> item_id)
                                                          {
                                                            auto id = item_id.get_id(0);
                                                            //auto local_id  = item_id.get_local_id(0);
                                                            //auto block_id  = item_id.get_group(0) ;
                                                            //auto global_id = item_id.get_global_id(0);

                                                            for (auto i = id; i < nrows; i += item_id.get_range()[0])
                                                            {
                                                               auto block_id = i/ellpack_size ;
                                                               auto local_id = i%ellpack_size ;

                                                               int block_row_offset   = access_block_row_offset[block_id]*ellpack_size ;
                                                               auto block_row_size    = access_block_row_offset[block_id+1]-access_block_row_offset[block_id] ;
                                                               for(int j=0;j<block_row_size;++j)
                                                               {
                                                                 auto k = block_row_offset+j*ellpack_size+local_id ;
                                                                 access_values[k] *= access_y[i] ;
                                                               }
                                                            }
                                                          });
                   });
    }

    if(m_ext_profile)
    {

      auto interface_nrows = m_ext_profile->getNRows();
      auto ext_nnz         = m_ext_profile->getNnz();
      auto ext_block_nnz   = m_ext_profile->getBlockNnz();

      auto ext_internal_profile  = m_ext_profile->internal();
      auto& ext_block_row_offset = ext_internal_profile->getBlockRowOffset();

      {
        queue.submit([&](sycl::handler& cgh)
                     {
                       auto access_block_row_offset = ext_block_row_offset.template get_access<sycl::access::mode::read>(cgh);
                       auto access_block_values     = m_ext_values->template get_access<sycl::access::mode::read_write>(cgh);
                       auto access_row_ids          = m_interface_row_ids->template get_access<sycl::access::mode::read>(cgh);
                       auto access_y                = y.template get_access<sycl::access::mode::read>(cgh);

                       cgh.parallel_for<class set_matrix_values7>(sycl::range<1>{total_threads},
                                                                   [=] (sycl::item<1> item_id)
                                                                   {
                                                                     auto id = item_id.get_id(0);

                                                                     for (auto i = id; i < interface_nrows; i += item_id.get_range()[0])
                                                                     {
                                                                        auto block_id = i/ellpack_size ;
                                                                        auto local_id = i%ellpack_size ;
                                                                        auto begin    = access_block_row_offset[block_id] ;
                                                                        auto end      = access_block_row_offset[block_id+1] ;

                                                                        for(int k=begin;k<end;++k)
                                                                        {
                                                                          access_block_values[k*ellpack_size+local_id] *= access_y[access_row_ids[i]] ;
                                                                        }
                                                                     }
                                                                  });
                       });
      }
    }
  }

  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::scal(ValueBufferType& y)
  {
    this->scal(y, SYCLEnv::instance()->internal()->queue());
  }

  template <typename ValueT, int EllPackSize>
  void MatrixInternal<ValueT, EllPackSize>::
  copyDevicePointers(int local_offset,
                     std::size_t nrows,
                     std::size_t nnz,
                     int* rows,
                     int* ncols,
                     int* cols,
                     ValueT* values) const
  {
#ifdef PRINT_DEBUG_INFO
    alien_info([&] {
      cout()<<"SYCLMATRIX COPY DEVICE POINTERS : "<<nrows<<" "<<nnz;
    });
#endif

    auto env = SYCLEnv::instance() ;
    auto max_num_threads = env->maxNumThreads() ;
    auto& queue = env->internal()->queue() ;
    auto pack_size         = ellpack_size;

    auto internal_profile  = m_profile->internal() ;
    auto& kcol             = internal_profile->getKCol() ;
    auto& block_row_offset = internal_profile->getBlockRowOffset() ;
    auto& block_cols       = internal_profile->getBlockCols() ;

    auto local_row_size    = m_profile->localRowSize();
    if(local_row_size == nullptr)
    {

      queue.submit( [&](sycl::handler& cgh)
                   {
                     auto acc_val   = m_values.template get_access<sycl::access::mode::read>(cgh);
                     auto acc_bkcol = block_row_offset.template get_access<sycl::access::mode::read>(cgh);
                     auto acc_cols  = block_cols.template get_access<sycl::access::mode::read>(cgh);
                     auto acc_kcol  = kcol.template get_access<sycl::access::mode::read>(cgh);
                     cgh.parallel_for<class copy_device_ptr>(
                         sycl::range<1>{max_num_threads},
                         [=] (sycl::item<1> itemId)
                         {
                             auto id = itemId.get_id(0);
                             for (auto i = id; i < nrows; i += itemId.get_range()[0])
                             {
                               auto block_id = i / pack_size ;
                               auto local_id = i % pack_size ;

                               int start    = acc_kcol[i] ;
                               int end      = acc_kcol[i+1] ;

                               rows[i]       = (int) (local_offset + i) ;
                               ncols[i]      = end - start ;

                               auto bk  = acc_bkcol[block_id];

                               for(int k=start;k<end;++k)
                               {
                                 values[k] = acc_val[bk*pack_size+local_id] ;
                                 cols[k]   = acc_cols[bk*pack_size+local_id] ;
                                 ++bk;
                               }
                             }
                         });
                   }).wait();
#ifdef PRINT_DEBUG_INFO
      {
        std::vector<ValueT> h_data(nnz) ;
        queue.memcpy(h_data.data(), values, nnz * sizeof(ValueT)).wait();
        std::vector<int> h_cols(nnz) ;
        queue.memcpy(h_cols.data(), cols, nnz * sizeof(int)).wait();
        std::vector<int> h_ncols(nrows) ;
        queue.memcpy(h_ncols.data(), ncols, nrows * sizeof(int)).wait();
        sycl::host_accessor<int, 1, sycl::access::mode::read> h_kcol(kcol);
        sycl::host_accessor<int, 1, sycl::access::mode::read> h_bkcol(block_row_offset);
        sycl::host_accessor<int, 1, sycl::access::mode::read> h_bcols(block_cols);
        sycl::host_accessor<ValueT, 1, sycl::access::mode::read> h_bvalues(m_values);
        alien_info(
           [&]
           {
              cout()<<"SYCL DEVICE COPY : "<<nrows<<" "<<nnz;
              for(std::size_t irow=0;irow<nrows;++irow)
              {
                cout()<<"MAT["<<irow<<","<<h_ncols[irow]<<"]";
                auto block_id = irow / pack_size ;
                auto local_id = irow % pack_size ;
                auto boffset = h_bkcol[block_id] ;
                for(int k=h_kcol[irow];k<h_kcol[irow+1];++k)
                {
                  cout()<<'\t'<<h_cols[k]<<" "<<h_data[k]<<" "
                              <<h_bcols[boffset*pack_size+local_id]<<" "<<h_bvalues[boffset*pack_size+local_id]<<" ";
                  ++boffset ;
                }
                //std::cout<<std::endl ;
              }
           });
      }
#endif
    }
    else
    {

      IndexBufferType lrowsize(local_row_size, sycl::range<1>(nrows));
      queue.submit( [&](sycl::handler& cgh)
                   {
                     auto acc_val       = m_values.template get_access<sycl::access::mode::read>(cgh);
                     auto acc_bkcol     = block_row_offset.template get_access<sycl::access::mode::read>(cgh);
                     auto acc_cols      = block_cols.template get_access<sycl::access::mode::read>(cgh);
                     auto acc_kcol      = kcol.template get_access<sycl::access::mode::read>(cgh);
                     auto acc_lrowsize  = lrowsize.template get_access<sycl::access::mode::read>(cgh);
                     cgh.parallel_for<class copy_device_ptr>(
                         sycl::range<1>{max_num_threads},
                         [=] (sycl::item<1> itemId)
                         {
                             auto id = itemId.get_id(0);
                             for (auto i = id; i < nrows; i += itemId.get_range()[0])
                             {
                               auto block_id = i/pack_size ;
                               auto local_id = i%pack_size ;

                               int begin     = acc_bkcol[block_id] ;
                               int end       = acc_bkcol[block_id+1] ;
                               int row_size  = acc_kcol[i+1] - acc_kcol[i];
                               int lrow_size = acc_lrowsize[i] ;
                               rows[i]       = (int) (local_offset + i) ;
                               ncols[i]      = row_size ;

                               auto offset   = acc_kcol[i];

                               for(int k=begin;k<end;++k)
                               {
                                 auto j = k-begin ;
                                 if(j<lrow_size)
                                 {
                                   values[offset+j] = acc_val[k*pack_size+local_id];
                                   cols[offset+j]   = local_offset + acc_cols[k*pack_size+local_id];
                                 }
                               }
                             }
                         });
                   });

      assert(m_ext_profile) ;

      auto interface_nrows = m_ext_profile->getNRows();
      auto ext_nnz         = m_ext_profile->getNnz();
      auto ext_block_nnz   = m_ext_profile->getBlockNnz();

      auto ext_internal_profile  = m_ext_profile->internal();
      auto& ext_block_row_offset = ext_internal_profile->getBlockRowOffset();
      auto& ext_block_cols       = ext_internal_profile->getBlockCols() ;

      queue.submit([&](sycl::handler& cgh)
                   {
                     auto acc_kcol             = kcol.template get_access<sycl::access::mode::read>(cgh);
                     auto acc_ext_bkcol        = ext_block_row_offset.template get_access<sycl::access::mode::read>(cgh);
                     auto acc_ext_cols         = ext_block_cols.template get_access<sycl::access::mode::read>(cgh);
                     auto acc_ext_values       = m_ext_values->template get_access<sycl::access::mode::read_write>(cgh);
                     auto acc_row_ids          = m_interface_row_ids->template get_access<sycl::access::mode::read>(cgh);
                     auto acc_lrowsize         = lrowsize.template get_access<sycl::access::mode::read>(cgh);
                     auto acc_recv_uids        = m_recv_uids->template get_access<sycl::access::mode::read>(cgh);

                     cgh.parallel_for<class ext_copy_device_ptr>(
                         sycl::range<1>{max_num_threads},
                         [=] (sycl::item<1> item_id)
                         {
                           auto id = item_id.get_id(0);

                           for (auto i = id; i < interface_nrows; i += item_id.get_range()[0])
                           {
                              auto block_id = i / pack_size ;
                              auto local_id = i % pack_size ;
                              auto begin    = acc_ext_bkcol[block_id] ;
                              auto end      = acc_ext_bkcol[block_id+1] ;

                              auto row_id   = acc_row_ids[i];
                              int row_size  = acc_kcol[row_id+1] - acc_kcol[row_id];
                              int lrow_size = acc_lrowsize[row_id] ;
                              auto offset   = acc_kcol[row_id] + lrow_size;

                              for(int k=begin;k<end;++k)
                              {
                                auto j = k-begin ;
                                if(j<row_size-lrow_size)
                                {
                                  values[offset+j] = acc_ext_values[k*pack_size+local_id] ;
                                  cols[offset+j]   = acc_recv_uids[acc_ext_cols[k*pack_size+local_id]] ;
                                }
                              }
                           }
                        });
                     });
#ifdef PRINT_DEBUG_INFO
        {
          std::vector<ValueT> h_data(nnz) ;
          queue.memcpy(h_data.data(), values, nnz * sizeof(ValueT)).wait();
          std::vector<int> h_cols(nnz) ;
          queue.memcpy(h_cols.data(), cols, nnz * sizeof(int)).wait();

          sycl::host_accessor<int, 1, sycl::access::mode::read> h_kcol(kcol);
          sycl::host_accessor<int, 1, sycl::access::mode::read> h_bkcol(ext_block_row_offset);
          sycl::host_accessor<int, 1, sycl::access::mode::read> h_bcols(ext_block_cols);
          sycl::host_accessor<int, 1, sycl::access::mode::read> h_row_ids(*m_interface_row_ids);
          sycl::host_accessor<int, 1, sycl::access::mode::read> h_recv_uids(*m_recv_uids);
          sycl::host_accessor<ValueT, 1, sycl::access::mode::read> h_values(*m_ext_values);

          alien_info([&]
                     {
                        for(std::size_t i=0;i<interface_nrows;++i)
                        {
                          auto block_id = i / pack_size ;
                          auto local_id = i % pack_size ;

                          auto row_id   = h_row_ids[i];

                          int begin    = h_bkcol[block_id] ;
                          int end      = h_bkcol[block_id+1] ;
                          int row_size = h_kcol[row_id+1] - h_kcol[row_id];
                          int lrow_size = local_row_size[row_id] ;

                          auto offset   = h_kcol[row_id] + lrow_size;
                          /*
                          cout()<<"KCOL["<<i<<" "<<row_id<<"] = "<<h_kcol[row_id]
                                   <<" ROW SIZE = "<<row_size
                                   <<" LOCAL ROW SIZE = "<<lrow_size ;

                          for(int k=begin;k<end;++k)
                          {
                            auto j = k-begin ;
                            if(j<row_size-lrow_size)
                            {
                              cout() << "\t\t("<<h_recv_uids[h_bcols[k*pack_size+local_id]]
                                      <<","<<h_bcols[k*pack_size+local_id]
                                      <<","<<h_values[k*pack_size+local_id]<<")" ;
                            }
                          }*/
                          cout()<<"CXR ["<<row_id<<"] = "<<h_kcol[row_id]<<" "<<h_kcol[row_id+1]<<" "<<lrow_size<<" "<<row_size ;
                          for (int k = h_kcol[row_id]; k < h_kcol[row_id + 1]; ++k)
                          {
                            cout() << "\t\t(" << h_cols[k] << "," << h_data[k] << ")";
                          }
                        }
                     });
          /*
          alien_info([&] {
            cout()<<"SYCL DEVICE COPY : "<<nrows<<" "<<nnz<<" "<<ext_nnz<<" "<<interface_nrows;
          for(int irow=0;irow<nrows;++irow)
          {
            std::cout<<"COPY MAT["<<irow<<"]:"<<local_row_size[irow]<<" "<<h_kcol[irow+1]-h_kcol[irow];
            for(int k=h_kcol[irow];k<h_kcol[irow+1];++k)
            {
              std::cout<<h_cols[k]<<" "<<h_data[k]<<" ";
            }
            std::cout<<std::endl ;
          }
          });*/
        }
#endif
    }
  }
} // namespace SYCLInternal




template <typename ValueT>
SYCLBEllPackMatrix<ValueT>::SYCLBEllPackMatrix()
: IMatrixImpl(nullptr, AlgebraTraits<BackEnd::tag::sycl>::name())
, m_send_policy(SimpleCSRInternal::CommProperty::ASynch)
, m_recv_policy(SimpleCSRInternal::CommProperty::ASynch)
{}

template <typename ValueT>
SYCLBEllPackMatrix<ValueT>::SYCLBEllPackMatrix(const MultiMatrixImpl* multi_impl)
: IMatrixImpl(multi_impl, AlgebraTraits<BackEnd::tag::sycl>::name())
, m_send_policy(SimpleCSRInternal::CommProperty::ASynch)
, m_recv_policy(SimpleCSRInternal::CommProperty::ASynch)
{}

template <typename ValueT>
SYCLBEllPackMatrix<ValueT>::~SYCLBEllPackMatrix()
{
#ifdef ALIEN_USE_PERF_TIMER
  m_timer.printInfo("SYCLBELLPACK-MATRIX");
#endif
}

template <typename ValueT>
bool SYCLBEllPackMatrix<ValueT>::
initMatrix(Arccore::MessagePassing::IMessagePassingMng* parallel_mng,
           Integer local_offset,
           Integer global_size,
           std::size_t nrows,
           int const* kcol,
           int const* cols,
           SimpleCSRInternal::DistStructInfo const& matrix_dist_info,
           int block_size)
{
#ifdef PRINT_DEBUG_INFO
  alien_debug([&] {
    cout()<<"SYCLBellPackMatrix::initMatrix : "<<local_offset<<" "<<nrows<<" "<<global_size;
    cout()<<"ParalleMng : "<<parallel_mng;
  });
#endif
  ALIEN_MEM_TRACE("SYCLBEllPackMatrix::initMatrix-start");
  m_nproc = 1;
  m_myrank = 0;
  m_parallel_mng = parallel_mng;
  if (parallel_mng) {
    m_nproc = m_parallel_mng->commSize();
    m_myrank = m_parallel_mng->commRank();
  }
  m_is_parallel = (m_nproc > 1);


  m_matrix_dist_info.copy(matrix_dist_info);

  m_ellpack_size = PKSIZE;
  if (m_nproc > 1)
  {
    m_local_size   = nrows;
    m_local_offset = local_offset;
    m_global_size  = global_size;

    m_ghost_size = m_matrix_dist_info.m_ghost_nrow;

    auto& local_row_size = m_matrix_dist_info.m_local_row_size;
    auto sorted_cols = m_matrix_dist_info.m_cols.data();

    std::size_t block_nrows = ProfileInternalType::nbBlocks(nrows);

    ProfileInternalType::computeBlockRowOffset(m_block_row_offset, nrows, kcol);

    // clang-format off
    alien_debug([&] {
                      cout() << "OFFSET = "<<m_local_offset ;
                      cout() << "NROWS  = "<<nrows;
                      cout() << "NNZ    = "<<kcol[nrows];
                      cout() << "BNROWS = "<<block_nrows;
                      cout() << "BNNZ   = "<<m_block_row_offset[block_nrows];
                    });
    // clang-format on
    //Universe().traceMng()->flush();
    m_profilePKSIZE.reset( new ProfileInternalType{ nrows,
                                                  kcol,
                                                  sorted_cols,
                                                  m_block_row_offset.data(),
                                                  local_row_size.data() });

    m_matrixPKSIZE.reset(new MatrixInternalType{ m_profilePKSIZE.get(), block_size });

    // EXTRACT EXTERNAL PROFILE
    std::size_t interface_nrows = m_matrix_dist_info.m_interface_nrow;
    std::vector<int> ext_kcol(interface_nrows + 1);

    int ext_nnz = 0;
    for (std::size_t i = 0; i < interface_nrows; ++i) {
      auto id = m_matrix_dist_info.m_interface_rows[i];
      ext_kcol[i] = ext_nnz;
      ext_nnz += kcol[id + 1] - kcol[id] - local_row_size[id];
    }
    ext_kcol[interface_nrows] = ext_nnz;

    std::vector<int> ext_cols(ext_nnz);
    {
      int jcol = 0;
      for (std::size_t i = 0; i < interface_nrows; ++i) {
        auto id = m_matrix_dist_info.m_interface_rows[i];
        for (int k = kcol[id] + local_row_size[id]; k < kcol[id + 1]; ++k) {
          ext_cols[jcol++] = (int)(sorted_cols[k] - nrows);
        }
      }
    }

    std::size_t ext_block_nrows = ProfileInternalType::nbBlocks(interface_nrows);
    ProfileInternalType::computeBlockRowOffset(m_ext_block_row_offset, interface_nrows, ext_kcol.data());
    // clang-format off
    alien_debug([&] {
                      cout() << "EXT NROWS  = "<<interface_nrows;
                      cout() << "EXT NNZ    = "<<ext_kcol[interface_nrows];
                      cout() << "EXT BNROWS = "<<ext_block_nrows;
                      cout() << "EXT BNNZ   = "<<m_block_row_offset[ext_block_nrows];
                    });
    // clang-format on

    m_ext_profilePKSIZE.reset( new ProfileInternalType{ interface_nrows,
                                                      ext_kcol.data(),
                                                      ext_cols.data(),
                                                      m_ext_block_row_offset.data(),
                                                      nullptr });

    m_matrixPKSIZE->m_ext_profile = m_ext_profilePKSIZE.get();
    typedef typename MatrixInternalType::IndexBufferType IndexBufferType;
    m_matrixPKSIZE->m_h_interface_row_ids = m_matrix_dist_info.m_interface_rows.data();
    m_matrixPKSIZE->m_interface_row_ids.reset(new IndexBufferType{ m_matrix_dist_info.m_interface_rows.data(),
                                                                 m_matrix_dist_info.m_interface_rows.size() });

    m_matrixPKSIZE->m_send_ids.reset(new IndexBufferType{ m_matrix_dist_info.m_send_info.m_ids.data(),
                                                        m_matrix_dist_info.m_send_info.m_ids.size() });
    m_matrixPKSIZE->m_recv_ids.reset(new IndexBufferType{ m_matrix_dist_info.m_recv_info.m_ids.data(),
                                                        m_matrix_dist_info.m_recv_info.m_ids.size() });
    m_matrixPKSIZE->m_recv_uids.reset(new IndexBufferType{ m_matrix_dist_info.m_recv_info.m_uids.data(),
                                                         m_matrix_dist_info.m_recv_info.m_uids.size() });
  }
  else
  {
    // clang-format off
    m_local_offset = 0;
    m_local_size   = nrows;
    m_global_size  = m_local_size;
    m_ghost_size   = 0;
    // clang-format on

    std::size_t block_nrows = ProfileInternalType::nbBlocks(nrows);

    ProfileInternalType::computeBlockRowOffset(m_block_row_offset, nrows, kcol);

    // clang-format off
    alien_debug([&] {
                      cout() << "NROWS  = "<<nrows;
                      cout() << "NNZ    = "<<kcol[nrows];
                      cout() << "BNROWS = "<<block_nrows;
                      cout() << "BNNZ   = "<<m_block_row_offset[block_nrows];
                    });
    // clang-format on

    m_profilePKSIZE.reset( new ProfileInternalType{ nrows,
                                                  kcol,
                                                  cols,
                                                  m_block_row_offset.data(),
                                                  nullptr });

    m_matrixPKSIZE.reset( new MatrixInternalType{ m_profilePKSIZE.get(), block_size });
    m_matrixPKSIZE->m_first_upper_ghost_index = m_matrix_dist_info.m_first_upper_ghost_index - m_local_size;
  }

  ALIEN_MEM_TRACE("SYCLBEllPackMatrix::initMatrix-end");
  return true;
}


template <typename ValueT>
void SYCLBEllPackMatrix<ValueT>::
computeSubMatrix(UniqueArray<Integer>& parent_lids,
                  SYCLBEllPackMatrix<ValueT> const& parent_matrix,
                  ConstArrayView<Integer> filter,
                  ConstArrayView<Integer> new_offset,
                  Integer my_rank)
{
  ALIEN_MEM_TRACE("SYCLBEllPackMatrix::computeSubMatrix-start");
  auto kernel = SYCLInternal::KernelInternal{} ;
  std::size_t parent_local_size = parent_matrix.m_local_size ;
  sycl::buffer<Integer> filter_buffer{filter.data(), sycl::range<1>{parent_local_size}};
  if(m_is_parallel)
  {
     //UniqueArray<Integer> all_filter(parent_matrix.m_local_size + parent_matrix.m_ghost_size);
     //std::copy(filter.begin(),filter.end(),all_filter.begin());
     std::size_t parent_ghost_size = parent_matrix.m_ghost_size ;
     sycl::buffer<Integer> all_filter_buffer{sycl::range<1>{parent_local_size + parent_ghost_size}};
     kernel.copy(filter_buffer, all_filter_buffer, parent_local_size);

     using SendRecvOp = SYCLInternal::SYCLSendRecvOp<Integer> ;
     auto op = SendRecvOp(all_filter_buffer,
                          parent_matrix.m_matrix_dist_info.m_send_info,
                          parent_matrix.internal()->getSendIds(),
                          parent_matrix.m_send_policy,
                          all_filter_buffer,
                          parent_matrix.m_matrix_dist_info.m_recv_info,
                          parent_matrix.internal()->getRecvIds(),
                          parent_matrix.m_recv_policy,
                          m_parallel_mng,
                          nullptr);
     op.start();
     op.end();
     //sycl::host_accessor h{ all_filter_buffer, sycl::read_only };
     //m_ghost_size = std::accumulate(h.begin()+parent_matrix.m_local_size, h.end(), 0);
     m_ghost_size = kernel.accumulate(all_filter_buffer, parent_matrix.m_local_size, parent_matrix.m_ghost_size);

     parent_lids.resize(m_local_size+m_ghost_size) ;
     //UniqueArray<Integer> old2new_uid(parent_matrix.m_local_size + parent_matrix.m_ghost_size);
     //old2new_uid.fill(-1) ;

     sycl::buffer<Integer> parent_lids_buffer{parent_lids.data(), sycl::range<1>{std::size_t(parent_lids.size())}};
     sycl::buffer<Integer> old2new_uid_buffer{sycl::range<1>{parent_local_size + parent_ghost_size}};
     //kernel.assign(old2new_uid, -1);
     /*
     Integer irow = 0 ;
     for (Integer i = 0; i < parent_matrix.m_local_size; ++i)
     {
       if (all_filter[i] == 1)
       {
         parent_lids[irow] = i ;
         old2new_uid[i] = m_local_offset + irow ;
         ++irow;
       }
     }
     assert(irow==m_local_size) ;
     */


     kernel.scanAndBuildLids(all_filter_buffer,
                             parent_lids_buffer,
                             old2new_uid_buffer,
                             std::size_t(parent_matrix.m_local_size),
                             std::size_t(parent_matrix.m_local_size + parent_matrix.m_ghost_size),
                             std::size_t(m_local_offset));


     {
        using SendRecvOp = SYCLInternal::SYCLSendRecvOp<Integer> ;
        auto op = SendRecvOp( old2new_uid_buffer,
                              parent_matrix.m_matrix_dist_info.m_send_info,
                              parent_matrix.internal()->getSendIds(),
                              parent_matrix.m_send_policy,
                              old2new_uid_buffer,
                              parent_matrix.m_matrix_dist_info.m_recv_info,
                              parent_matrix.internal()->getRecvIds(),
                              parent_matrix.m_recv_policy,
                              m_parallel_mng,
                              nullptr);
        op.start();
        op.end();
      }
      /*
      for (Integer i = parent_matrix.m_local_size; i < parent_matrix.m_local_size + parent_matrix.m_ghost_size; ++i)
      {
        if (all_filter[i] == 1)
        {
          parent_lids[irow] = i ;
          ++irow;
        }
      }filter_buffer
      assert(irow==m_local_size+m_ghost_size) ;
      */

     kernel.scanAndBuildLids(all_filter_buffer,
                             parent_lids_buffer,
                             old2new_uid_buffer,
                             std::size_t(parent_matrix.m_ghost_size),
                             std::size_t(parent_matrix.m_ghost_size),
                             std::size_t(m_local_offset+m_local_size));


      std::size_t nrows = new_offset[my_rank+1] - new_offset[my_rank] ;
      std::size_t parent_nrow = parent_matrix.m_local_size + parent_matrix.m_ghost_size ;
      /*
      UniqueArray<Integer> kcol(nrows + 1) ;
      kcol[0] = 0 ;
      Integer irow = 0 ;
      Integer nnz = 0 ;
      Integer interface_nrows = 0 ;
      Integer ext_nnz = 0 ;
      UniqueArray<Integer> local_row_sizes(nrows);

      for (Integer i = 0; i < parent_nrow; ++i)
      {
        if (filter[i] == 1)
        {
          kcol[irow] = nnz;
          Integer kstart = parent_kcol[i];
          Integer kend   = parent_kcol[i + 1];
          Integer local_row_size = parent_local_row_sizes[i];
          Integer icount = 0 ;
          for (Integer k = kstart; k < kstart + local_row_size; ++k)
          {
            if(filter[parent_cols[k]] == 1)
              ++icount;
          }
          local_row_sizes[irow] = icount ;
          nnz += icount;

          for (Integer k = kstart + local_row_size; k < kend; ++k)
          {
            if(filter[parent_cols[k]] == 1)
              ++icount;
          }
          if(icount>local_row_sizes[irow])
          {
            ++interface_nrows;
            ext_nnz += icount - local_row_sizes[irow] ;
          }
          ++irow;
        }
      }
      kcol[irow] = nnz ;
      assert(irow == nrows);

      UniqueArray<Integer> cols(nnz);

      UniqueArray<Integer> ext_kcol(interface_nrows+1) ;
      UniqueArray<Integer> interface_row_ids(interface_nrows) ;
      UniqueArray<Integer> ext_cols(ext_nnz);
      Integer interface_irow = 0 ;
      ext_kcol[0] = 0 ;
      ext_nnz = 0 ;
      for (Integer irow = 0; irow < nrows; ++irow)
      {
        Integer parent = parent_lid[irow];
        Integer kstart = parent_kcol[parent];
        Integer kend   = parent_kcol[parent + 1];
        Integer parent local_row_size = parent_local_row_sizes[parent];
        Integer kcount = 0;
        for (Integer k = kstart; k < kstart + local_row_size; ++k)
        {
          Integer col = parent_cols[k];
          if (filter[col] == 1)
          {
            cols[kcol[irow] + kcount] = old2new_uid[col];
            ++kcount;
          }
        }
        if(kcol[irow+1]>kcol[irow]+local_row_sizes[irow])
        {
          interface_row_ids[interface_irow] = irow;
          ext_kcol[interface_irow] = ext_nnz ;
          ++interface_irow;
        }
        kcount = 0 ;
        for (Integer k = kstart + local_row_size; k < kend; ++k)
        {
          Integer col = parent_cols[k];
          if (filter[col] == 1)
          {
            ext_cols[ext_kcol[interface_irow] + kcount] = old2new_uid[col];
            ++kcount;
          }
        }
      }
      asset(interface_irow==interface_nrows) ;
      ext_kcol[interface_irow] = ext_nnz;
      */

      sycl::buffer<Integer> kcol{ sycl::range<1>{ nrows + 1 } };
      sycl::buffer<Integer> local_row_size { sycl::range<1>{ std::max<size_t>(nrows, 1) } };
      // Temporaires : après scan, ext_off[i] = offset externe, iface[i] = indice d'interface
      sycl::buffer<Integer> ext_off{ sycl::range<1>{ nrows + 1 } };
      sycl::buffer<Integer> iface  { sycl::range<1>{ nrows + 1 } };

      auto parent_internal_profile = parent_matrix.internal()->getProfile()->internal() ;
      auto& parent_kcol  = parent_internal_profile->getKCol();
      auto& parent_bcols  = parent_internal_profile->getBlockCols();
      auto& parent_bkcol = parent_internal_profile->getBlockRowOffset();

      auto parent_ext_internal_profile = parent_matrix.internal()->m_ext_profile->internal() ;
      auto& parent_ext_bcols  = parent_ext_internal_profile->getBlockCols();
      auto& parent_ext_bkcol = parent_ext_internal_profile->getBlockRowOffset();

      sycl::buffer<Integer> parent_local_row_sizes { parent_matrix.internal()->getProfile()->localRowSize(),
                                                     sycl::range<1>{ parent_nrow }};
      sycl::buffer<Integer> parent_iface { sycl::range<1>{ parent_nrow } };

      // ── Phase 1 : comptage par ligne ─────────────────────────────────────
      kernel.rowCount(parent_bkcol,
                      parent_bcols,
                      parent_local_row_sizes,
                      parent_ext_bkcol,
                      parent_ext_bcols,
                      parent_lids_buffer,
                      all_filter_buffer,
                      kcol,
                      local_row_size,
                      ext_off,
                      iface,
                      nrows,
                      m_ellpack_size);


      // ── Phase 2 : scans exclusifs (le total atterrit dans l'élément nrows) ─
      kernel.exclusiveScanInPlace(kcol,    nrows + 1);   // kcol[nrows]    = nnz
      kernel.exclusiveScanInPlace(ext_off, nrows + 1);   // ext_off[nrows] = ext_nnz
      kernel.exclusiveScanInPlace(iface,   nrows + 1);   // iface[nrows]   = interface_nrows

      auto [nnz, ext_nnz, interface_nrows] = kernel.getCounts(kcol,ext_off,iface) ;

      sycl::buffer<Integer> cols          { sycl::range<1>{ std::max<size_t>(nnz, 1) } };
      sycl::buffer<Integer> p_bkcol       { sycl::range<1>{ std::max<size_t>(nnz, 1) } };
      sycl::buffer<Integer> interface_ids { sycl::range<1>{ std::max<size_t>(interface_nrows, 1) } };
      sycl::buffer<Integer> ext_kcol      { sycl::range<1>{ size_t(interface_nrows) + 1 } };
      sycl::buffer<Integer> ext_cols      { sycl::range<1>{ std::max<size_t>(ext_nnz, 1) } };
      sycl::buffer<Integer> ext_p_bkcol   { sycl::range<1>{ std::max<size_t>(ext_nnz, 1) } };

      kernel.fillCols(parent_bkcol,
                      parent_bcols,
                      parent_local_row_sizes,
                      parent_ext_bkcol,
                      parent_ext_bcols,
                      parent_lids_buffer,
                      old2new_uid_buffer,
                      iface,
                      parent_iface,
                      ext_off,
                      all_filter_buffer,
                      kcol,
                      cols,
                      p_bkcol,
                      interface_ids,
                      ext_kcol,
                      ext_cols,
                      ext_p_bkcol,
                      nrows,
                      interface_nrows,
                      ext_nnz,
                      m_ellpack_size);
      /*
      m_matrix_dist_info.compute(m_nproc,
                                 new_offset,
                                 m_myrank,
                                 m_parallel_mng,
                                 *m_matrix.m_profile);*/

      auto block_nrows = ProfileInternalType::nbBlocks(nrows) ;
      sycl::buffer<Integer> bkcol{ sycl::range<1>{ block_nrows + 1} };

      auto block_nnz   = ProfileInternalType::InternalType::computeBlockRowOffset(bkcol,
                                                                                  nrows,
                                                                                  block_nrows,
                                                                                  kcol);

      m_profilePKSIZE.reset( new ProfileInternalType{ nrows,
                                                      nnz,
                                                      block_nrows,
                                                      block_nnz});
      m_profilePKSIZE->m_internal =
          new ProfileInternalType::InternalType{
                                                 nrows,
                                                 nnz,
                                                 block_nrows,
                                                 block_nnz,
                                                 kcol,
                                                 cols,
                                                 bkcol
                                               };

      m_matrixPKSIZE.reset(new MatrixInternalType{ m_profilePKSIZE.get(), blockSize() });

      std::size_t ext_block_nrows = ProfileInternalType::nbBlocks(interface_nrows);
      sycl::buffer<Integer> ext_bkcol{ sycl::range<1>{ ext_block_nrows + 1} };

      auto ext_block_nnz   = ProfileInternalType::InternalType::computeBlockRowOffset(ext_bkcol,
                                                                                      interface_nrows,
                                                                                      ext_block_nrows,
                                                                                      ext_kcol);

      alien_debug([&] {
                        cout() << "EXT NROWS  = "<<interface_nrows;
                        cout() << "EXT NNZ    = "<<ext_nnz;
                        cout() << "EXT BNROWS = "<<ext_block_nrows;
                        cout() << "EXT BNNZ   = "<<ext_block_nnz;
                      });


      m_ext_profilePKSIZE.reset( new ProfileInternalType{ std::size_t(interface_nrows),
                                                          ext_nnz,
                                                          ext_block_nrows,
                                                          ext_block_nnz});

      m_ext_profilePKSIZE->m_internal =
          new ProfileInternalType::InternalType{
                                                 std::size_t(interface_nrows),
                                                 ext_nnz,
                                                 ext_block_nrows,
                                                 ext_block_nnz,
                                                 ext_kcol,
                                                 ext_cols,
                                                 ext_bkcol
                                               };

      m_matrixPKSIZE->m_ext_profile = m_ext_profilePKSIZE.get();
      typedef typename MatrixInternalType::IndexBufferType IndexBufferType;
      m_matrixPKSIZE->m_h_interface_row_ids = m_matrix_dist_info.m_interface_rows.data();
      m_matrixPKSIZE->m_interface_row_ids.reset(new IndexBufferType{ m_matrix_dist_info.m_interface_rows.data(),
                                                                    m_matrix_dist_info.m_interface_rows.size() });

      m_matrixPKSIZE->m_send_ids.reset(new IndexBufferType{ m_matrix_dist_info.m_send_info.m_ids.data(),
                                                          m_matrix_dist_info.m_send_info.m_ids.size() });
      m_matrixPKSIZE->m_recv_ids.reset(new IndexBufferType{ m_matrix_dist_info.m_recv_info.m_ids.data(),
                                                          m_matrix_dist_info.m_recv_info.m_ids.size() });
      m_matrixPKSIZE->m_recv_uids.reset(new IndexBufferType{ m_matrix_dist_info.m_recv_info.m_uids.data(),
                                                            m_matrix_dist_info.m_recv_info.m_uids.size() });
      m_matrixPKSIZE->copy(block_nnz,
                           blockSize(),
                           parent_matrix.m_matrixPKSIZE->m_values,
                           (*parent_matrix.m_matrixPKSIZE->m_ext_values),
                           parent_matrix.blockSize(),
                           kcol,
                           cols,
                           p_bkcol,
                           ext_kcol,
                           ext_cols,
                           ext_p_bkcol,
                           parent_lids_buffer,
                           all_filter_buffer) ;
  }
  else
  {
    alien_debug(
        [&]
        {
          cout() << "SYCLBEllPackMatrix::computeSubMatrix : " << parent_matrix.m_local_size;
        });

    parent_lids.resize(m_local_size) ;
    /*
    UniqueArray<Integer> old2new_uid(parent_matrix.m_local_size);
    old2new_uid.fill(-1) ;
    Integer irow = 0 ;
    for (Integer i = 0; i < matrix.m_local_size; ++i)
    {
      if (filter[i] == 1)
      {
        parent_lids[irow] = i ;
        old2new_uid[i] = irow ;
        ++irow;
      }
    }
    assert(irow==m_local_size) ;*/

    sycl::buffer<Integer> parent_lids_buffer{parent_lids.data(), sycl::range<1>{std::size_t(parent_lids.size())}};
    sycl::buffer<Integer> old2new_uid_buffer{sycl::range<1>{parent_local_size}};
    alien_info([&]{ cout() << "BUILD PARENT LIDS " ;});
    Integer row_count = kernel.scanAndBuildLids(filter_buffer,
                                                parent_lids_buffer,
                                                old2new_uid_buffer,
                                                std::size_t(parent_matrix.m_local_size),
                                                std::size_t(parent_matrix.m_local_size),
                                                std::size_t(m_local_offset));

#ifdef PRINT_DEBUG_INFO
    {
      sycl::host_accessor<int, 1, sycl::access::mode::read> h_parent_lids(parent_lids_buffer);
      alien_info([&]
                 {
                    for(int i=0;i<m_local_size;++i)
                      cout()<<"PARENT_LIDS["<<i<<"]="<<h_parent_lids[i];
                 });

      sycl::host_accessor<int, 1, sycl::access::mode::read> o2n_uids(old2new_uid_buffer);
      alien_info([&]
                 {
                    for(int i=0;i<parent_local_size;++i)
                      cout()<<"OLD2NEW_UID["<<i<<"]="<<o2n_uids[i];
                 });

    }
#endif
    std::size_t nrows = new_offset[my_rank+1] - new_offset[my_rank] ;
    std::size_t parent_nrow = parent_matrix.m_local_size ;
    alien_info([&]{ cout() << "ROW COUNT = "<<row_count<<" "<<nrows ;});

    sycl::buffer<Integer> kcol{ sycl::range<1>{ nrows + 1 } };

    auto parent_profile_internal = parent_matrix.internal()->getProfile()->internal();
    auto& parent_kcol            = parent_profile_internal->getKCol();
    auto& parent_bcols           = parent_profile_internal->getBlockCols();
    auto& parent_bkcol           = parent_profile_internal->getBlockRowOffset();

    // ── Phase 1 : comptage par ligne ─────────────────────────────────────
    alien_info([&]{ cout() << "ROW COUNT " ;});
    kernel.rowCount(parent_bkcol,
                    parent_bcols,
                    parent_lids_buffer,
                    filter_buffer,
                    kcol,
                    nrows,
                    m_ellpack_size);


    // ── Phase 2 : scans exclusifs (le total atterrit dans l'élément nrows) ─
    alien_info([&]{ cout() << "EXCLUSIVE SCAN " ;});
    kernel.exclusiveScanInPlace(kcol, nrows + 1);   // kcol[nrows]    = nnz

#ifdef PRINT_DEBUG_INFO
    {
      sycl::host_accessor<int, 1, sycl::access::mode::read> a_kcol(kcol);
      alien_info(
          [&]
           {
             cout()<<"KCOL :";
             for(int irow=0;irow<nrows;++irow)
             {
               cout()<<'\t'<<"KCOL["<<i<<"]="<<a_kcol[irow]<<" "<<a_kcol[irow+1]<<" size="<<a_kcol[irow+1]-a_kcol[irow];
             }
           }));
    }
#endif

    auto nnz = kernel.getCounts(kcol) ;
    alien_info([&]{ cout() << "NNZ "<<nnz ;});

    sycl::buffer<Integer> cols{ sycl::range<1>{ std::max<size_t>(nnz, 1) } };
    sycl::buffer<Integer> p_bkcol{ sycl::range<1>{ std::max<size_t>(nnz, 1) } };

    alien_info([&]{ cout() << "FILL COLS " ;});
    kernel.fillCols(parent_bkcol,
                    parent_bcols,
                    parent_lids_buffer,
                    old2new_uid_buffer,
                    filter_buffer,
                    kcol,
                    cols,
                    p_bkcol,
                    nrows,
                    m_ellpack_size);

#ifdef PRINT_DEBUG_INFO
    {
      sycl::host_accessor<int, 1, sycl::access::mode::read> a_kcol(kcol);
      sycl::host_accessor<int, 1, sycl::access::mode::read> a_cols(cols);
      alien_info(
          [&]
           {
             cout()<<"COLS :";
             for(int irow=0;irow<nrows;++irow)
             {
               cout()<<"\tROW["<<irow<<"]="<<a_kcol[irow]<<" "<<a_kcol[irow+1]<<" size="<<a_kcol[irow+1]-a_kcol[irow];
               for(int k=a_kcol[irow];k<a_kcol[irow+1];++k)
                 cout()<<"\t\tCOLS["<<k<<"]="<<a_cols[k];
             }
           });
    }
#endif
    auto block_nrows = ProfileInternalType::nbBlocks(nrows) ;
    alien_info([&]{ cout() << "BNROWS "<<block_nrows ;});

    sycl::buffer<Integer> bkcol{ sycl::range<1>{ block_nrows + 1} };
    auto block_nnz   = ProfileInternalType::InternalType::computeBlockRowOffset(bkcol,
                                                                                nrows,
                                                                                block_nrows,
                                                                                kcol);

    alien_info([&]{ cout() << "CREATE PROFILE BNNZ "<<block_nnz ;});
    m_profilePKSIZE.reset( new ProfileInternalType{ nrows,
                                                    nnz,
                                                    block_nrows,
                                                    block_nnz});
    m_profilePKSIZE->m_internal =
        new ProfileInternalType::InternalType{
                                               std::size_t(nrows),
                                               std::size_t(nnz),
                                               std::size_t(block_nrows),
                                               std::size_t(block_nnz),
                                               kcol,
                                               cols,
                                               bkcol
                                             };
    {

    }

    alien_info([&]{ cout() << "CREATE MATRIX BSIZE "<<blockSize() ;});
    m_matrixPKSIZE.reset(new MatrixInternalType{ m_profilePKSIZE.get(), blockSize() });

    alien_info([&]{ cout() << "COPY VALUES "<<block_nnz ;});
    m_matrixPKSIZE->copy(block_nnz,
                         blockSize(),
                         parent_matrix.m_matrixPKSIZE->m_values,
                         parent_matrix.blockSize(),
                         kcol,
                         cols,
                         p_bkcol,
                         parent_lids_buffer,
                         filter_buffer) ;
  }

  ALIEN_MEM_TRACE("SYCLBEllPackMatrix::computeSubMatrix-end");
}



/*

template <typename ValueT>
bool SYCLBEllPackMatrix<ValueT>::
initSubMatrix(Arccore::MessagePassing::IMessagePassingMng* parallel_mng,
           Integer local_offset,
           Integer global_size,
           std::size_t nrows,
           int const* kcol,
           int const* cols,
           SimpleCSRInternal::DistStructInfo const& matrix_dist_info,
           int block_size)
{
  m_matrix_dist_info.copy(matrix_dist_info);

  m_ellpack_size = PKSIZE;
  if (m_nproc > 1)
  {

    auto& local_row_size = m_matrix_dist_info.m_local_row_size;
    auto sorted_cols = m_matrix_dist_info.m_cols.data();

    std::size_t block_nrows = ProfileInternalType::nbBlocks(nrows);

    ProfileInternalType::computeBlockRowOffset(m_block_row_offset, nrows, kcol);

    // clang-format off
    alien_debug([&] {
                      cout() << "OFFSET = "<<m_local_offset ;
                      cout() << "NROWS  = "<<nrows;
                      cout() << "NNZ    = "<<kcol[nrows];
                      cout() << "BNROWS = "<<block_nrows;
                      cout() << "BNNZ   = "<<m_block_row_offset[block_nrows];
                    });
    // clang-format on
    //Universe().traceMng()->flush();
    m_profilePKSIZE.reset( new ProfileInternalType{ nrows,
                                                  kcol,
                                                  sorted_cols,
                                                  m_block_row_offset.data(),
                                                  local_row_size.data() });

    m_matrixPKSIZE.reset(new MatrixInternalType{ m_profilePKSIZE.get(), block_size });

    // EXTRACT EXTERNAL PROFILE
    std::size_t interface_nrows = m_matrix_dist_info.m_interface_nrow;
    std::vector<int> ext_kcol(interface_nrows + 1);

    int ext_nnz = 0;
    for (std::size_t i = 0; i < interface_nrows; ++i) {
      auto id = m_matrix_dist_info.m_interface_rows[i];
      ext_kcol[i] = ext_nnz;
      ext_nnz += kcol[id + 1] - kcol[id] - local_row_size[id];
    }
    ext_kcol[interface_nrows] = ext_nnz;

    std::vector<int> ext_cols(ext_nnz);
    {
      int jcol = 0;
      for (std::size_t i = 0; i < interface_nrows; ++i) {
        auto id = m_matrix_dist_info.m_interface_rows[i];
        for (int k = kcol[id] + local_row_size[id]; k < kcol[id + 1]; ++k) {
          ext_cols[jcol++] = (int)(sorted_cols[k] - nrows);
        }
      }
    }

    std::size_t ext_block_nrows = ProfileInternalType::nbBlocks(interface_nrows);
    ProfileInternalType::computeBlockRowOffset(m_ext_block_row_offset, interface_nrows, ext_kcol.data());
    // clang-format off
    alien_debug([&] {
                      cout() << "EXT NROWS  = "<<interface_nrows;
                      cout() << "EXT NNZ    = "<<ext_kcol[interface_nrows];
                      cout() << "EXT BNROWS = "<<ext_block_nrows;
                      cout() << "EXT BNNZ   = "<<m_block_row_offset[ext_block_nrows];
                    });
    // clang-format on

    m_ext_profilePKSIZE.reset( new ProfileInternalType{ interface_nrows,
                                                      ext_kcol.data(),
                                                      ext_cols.data(),
                                                      m_ext_block_row_offset.data(),
                                                      nullptr });

    m_matrixPKSIZE->m_ext_profile = m_ext_profilePKSIZE.get();
    typedef typename MatrixInternalType::IndexBufferType IndexBufferType;
    m_matrixPKSIZE->m_h_interface_row_ids = m_matrix_dist_info.m_interface_rows.data();
    m_matrixPKSIZE->m_interface_row_ids.reset(new IndexBufferType{ m_matrix_dist_info.m_interface_rows.data(),
                                                                 m_matrix_dist_info.m_interface_rows.size() });

    m_matrixPKSIZE->m_send_ids.reset(new IndexBufferType{ m_matrix_dist_info.m_send_info.m_ids.data(),
                                                        m_matrix_dist_info.m_send_info.m_ids.size() });
    m_matrixPKSIZE->m_recv_ids.reset(new IndexBufferType{ m_matrix_dist_info.m_recv_info.m_ids.data(),
                                                        m_matrix_dist_info.m_recv_info.m_ids.size() });
    m_matrixPKSIZE->m_recv_uids.reset(new IndexBufferType{ m_matrix_dist_info.m_recv_info.m_uids.data(),
                                                         m_matrix_dist_info.m_recv_info.m_uids.size() });
  }
  else
  {
    // clang-format off
    m_local_offset = 0;
    m_local_size   = nrows;
    m_global_size  = m_local_size;
    m_ghost_size   = 0;
    // clang-format on

    std::size_t block_nrows = ProfileInternalType::nbBlocks(nrows);

    ProfileInternalType::computeBlockRowOffset(m_block_row_offset, nrows, kcol);

    // clang-format off
    alien_debug([&] {
                      cout() << "NROWS  = "<<nrows;
                      cout() << "NNZ    = "<<kcol[nrows];
                      cout() << "BNROWS = "<<block_nrows;
                      cout() << "BNNZ   = "<<m_block_row_offset[block_nrows];
                    });
    // clang-format on

    m_profilePKSIZE.reset( new ProfileInternalType{ nrows,
                                                  kcol,
                                                  cols,
                                                  m_block_row_offset.data(),
                                                  nullptr });

    m_matrixPKSIZE.reset( new MatrixInternalType{ m_profilePKSIZE.get(), block_size });
    m_matrixPKSIZE->m_first_upper_ghost_index = m_matrix_dist_info.m_first_upper_ghost_index - m_local_size;
  }

  return true;
}
*/

template <typename ValueT>
SYCLBEllPackMatrix<ValueT>*
SYCLBEllPackMatrix<ValueT>::cloneTo(const MultiMatrixImpl* multi) const
{
  auto block_size = blockSize() ;
  SYCLBEllPackMatrix<ValueT>* matrix = new SYCLBEllPackMatrix<ValueT>(multi);
  matrix->setBlockSize(block_size);
  matrix->initMatrix(m_parallel_mng,
                     m_local_offset,
                     m_global_size,
                     m_profilePKSIZE->getNRows(),
                     m_profilePKSIZE->kcol(),
                     m_profilePKSIZE->cols(),
                     m_matrix_dist_info,
                     block_size);
  matrix->setMatrixValues(getAddressData(), true);
  return matrix;
}

template <typename ValueT>
bool SYCLBEllPackMatrix<ValueT>::setMatrixValues(Arccore::Real const* values, bool only_host)
{
  return m_matrixPKSIZE->setMatrixValues(values, only_host);
}

template <typename ValueT>
void SYCLBEllPackMatrix<ValueT>::notifyChanges()
{
  if (m_matrixPKSIZE.get())
    m_matrixPKSIZE->notifyChanges();
}

template <typename ValueT>
void SYCLBEllPackMatrix<ValueT>::endUpdate()
{
  if (m_matrixPKSIZE.get() && m_matrixPKSIZE->needUpdate()) {
    m_matrixPKSIZE->endUpdate();
    this->updateTimestamp();
  }
}

template <typename ValueT>
ValueT const* SYCLBEllPackMatrix<ValueT>::getAddressData() const
{
  return m_matrixPKSIZE->getHCsrData();
}

template <typename ValueT>
ValueT const* SYCLBEllPackMatrix<ValueT>::data() const
{
  return m_matrixPKSIZE->getHCsrData();
}

template <typename ValueT>
ValueT* SYCLBEllPackMatrix<ValueT>::getAddressData()
{
  return m_matrixPKSIZE->getHCsrData();
}

template <typename ValueT>
ValueT* SYCLBEllPackMatrix<ValueT>::data()
{
  return m_matrixPKSIZE->getHCsrData();
}

template <typename ValueT>
void SYCLBEllPackMatrix<ValueT>::mult(SYCLVector<ValueT> const& x, SYCLVector<ValueT>& y) const
{
  return m_matrixPKSIZE->mult(x.internal()->values(), y.internal()->values());
}

template <typename ValueT>
void SYCLBEllPackMatrix<ValueT>::endDistMult(SYCLVector<ValueT> const& x, SYCLVector<ValueT>& y) const
{
  m_matrixPKSIZE->addExtMult(x.internal()->ghostValues(getGhostSize()*blockSize()), y.internal()->values());
}

template <typename ValueT>
void SYCLBEllPackMatrix<ValueT>::addLMult(ValueT alpha, SYCLVector<ValueT> const& x, SYCLVector<ValueT>& y) const
{
  m_profilePKSIZE->dcol();
  return m_matrixPKSIZE->addLMult(alpha, x.internal()->values(), y.internal()->values());
}

template <typename ValueT>
void SYCLBEllPackMatrix<ValueT>::endDistLMult(ValueT alpha, SYCLVector<ValueT> const& x, SYCLVector<ValueT>& y) const
{
  m_matrixPKSIZE->addExtLMult(alpha, x.internal()->ghostValues(getGhostSize()*blockSize()), y.internal()->values());
}

template <typename ValueT>
void SYCLBEllPackMatrix<ValueT>::addUMult(ValueT alpha, SYCLVector<ValueT> const& x, SYCLVector<ValueT>& y) const
{
  m_profilePKSIZE->dcol();
  return m_matrixPKSIZE->addUMult(alpha, x.internal()->values(), y.internal()->values());
}

template <typename ValueT>
void SYCLBEllPackMatrix<ValueT>::endDistUMult(ValueT alpha, SYCLVector<ValueT> const& x, SYCLVector<ValueT>& y) const
{
  m_matrixPKSIZE->addExtUMult(alpha, x.internal()->ghostValues(getGhostSize()*blockSize()), y.internal()->values());
}

template <typename ValueT>
void SYCLBEllPackMatrix<ValueT>::multDiag(SYCLVector<ValueType> const& x, SYCLVector<ValueType>& y) const
{
  return m_matrixPKSIZE->multDiag(x.internal()->values(), y.internal()->values());
}

template <typename ValueT>
void SYCLBEllPackMatrix<ValueT>::multDiag(SYCLVector<ValueType>& y) const
{
  return m_matrixPKSIZE->multDiag(y.internal()->values());
}

template <typename ValueT>
void SYCLBEllPackMatrix<ValueT>::computeDiag(SYCLVector<ValueType>& y) const
{
  auto block_size = blockSize() ;
  if((y.blockSize()==1)||(y.blockSize()==block_size))
    return m_matrixPKSIZE->computeDiag(y.internal()->values());
  else if(y.blockSize()==block_size*block_size)
    return m_matrixPKSIZE->computeBlockDiag(y.internal()->values());
  else
    throw Arccore::FatalErrorException(A_FUNCINFO, "Matrix and Vector Block Size are not compatibility");
}

template <typename ValueT>
void SYCLBEllPackMatrix<ValueT>::multInvDiag(SYCLVector<ValueType>& y) const
{
  return m_matrixPKSIZE->multInvDiag(y.internal()->values());
}

template <typename ValueT>
void SYCLBEllPackMatrix<ValueT>::computeInvDiag(SYCLVector<ValueType>& y) const
{
  auto block_size = blockSize() ;
  if((y.blockSize()==1)||(y.blockSize()==block_size))
    return m_matrixPKSIZE->computeInvDiag(y.internal()->values());
  else if(y.blockSize()==block_size*block_size)
    return m_matrixPKSIZE->computeInvBlockDiag(y.internal()->values());
  else
    throw Arccore::FatalErrorException(A_FUNCINFO, "Matrix and Vector Block Size are not compatibility");
}

template <typename ValueT>
void SYCLBEllPackMatrix<ValueT>::scal(SYCLVector<ValueType> const& diag)
{
  return m_matrixPKSIZE->scal(diag.internal()->values());
}


template <typename ValueT>
void SYCLBEllPackMatrix<ValueT>::copy(SYCLBEllPackMatrix<ValueT> const& matrix)
{
  auto block_size = blockSize() ;
  initMatrix(matrix.m_parallel_mng,
             matrix.m_local_offset,
             matrix.m_global_size,
             matrix.m_profilePKSIZE->getNRows(),
             matrix.m_profilePKSIZE->kcol(),
             matrix.m_profilePKSIZE->cols(),
             matrix.m_matrix_dist_info,
             block_size);
  if(block_size==matrix.blockSize())
  {
    if(m_is_parallel)
      m_matrixPKSIZE->setMatrixValues(matrix.m_matrixPKSIZE->m_values,
                                    (*matrix.m_matrixPKSIZE->m_ext_values));
    else
      m_matrixPKSIZE->setMatrixValues(matrix.m_matrixPKSIZE->m_values);
  }
  else
  {
    assert(m_profilePKSIZE.get());
    assert(m_matrixPKSIZE.get());
    auto nb_blocks = m_profilePKSIZE->getBlockNnz();
    if(m_is_parallel)
      m_matrixPKSIZE->copy(nb_blocks,
                           block_size,
                           matrix.m_matrixPKSIZE->m_values,
                           (*matrix.m_matrixPKSIZE->m_ext_values),
                           matrix.blockSize()) ;
    else
      m_matrixPKSIZE->copy(nb_blocks,
                           block_size,
                           matrix.m_matrixPKSIZE->m_values,
                           matrix.blockSize()) ;
  }
}


template <typename ValueT>
void SYCLBEllPackMatrix<ValueT>::copy(SYCLBEllPackMatrix<ValueT> const& matrix,
                                      ConstArrayView<Integer> filter,
                                      UniqueArray<Integer>& parent_lids)
{
  m_parallel_mng = distribution().parallelMng();
  if(m_parallel_mng)
  {
    m_nproc = m_parallel_mng->commSize();
    m_myrank = m_parallel_mng->commRank();
  }
  else
  {
    m_nproc = 1;
    m_myrank = 0;
  }

  m_send_policy = matrix.m_send_policy;
  m_recv_policy = matrix.m_recv_policy;
  m_trace = matrix.m_trace;

  m_local_size = std::accumulate(filter.begin(), filter.end(), 0);
  UniqueArray<Integer> new_offset(m_nproc + 1);
  new_offset[0] = 0;
  if(m_nproc>1)
  {
    m_is_parallel = true;
    Arccore::MessagePassing::mpAllGather(m_parallel_mng,
                                         ConstArrayView<Integer>(1,&m_local_size),
                                         ArrayView<Integer>(m_nproc,&new_offset[1]));
    for (Integer i = 1; i <= m_nproc; ++i)
      new_offset[i] += new_offset[i - 1];
  }
  else
  {
    new_offset[1] = m_local_size;
    m_is_parallel = false;
  }

  m_local_offset = new_offset[m_myrank];
  m_global_size = new_offset[m_nproc];
  m_own_row_distribution.reset(new VectorDistribution(m_global_size,m_local_size,m_parallel_mng));

  computeSubMatrix(parent_lids,
                   matrix,
                   filter,
                   new_offset,
                   m_myrank);

}

template <typename ValueT>
void SYCLBEllPackMatrix<ValueT>::
allocateDevicePointers(std::size_t nrows,
                       std::size_t nnz,
                       int** rows,
                       int** ncols,
                       int** cols,
                       ValueT** values) const
{
   auto env = SYCLEnv::instance() ;
   auto max_num_treads = env->maxNumThreads() ;
   auto& queue = env->internal()->queue() ;
   auto rows_ptr   = malloc_device<IndexType>(nrows, queue);
   auto ncols_ptr  = malloc_device<IndexType>(nrows, queue);
   auto cols_ptr   = malloc_device<IndexType>(nnz, queue);
   auto values_ptr = malloc_device<ValueT>(nnz, queue);

   *rows   = rows_ptr ;
   *ncols  = ncols_ptr ;
   *cols   = cols_ptr ;
   *values = values_ptr ;
}

template <typename ValueT>
void SYCLBEllPackMatrix<ValueT>::
freeDevicePointers(int* rows, int* ncols, int* cols, ValueT* values) const
{
  auto env = SYCLEnv::instance() ;
  auto& queue = env->internal()->queue() ;
  sycl::free(rows,queue) ;
  sycl::free(ncols,queue) ;
  sycl::free(cols,queue) ;
  sycl::free(values,queue) ;
}


template <typename ValueT>
void SYCLBEllPackMatrix<ValueT>::
copyDevicePointers(std::size_t nrows,
                   std::size_t nnz,
                   int* rows,
                   int* ncols,
                   int* cols,
                   ValueT* values) const
{
  m_matrixPKSIZE->copyDevicePointers(m_local_offset,nrows,nnz,rows,ncols,cols,values) ;
}


template <typename ValueT>
SYCLBEllPackMatrix<ValueT>::HCSRView
SYCLBEllPackMatrix<ValueT>::hcsrView(BackEnd::Memory::eType memory, int nrows, int nnz) const
{
  return HCSRView(this,memory, nrows, nnz) ;
}
/*---------------------------------------------------------------------------*/

template class ALIEN_EXPORT SYCLBEllPackMatrix<double>;
template class ALIEN_EXPORT BEllPackStructInfo<PKSIZE, Integer>;
template class ALIEN_EXPORT SYCLInternal::MatrixInternal<double,PKSIZE>;


//template bool Alien::SYCLInternal::MatrixInternal<double,1014>::setMatrixValues(Alien::SYCLInternal::MatrixInternal<double,1014>::ValueBufferType& buffer) ;
// to force instanciation may be there is a better way to do it
void force_int_instance()
{
  SYCLBEllPackMatrix<double> matrix ;
  SYCLBEllPackMatrix<double>::MatrixInternalType::ValueBufferType buffer{sycl::range<1>(10)} ;
  matrix.internal()->setMatrixValues(buffer) ;
  std::size_t pack_size =SYCLBEllPackMatrix<double>::MatrixInternalType::ellpack_size ;
}
/*---------------------------------------------------------------------------*/

} // namespace Alien

/*---------------------------------------------------------------------------*/
