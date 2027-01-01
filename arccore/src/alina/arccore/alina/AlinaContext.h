// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2027 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* AlinaContext.h                                              (C) 2000-2027 */
/*                                                                           */
/* Execution context for Alina solvers.                                      */
/*---------------------------------------------------------------------------*/
#ifndef ARCCORE_ALINA_ALINACONTEXT_H
#define ARCCORE_ALINA_ALINACONTEXT_H
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include "arccore/alina/AlinaGlobal.h"

#include "arccore/base/AutoRef2.h"

#include "arccore/common/CommonGlobal.h"

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace Arcane::Alina
{
class AlinaContextImpl;

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

/*!
 * \brief Execution context for Alina solvers.
 *
 * This class uses reference semantics: all the copies of an instance
 * share the same underlying context, including the associated 'RunQueue'.
 * The context is destroyed when the last copy is destroyed.
 *
 * The default constructor builds a context with a null queue
 * (i.e. 'queue().isNull()' is true). A null queue cannot be used
 * to launch commands.
 *
 * After a move construction or a move assignment, the moved-from instance
 * is only valid for being destroyed or assigned. In particular, calling
 * 'queue()' on a moved-from instance is invalid and triggers an
 * 'ARCCORE_CHECK_PTR' failure in Debug and Check builds.
 */
class ARCCORE_ALINA_EXPORT AlinaContext
{
 public:

  //! Builds a context with a null queue.
  AlinaContext();
  //! Builds a context associated with the queue \a queue.
  explicit AlinaContext(const RunQueue& queue);
  ~AlinaContext();

 public:

  AlinaContext(const AlinaContext&);
  AlinaContext& operator=(const AlinaContext&);
  AlinaContext(AlinaContext&&) noexcept;
  AlinaContext& operator=(AlinaContext&&) noexcept;

 public:

  //! Returns the queue associated with the context.
  const RunQueue& queue() const;

 private:

  AutoRef2<AlinaContextImpl> m_p;
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // namespace Arcane::Alina

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#endif
