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

class ARCCORE_ALINA_EXPORT AlinaContext
{
 public:

  AlinaContext();
  explicit AlinaContext(const RunQueue& queue);
  ~AlinaContext();

 public:

  AlinaContext(const AlinaContext&);
  AlinaContext& operator=(const AlinaContext&);
  AlinaContext(AlinaContext&&) noexcept;
  AlinaContext& operator=(AlinaContext&&) noexcept;

 public:

  const RunQueue& queue() const;
  RunQueue& queue();

 private:

  AutoRef2<AlinaContextImpl> m_p;
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // namespace Arcane::Alina

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#endif
