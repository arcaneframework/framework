// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* ITimeLoopMng.h                                              (C) 2000-2026 */
/*                                                                           */
/* Time loop manager interface.                                              */
/*---------------------------------------------------------------------------*/
#ifndef ARCANE_CORE_INTERNAL_ISUBTIMELOOPMNGINTERNAL_H
#define ARCANE_CORE_INTERNAL_ISUBTIMELOOPMNGINTERNAL_H
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include "arcane/core/ArcaneTypes.h"

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace Arcane
{

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

class ISubTimeLoopMngInternal
{
 public:

  virtual ~ISubTimeLoopMngInternal() = default;

 public:

  virtual bool stopTimeLoop() const = 0;
  virtual void setStopTimeLoop(bool stop_time_loop) = 0;
  virtual bool stopHasError() const = 0;
  virtual void setStopHasError(bool stop_has_error) = 0;

  virtual void setUsedTimeLoop(ITimeLoop* time_loop) = 0;

  virtual void setNbLoop(Integer nb_loop) = 0;
  virtual Integer& nbLoop() = 0;
  virtual Integer& nbLoopTotal() = 0;
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // namespace Arcane

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#endif
