// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* TimeLoopMngUtils.h                                          (C) 2000-2026 */
/*                                                                           */
/* Time loop manager utils.                                                  */
/*---------------------------------------------------------------------------*/
#ifndef ARCANE_CORE_TIMELOOPMNGUTILS_H
#define ARCANE_CORE_TIMELOOPMNGUTILS_H
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include "arcane/core/ArcaneTypes.h"

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace Arcane
{

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

/*!
 * \brief Utils class for TimeLoopMng and SubTimeLoopMng classes.
 */
class TimeLoopMngUtils
{
 public:

  enum eVerifType
  {
    VerifNone, //!< Indicates that no checks are performed
    VerifWrite, //!< Indicates that values are generated for checking
    VerifRead, //!< Indicates that values are reread and checked
    VerifSync, //! Checks that variables are synchronized
    VerifSameReplica //! Checks that variables have the same values on all replicas.
  };
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // namespace Arcane

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#endif
