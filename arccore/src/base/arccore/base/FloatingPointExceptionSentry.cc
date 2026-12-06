// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* FloatingPointExceptionSentry.cc                             (C) 2000-2026 */
/*                                                                           */
/* Temporary activation/deactivation of floating point exceptions            */
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include "arccore/base/FloatingPointExceptionSentry.h"

#include "arccore/base/PlatformUtils.h"

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace Arcane
{

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

FloatingPointExceptionSentry::
FloatingPointExceptionSentry(bool want_active)
: m_want_active(want_active)
, m_is_active(Platform::isFloatingExceptionEnabled())
{
  Platform::enableFloatingException(m_want_active);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

FloatingPointExceptionSentry::
~FloatingPointExceptionSentry()
{
  Platform::enableFloatingException(m_is_active);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // namespace Arcane

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/
