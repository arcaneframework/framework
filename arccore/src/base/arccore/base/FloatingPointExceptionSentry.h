// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* FloatingPointExceptionSentry.h                              (C) 2000-2026 */
/*                                                                           */
/* Temporary activation/deactivation of floating-point exceptions            */
/*---------------------------------------------------------------------------*/
#ifndef ARCCORE_BASE_FLOATINGPOINTEXCEPTIONSENTRY_H
#define ARCCORE_BASE_FLOATINGPOINTEXCEPTIONSENTRY_H
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include "arccore/base/ArccoreGlobal.h"

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace Arcane
{

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

/*!
 * \brief Class allowing temporary activation/deactivation of exceptions
 * of the processor.
 *
 * This class allows temporary modification of the state of the exceptions
 * floating-point. The previous state is reactivated when the destructor is called.
 */
class ARCCORE_BASE_EXPORT FloatingPointExceptionSentry
{
 public:

  explicit FloatingPointExceptionSentry(bool want_active);
  ~FloatingPointExceptionSentry();

 private:

  bool m_want_active = false;
  bool m_is_active = false;
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // namespace Arcane

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#endif
