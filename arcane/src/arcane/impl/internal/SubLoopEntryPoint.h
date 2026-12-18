// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* SubLoopEntryPoint.h                                               (C) 2000-2026 */
/*                                                                           */
/* Time loop manager.                                                        */
/*---------------------------------------------------------------------------*/
#ifndef ARCANE_CORE_INTERNAL_SUBLOOPENTRYPOINT_H
#define ARCANE_CORE_INTERNAL_SUBLOOPENTRYPOINT_H
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include "arcane/core/IEntryPoint.h"
#include "arcane/utils/FatalErrorException.h"

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace Arcane
{

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

class SubTimeLoopMng;

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

class SubLoopEntryPoint
: public IEntryPoint
{
 public:

  SubLoopEntryPoint(const String& name, const char* tl_where, SubTimeLoopMng* sub_time_loop_mng)
  : m_name(name)
  , m_where(tl_where)
  , m_full_name(name + "." + tl_where)
  , m_sub_time_loop_mng(sub_time_loop_mng)
  {}

 public:

  String name() const override { return m_name; }
  String fullName() const override { return m_full_name; }
  ISubDomain* subDomain() const override;
  IModule* module() const override { ARCANE_FATAL("TODO msg"); }
  void executeEntryPoint() override {}
  Real totalCPUTime() const override { return 0; }
  Real lastCPUTime() const override { return 0; }
  Real totalElapsedTime() const override { return 0; }
  Real lastElapsedTime() const override { return 0; }
  Real totalTime(Timer::eTimerType) const override { return 0; }
  Real lastTime(Timer::eTimerType) const override { return 0; }
  Integer nbCall() const override { return 0; }
  String where() const override { return m_where; }
  int property() const override { return 0; }
  ISubTimeLoopMng* subTimeLoopMng() const override;

 private:

  String m_name;
  String m_where;
  String m_full_name;
  SubTimeLoopMng* m_sub_time_loop_mng = nullptr;
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // End namespace Arcane

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#endif
