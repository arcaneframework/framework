// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* TimeLoopEntryPointInfo.h                                    (C) 2000-2026 */
/*                                                                           */
/* Information about a time loop entry point.                                */
/*---------------------------------------------------------------------------*/
#ifndef ARCANE_TIMELOOPENTRYPOINTINFO_H
#define ARCANE_TIMELOOPENTRYPOINTINFO_H
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include "arcane/utils/List.h"
#include "arcane/utils/String.h"

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace Arcane
{

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

/*!
 * \internal
 * \brief Info about a time loop entry point.
 */
class TimeLoopEntryPointInfo
{
 public:

  TimeLoopEntryPointInfo() {}
  explicit TimeLoopEntryPointInfo(const String& aname)
  : m_name(aname)
  {}
  TimeLoopEntryPointInfo(const String& aname, const StringList& modules_depend)
  : m_name(aname)
  , m_modules_depend(modules_depend)
  {}
  TimeLoopEntryPointInfo(const String& aname, const StringList& modules_depend, bool sub_loop)
  : m_name(aname)
  , m_modules_depend(modules_depend)
  , m_sub_loop(sub_loop)
  {}

 public:

  const String& name() const { return m_name; }
  const StringList& modulesDepend() const { return m_modules_depend; }
  bool subLoop() const { return m_sub_loop; }

  bool operator==(const TimeLoopEntryPointInfo& rhs) const
  {
    if (m_name != rhs.m_name)
      return false;

    if (m_modules_depend.count() != rhs.m_modules_depend.count())
      return false;

    for (Integer i = 0, is = m_modules_depend.count(); i < is; ++i)
      if (m_modules_depend[i] != rhs.m_modules_depend[i])
        return false;

    if (m_sub_loop != rhs.m_sub_loop)
      return false;

    return true;
  }

 private:

  String m_name;
  StringList m_modules_depend;
  bool m_sub_loop = false;
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // End namespace Arcane

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#endif
