// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* ISubTimeLoopMngInternal.h                                   (C) 2000-2026 */
/*                                                                           */
/* Sub time loop manager internal part interface.                            */
/*---------------------------------------------------------------------------*/
#ifndef ARCANE_CORE_INTERNAL_ISUBTIMELOOPMNGINTERNAL_H
#define ARCANE_CORE_INTERNAL_ISUBTIMELOOPMNGINTERNAL_H
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include "arcane/core/ArcaneTypes.h"

#include "arcane/core/VariableComparer.h"
#include "arcane/core/TimeLoopMngUtils.h"

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace Arcane
{

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

class IBackwardMng;
class IVerifierService;

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

struct TimeLoopMngCommon
{
  //! If true, performs checks at every entry point, otherwise only at the end of the iteration.
  bool m_verification_at_entry_point = false;
  bool m_verification_only_at_exit = false;

  TimeLoopMngUtils::eVerifType m_verif_type = TimeLoopMngUtils::VerifNone; //!< Verification type

  Ref<IVerifierService> m_verifier_service;
  String m_verif_path = "."; //!< Save/read directory for verifications
  bool m_verif_same_parallel = false;

  eVariableComparerComputeDifferenceMethod m_compute_diff_method = eVariableComparerComputeDifferenceMethod::Relative;

  List<ISubTimeLoopMng*> m_sub_loop_call{};

  IBackwardMng* m_backward_mng = nullptr; //!< Backward manager;
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

class ISubTimeLoopMngInternal
{
 public:

  virtual ~ISubTimeLoopMngInternal() = default;

 public:

  virtual ISubDomain* subDomain() const = 0;

  virtual bool stopTimeLoop() const = 0;
  virtual void setStopTimeLoop(bool stop_time_loop) = 0;
  virtual bool stopHasError() const = 0;
  virtual void setStopHasError(bool stop_has_error) = 0;

  virtual void setUsedTimeLoop(ITimeLoop* time_loop) = 0;

  virtual Integer& nbLoop() = 0;
  virtual Integer& nbLoopTotal() = 0;

  virtual void addExecuteEntryPoint(IEntryPoint* entry_point) = 0;
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // namespace Arcane

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#endif
