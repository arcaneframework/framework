// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* SubTimeLoopMng.h                                               (C) 2000-2026 */
/*                                                                           */
/* Time loop manager.                                                        */
/*---------------------------------------------------------------------------*/
#ifndef ARCANE_CORE_INTERNAL_SUBTIMELOOPMNG_H
#define ARCANE_CORE_INTERNAL_SUBTIMELOOPMNG_H
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include "arcane/utils/Ref.h"
#include "arcane/utils/List.h"
#include "arcane/utils/String.h"

#include "arcane/core/IEntryPoint.h"
#include "arcane/core/ISubDomain.h"
#include "arcane/core/ITimeLoopMng.h"
#include "arcane/core/ObservablePool.h"
#include "arcane/core/VariableComparer.h"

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
  enum eVerifType
  {
    VerifNone, //!< Indicates that no checks are performed
    VerifWrite, //!< Indicates that values are generated for checking
    VerifRead, //!< Indicates that values are reread and checked
    VerifSync, //! Checks that variables are synchronized
    VerifSameReplica //! Checks that variables have the same values on all replicas.
  };

  //! If true, performs checks at every entry point, otherwise only at the end of the iteration.
  bool m_verification_at_entry_point = false;
  bool m_verification_only_at_exit = false;

  eVerifType m_verif_type = VerifNone; //!< Verification type

  Ref<IVerifierService> m_verifier_service;
  String m_verif_path = "."; //!< Save/read directory for verifications
  bool m_verif_same_parallel = false;

  eVariableComparerComputeDifferenceMethod m_compute_diff_method = eVariableComparerComputeDifferenceMethod::Relative;

  List<ISubTimeLoopMng*> m_sub_loop_call;

  IBackwardMng* m_backward_mng = nullptr; //!< Backward manager;
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

class SubTimeLoopMng
: public TraceAccessor
, public ISubTimeLoopMng
{

 public:

  SubTimeLoopMng(ISubDomain* m_sub_domain, ITimeLoop* m_used_time_loop, TimeLoopMngCommon& common)
  : TraceAccessor(m_sub_domain->traceMng())
  , m_sub_domain(m_sub_domain)
  , m_common(common)
  , m_used_time_loop(m_used_time_loop)
  {
    m_observables.add(eTimeLoopEventType::BeginEntryPoint);
    m_observables.add(eTimeLoopEventType::EndEntryPoint);
    m_observables.add(eTimeLoopEventType::BeginIteration);
    m_observables.add(eTimeLoopEventType::EndIteration);
  }

 public:

  ISubDomain* subDomain() const override { return m_sub_domain; }
  void stopComputeLoop(bool is_final_time, bool has_error) override;
  EntryPointCollection loopEntryPoints() override { return m_loop_entry_points; }
  EntryPointCollection usedTimeLoopEntryPoints() override { return m_used_time_loop_entry_points; }
  ITimeLoop* usedTimeLoop() const override { return m_used_time_loop; }

  int doOneIteration(Integer& index) override;
  int doComputeLoop(Integer& index, Integer max_loop) override;
  void doExecNextEntryPoint(bool& is_last) override;
  IEntryPoint* nextEntryPoint() override;
  void execInitEntryPoints(bool is_continue) override;
  void execExitEntryPoints() override;
  void execRestoreEntryPoints() override;
  void execBuildEntryPoints() override;
  void execOnMeshChangedEntryPoints() override;
  void execOnMeshRefinementEntryPoints() override;

  IEntryPoint* currentEntryPoint() override { return m_current_entry_point_ptr; }
  Integer nbLoop() const override { return m_nb_loop; }
  Integer nbLoopTotal() const override { return m_nb_loop_total; }
  void setMaxIteration(Integer max_iteration) override;
  Integer maxIteration() override { return m_max_iteration; }

 public:

  void _execOneEntryPoint(IEntryPoint* ic, Integer index = 0, bool do_verif = false);
  void _checkVerif(const String& entry_point_name, Integer index, bool do_verif);
  void _checkVerifSameOnAllReplica(const String& entry_point_name);

 public:

  //! Sub-domain manager.
  ISubDomain* m_sub_domain = nullptr;

  //! List of entry points to execute during build
  EntryPointList m_build_entry_points;

  //! List of entry points to execute
  EntryPointList m_loop_entry_points;

  //! List of entry points to execute during initialization
  EntryPointList m_init_entry_points;

  //! List of entry points to execute upon termination
  EntryPointList m_exit_entry_points;

  //! List of entry points to execute during a backward step
  EntryPointList m_restore_entry_points;

  //! List of entry points to execute after a mesh change
  EntryPointList m_on_mesh_changed_entry_points;

  //! List of entry points to execute after a refinement
  EntryPointList m_on_mesh_refinement_entry_points;

  //! List of all entry points of the used time loop.
  EntryPointList m_used_time_loop_entry_points;

  IEntryPoint* m_current_entry_point_ptr = nullptr; //!< Currently executing entry point
  Integer m_current_entry_point = 0; //!< Next entry point to execute

  ObservablePool<eTimeLoopEventType> m_observables;

  TimeLoopMngCommon& m_common;

  ITimeLoop* m_used_time_loop = nullptr; //!< Used time loop
  Integer m_nb_loop = 0;
  Integer m_nb_loop_total = 0;

  bool m_stop_time_loop = false;
  bool m_stop_has_error = false;
  bool m_final_time_reached = false;

  eTimeLoopStopReason m_stop_reason = eTimeLoopStopReason::NoStop;

  Integer m_max_iteration = 0;
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // End namespace Arcane

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#endif
