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

#include "arcane/utils/List.h"
#include "arcane/utils/TraceAccessor.h"

#include "arcane/core/ISubTimeLoopMng.h"
#include "arcane/core/ObservablePool.h"
#include "arcane/core/internal/ISubTimeLoopMngInternal.h"

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace Arcane
{

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

class IBackwardMng;

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

class SubTimeLoopMng
: public TraceAccessor
, public ISubTimeLoopMng
{

 private:

  class SubTimeLoopMngInternal
  : public ISubTimeLoopMngInternal
  {
   public:

    SubTimeLoopMngInternal(ITimeLoop* used_time_loop, ISubDomain* sub_domain)
    : m_sub_domain(sub_domain)
    , m_used_time_loop(used_time_loop)
    {}

    ~SubTimeLoopMngInternal() override = default;

   public:

    ISubDomain* subDomain() const override { return m_sub_domain; }

    bool stopTimeLoop() const override { return m_stop_time_loop; }
    void setStopTimeLoop(bool stop_time_loop) override { m_stop_time_loop = stop_time_loop; }
    bool stopHasError() const override { return m_stop_has_error; }
    void setStopHasError(bool stop_has_error) override { m_stop_has_error = stop_has_error; }
    void setUsedTimeLoop(ITimeLoop* time_loop) override { m_used_time_loop = time_loop; }

    Integer& nbLoop() override { return m_nb_loop; }
    Integer& nbLoopTotal() override { return m_nb_loop_total; }

    void addExecuteEntryPoint(IEntryPoint* entry_point) override;

   public:

    ISubDomain* m_sub_domain = nullptr;
    bool m_stop_time_loop = false;
    bool m_stop_has_error = false;
    ITimeLoop* m_used_time_loop = nullptr;
    Integer m_nb_loop = 0;
    Integer m_nb_loop_total = 0;
    Integer m_current_entry_point = 0; //!< Next entry point to execute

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
  };

 public:

  SubTimeLoopMng(ISubDomain* sub_domain, ITimeLoop* used_time_loop, TimeLoopMngCommon& common);

 public:

  void stopComputeLoop(bool has_error) override;
  EntryPointCollection loopEntryPoints() override { return m_internal_api.m_loop_entry_points; }
  EntryPointCollection usedTimeLoopEntryPoints() override { return m_internal_api.m_used_time_loop_entry_points; }
  ITimeLoop* usedTimeLoop() const override { return m_internal_api.m_used_time_loop; }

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
  Integer nbLoop() const override { return m_internal_api.m_nb_loop; }
  Integer nbLoopTotal() const override { return m_internal_api.m_nb_loop_total; }
  void setMaxIteration(Integer max_iteration) override;
  Integer maxIteration() override { return m_max_iteration; }

 public:

  void _execOneEntryPoint(IEntryPoint* ic, Integer index = 0, bool do_verif = false);
  void _checkVerif(const String& entry_point_name, Integer index, bool do_verif);
  void _checkVerifSameOnAllReplica(const String& entry_point_name);

  ISubTimeLoopMngInternal* _internalApi() override { return &m_internal_api; }
  void setStopReason(eTimeLoopStopReason reason) override { m_stop_reason = reason; }
  eTimeLoopStopReason stopReason() const override { return m_stop_reason; }
  IObservable* observable(eTimeLoopEventType type) override { return m_observables[type]; }

 private:

  //! Sub-domain manager.
  ISubDomain* m_sub_domain = nullptr;

  IEntryPoint* m_current_entry_point_ptr = nullptr; //!< Currently executing entry point

  ObservablePool<eTimeLoopEventType> m_observables;

  TimeLoopMngCommon& m_common;

  eTimeLoopStopReason m_stop_reason = eTimeLoopStopReason::NoStop;

  Integer m_max_iteration = 0;

  SubTimeLoopMngInternal m_internal_api;
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // End namespace Arcane

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#endif
