// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* SubTimeLoopMng.cc                                           (C) 2000-2026 */
/*                                                                           */
/* Sub time loop manager.                                                    */
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include "arcane/impl/internal/SubTimeLoopMng.h"

#include "arccore/base/Directory.h"

#include "arcane/utils/FloatingPointExceptionSentry.h"
#include "arcane/utils/GoBackwardException.h"
#include "arcane/utils/PlatformUtils.h"
#include "arcane/utils/StringBuilder.h"

#include "arcane/core/CommonVariables.h"
#include "arcane/core/IBackwardMng.h"
#include "arcane/core/IEntryPoint.h"
#include "arcane/core/IModule.h"
#include "arcane/core/IParallelMng.h"
#include "arcane/core/IParallelReplication.h"
#include "arcane/core/ISubDomain.h"
#include "arcane/core/IVariableMng.h"
#include "arcane/core/IVariableUtilities.h"
#include "arcane/core/IVerifierService.h"
#include "arcane/core/ServiceFinder2.h"
#include "arcane/core/TimeLoopMngUtils.h"
#include "arcane/core/VariableCollection.h"
#include "arcane/core/VariableComparer.h"

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace Arcane
{

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

void SubTimeLoopMng::SubTimeLoopMngInternal::
addExecuteEntryPoint(IEntryPoint* entry_point)
{
  String where = entry_point->where();

  if (where == IEntryPoint::WInit || where == IEntryPoint::WContinueInit || where == IEntryPoint::WStartInit) {
    m_init_entry_points.add(entry_point);
  }
  else if (where == IEntryPoint::WBuild) {
    m_build_entry_points.add(entry_point);
  }
  else if (where == IEntryPoint::WExit) {
    m_exit_entry_points.add(entry_point);
  }
  else if (where == IEntryPoint::WRestore) {
    m_restore_entry_points.add(entry_point);
  }
  else if (where == IEntryPoint::WOnMeshChanged) {
    m_on_mesh_changed_entry_points.add(entry_point);
  }
  else if (where == IEntryPoint::WOnMeshRefinement) {
    m_on_mesh_refinement_entry_points.add(entry_point);
  }
  else if (where == IEntryPoint::WComputeLoop) {
    m_loop_entry_points.add(entry_point);
    m_current_entry_point = m_loop_entry_points.count();
  }
  m_used_time_loop_entry_points.add(entry_point);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

SubTimeLoopMng::
SubTimeLoopMng(ISubDomain* sub_domain, ITimeLoop* used_time_loop, TimeLoopMngCommon& common)
: TraceAccessor(sub_domain->traceMng())
, m_sub_domain(sub_domain)
, m_common(common)
, m_internal_api(used_time_loop, sub_domain)
{
  m_observables.add(eTimeLoopEventType::BeginEntryPoint);
  m_observables.add(eTimeLoopEventType::EndEntryPoint);
  m_observables.add(eTimeLoopEventType::BeginIteration);
  m_observables.add(eTimeLoopEventType::EndIteration);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

void SubTimeLoopMng::
stopComputeLoop(bool has_error)
{
  m_internal_api.m_stop_time_loop = true;
  m_internal_api.m_stop_has_error = has_error;
  if (has_error)
    m_stop_reason = eTimeLoopStopReason::Error;
  // If m_stop_reason has not yet been specified, indicate that there is no
  // special reason
  if (m_stop_reason == eTimeLoopStopReason::NoStop)
    m_stop_reason = eTimeLoopStopReason::NoReason;
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

int SubTimeLoopMng::
doOneIteration(Integer& index)
{
  m_common.m_sub_loop_call.add(this);

  for (EntryPointList::Enumerator i(m_internal_api.m_loop_entry_points); ++i; ++index) {
    IEntryPoint* ep = *i;

    if (ep->subTimeLoopMng() != nullptr) {
      m_current_entry_point_ptr = ep;
      m_observables[eTimeLoopEventType::BeginEntryPoint]->notifyAllObservers();
      ep->subTimeLoopMng()->doComputeLoop(index, 0);
      m_observables[eTimeLoopEventType::EndEntryPoint]->notifyAllObservers();
      m_current_entry_point_ptr = nullptr;
      continue;
    }
    IModule* mod = ep->module();
    if (mod && mod->disabled()) {
      continue;
      //warning() << "MODULE " << mod->name() << " is disabled";
    }

    try {
      _execOneEntryPoint(ep, index, true);
    }
    catch (const GoBackwardException&) {
      m_common.m_backward_mng->goBackward();
    }
    catch (...) { // Catch any other exception
      throw;
    }
    if (m_common.m_backward_mng->isBackwardEnabled()) {
      break;
    }
  }

  m_common.m_sub_loop_call.removeAt(m_common.m_sub_loop_call.count() - 1);

  if (m_internal_api.m_stop_time_loop) {
    if (m_internal_api.m_stop_has_error)
      return (-1);
    return (+1);
  }
  return 0;
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

int SubTimeLoopMng::
doComputeLoop(Integer& index, Integer max_loop)
{
  if (max_loop == 0) {
    max_loop = m_max_iteration;
  }
  m_internal_api.m_nb_loop = 0;
  m_internal_api.m_stop_time_loop = false;
  m_internal_api.m_stop_has_error = false;
  m_stop_reason = eTimeLoopStopReason::NoStop;

  int ret_val = 0;
  bool is_end = false;
  bool is_end_by_max_loop = false;

  while (!is_end) {
    if (max_loop != 0 && m_internal_api.m_nb_loop >= max_loop) {
      info() << "===================================================";
      info() << "===== MAXIMUM NUMBER OF SUB ITERATION REACHED  ====";
      info() << "===================================================";
      is_end_by_max_loop = true;
      m_stop_reason = eTimeLoopStopReason::MaxIterationReached;
      stopComputeLoop(false);
      break;
    }
    // Indicate that we will stop by maximum number of iterations
    if (max_loop != 0 && (1 + m_internal_api.m_nb_loop) >= max_loop) {
      m_stop_reason = eTimeLoopStopReason::MaxIterationReached;
    }
    ret_val = doOneIteration(index);

    if (ret_val != 0)
      is_end = true;
    ++m_internal_api.m_nb_loop;
    ++m_internal_api.m_nb_loop_total;
  }

  info() << "End of sub compute loop: reason=" << static_cast<int>(m_stop_reason);
  if (is_end_by_max_loop)
    return 2;
  if (ret_val < 0) {
    return ret_val;
  }
  return 0;
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

void SubTimeLoopMng::
doExecNextEntryPoint(bool& is_last)
{
  if (!m_internal_api.m_used_time_loop)
    ARCANE_FATAL("No time loop");

  is_last = true;

  const EntryPointList& cl = m_internal_api.m_loop_entry_points;

  if (cl.empty())
    return;

  if (m_internal_api.m_current_entry_point >= cl.count())
    m_internal_api.m_current_entry_point = 0;

  IEntryPoint* ep = cl[m_internal_api.m_current_entry_point];

  if (ep->subTimeLoopMng() == nullptr) {
    _execOneEntryPoint(cl[m_internal_api.m_current_entry_point]);
  }
  else {
    Integer index = 0;
    m_current_entry_point_ptr = ep;
    m_observables[eTimeLoopEventType::BeginEntryPoint]->notifyAllObservers();
    ep->subTimeLoopMng()->doComputeLoop(index, 0);
    m_observables[eTimeLoopEventType::EndEntryPoint]->notifyAllObservers();
    m_current_entry_point_ptr = nullptr;
  }

  ++m_internal_api.m_current_entry_point;

  is_last = (m_internal_api.m_current_entry_point >= cl.count());
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

IEntryPoint* SubTimeLoopMng::
nextEntryPoint()
{
  //return m_loop_entry_points->EntryPointList()[m_current_entry_point];
  const EntryPointList& cl = m_internal_api.m_loop_entry_points;
  if (m_internal_api.m_current_entry_point >= cl.count())
    return nullptr;
  return cl[m_internal_api.m_current_entry_point];
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

void SubTimeLoopMng::
execInitEntryPoints(bool is_continue)
{
  m_common.m_sub_loop_call.add(this);

  String where = (is_continue) ? IEntryPoint::WContinueInit : IEntryPoint::WStartInit;

  for (EntryPointList::Enumerator i(m_internal_api.m_init_entry_points); ++i;) {
    IEntryPoint* ic = *i;
    if (ic->subTimeLoopMng() == nullptr) {
      if (ic->where() == IEntryPoint::WInit || ic->where() == where)
        _execOneEntryPoint(ic);
    }
    else {
      m_current_entry_point_ptr = ic;
      m_observables[eTimeLoopEventType::BeginEntryPoint]->notifyAllObservers();
      ic->subTimeLoopMng()->execInitEntryPoints(is_continue);
      m_observables[eTimeLoopEventType::EndEntryPoint]->notifyAllObservers();
      m_current_entry_point_ptr = nullptr;
    }
  }

  m_common.m_sub_loop_call.removeAt(m_common.m_sub_loop_call.count() - 1);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

void SubTimeLoopMng::
execExitEntryPoints()
{
  m_common.m_sub_loop_call.add(this);

  for (EntryPointList::Enumerator i(m_internal_api.m_exit_entry_points); ++i;) {
    IEntryPoint* ic = *i;
    if (ic->subTimeLoopMng() == nullptr) {
      _execOneEntryPoint(ic);
    }
    else {
      m_current_entry_point_ptr = ic;
      m_observables[eTimeLoopEventType::BeginEntryPoint]->notifyAllObservers();
      ic->subTimeLoopMng()->execExitEntryPoints();
      m_observables[eTimeLoopEventType::EndEntryPoint]->notifyAllObservers();
      m_current_entry_point_ptr = nullptr;
    }
  }

  m_common.m_sub_loop_call.removeAt(m_common.m_sub_loop_call.count() - 1);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

void SubTimeLoopMng::
execRestoreEntryPoints()
{
  m_common.m_sub_loop_call.add(this);

  for (EntryPointList::Enumerator i(m_internal_api.m_restore_entry_points); ++i;) {
    IEntryPoint* ic = *i;
    if (ic->subTimeLoopMng() == nullptr) {
      _execOneEntryPoint(ic);
    }
    else {
      m_current_entry_point_ptr = ic;
      m_observables[eTimeLoopEventType::BeginEntryPoint]->notifyAllObservers();
      ic->subTimeLoopMng()->execRestoreEntryPoints();
      m_observables[eTimeLoopEventType::EndEntryPoint]->notifyAllObservers();
      m_current_entry_point_ptr = nullptr;
    }
  }

  m_common.m_sub_loop_call.removeAt(m_common.m_sub_loop_call.count() - 1);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

void SubTimeLoopMng::
execBuildEntryPoints()
{
  m_common.m_sub_loop_call.add(this);

  for (EntryPointList::Enumerator i(m_internal_api.m_build_entry_points); ++i;) {
    IEntryPoint* ic = *i;
    if (ic->subTimeLoopMng() == nullptr) {
      if (ic->where() == IEntryPoint::WBuild)
        _execOneEntryPoint(ic);
    }
    else {
      m_current_entry_point_ptr = ic;
      m_observables[eTimeLoopEventType::BeginEntryPoint]->notifyAllObservers();
      ic->subTimeLoopMng()->execBuildEntryPoints();
      m_observables[eTimeLoopEventType::EndEntryPoint]->notifyAllObservers();
      m_current_entry_point_ptr = nullptr;
    }
  }

  m_common.m_sub_loop_call.removeAt(m_common.m_sub_loop_call.count() - 1);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

void SubTimeLoopMng::
execOnMeshChangedEntryPoints()
{
  m_common.m_sub_loop_call.add(this);

  for (EntryPointList::Enumerator i(m_internal_api.m_on_mesh_changed_entry_points); ++i;) {
    IEntryPoint* ic = *i;
    if (ic->subTimeLoopMng() == nullptr) {
      info() << "Execute: " << ic->name();
      _execOneEntryPoint(ic);
    }
    else {
      m_current_entry_point_ptr = ic;
      m_observables[eTimeLoopEventType::BeginEntryPoint]->notifyAllObservers();
      ic->subTimeLoopMng()->execOnMeshChangedEntryPoints();
      m_observables[eTimeLoopEventType::EndEntryPoint]->notifyAllObservers();
      m_current_entry_point_ptr = nullptr;
    }
  }

  m_common.m_sub_loop_call.removeAt(m_common.m_sub_loop_call.count() - 1);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

void SubTimeLoopMng::
execOnMeshRefinementEntryPoints()
{
  m_common.m_sub_loop_call.add(this);

  for (EntryPointList::Enumerator i(m_internal_api.m_on_mesh_refinement_entry_points); ++i;) {
    IEntryPoint* ic = *i;
    if (ic->subTimeLoopMng() == nullptr) {
      info() << "Execute: " << ic->name();
      _execOneEntryPoint(ic);
    }
    else {
      m_current_entry_point_ptr = ic;
      m_observables[eTimeLoopEventType::BeginEntryPoint]->notifyAllObservers();
      ic->subTimeLoopMng()->execOnMeshRefinementEntryPoints();
      m_observables[eTimeLoopEventType::EndEntryPoint]->notifyAllObservers();
      m_current_entry_point_ptr = nullptr;
    }
  }

  m_common.m_sub_loop_call.removeAt(m_common.m_sub_loop_call.count() - 1);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

void SubTimeLoopMng::
_execOneEntryPoint(IEntryPoint* ic, Integer index, bool do_verif)
{
  ARCANE_ASSERT((ic->subTimeLoopMng() == nullptr), ("_execOneEntryPoint() with subEntryPoint"));
  m_current_entry_point_ptr = ic;
  m_observables[eTimeLoopEventType::BeginEntryPoint]->notifyAllObservers();
  ic->executeEntryPoint();
  m_observables[eTimeLoopEventType::EndEntryPoint]->notifyAllObservers();
  m_current_entry_point_ptr = nullptr;
  if (m_common.m_verification_at_entry_point && !m_common.m_verification_only_at_exit)
    _checkVerif(ic->name(), index, do_verif);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

void SubTimeLoopMng::
_checkVerif(const String& entry_point_name, Integer index, bool do_verif)
{
  IParallelMng* pm = m_sub_domain->parallelMng();

  ISubDomain* sd = m_sub_domain;
  IApplication* app = sd->application();
  VariableComparer variable_comparer;
  VariableComparerArgs sync_compare_args = variable_comparer.buildForCheckIfSync();
  sync_compare_args.setMaxPrint(5);

  if ((m_common.m_verif_type == TimeLoopMngUtils::VerifRead || m_common.m_verif_type == TimeLoopMngUtils::VerifWrite) && !m_common.m_verifier_service.get()) {
    String service_name1 = platform::getEnvironmentVariable("STDENV_VERIF_SERVICE");
    if (service_name1.empty())
      service_name1 = "ArcaneBasicVerifier2";

    ServiceFinder2T<IVerifierService, ISubDomain> sf(app, sd);
    m_common.m_verifier_service = sf.createReference(service_name1);
    if (!m_common.m_verifier_service.get()) {
      warning() << "No verification service is available."
                << " No verification will be performed";
      m_common.m_verif_type = TimeLoopMngUtils::VerifNone;
    }
    if (m_common.m_verifier_service.get()) {
      info() << "Use the service <" << service_name1
             << "> for verification";
    }
  }

  if (pm->isParallel()) {
    if (m_common.m_verif_type == TimeLoopMngUtils::VerifSync) {
      Integer nb_error = 0;
      VariableCollection variables(m_sub_domain->variableMng()->usedVariables());
      for (VariableCollection::Enumerator i(variables); ++i;) {
        IVariable* var = *i;
        if (var->property() & IVariable::PNoNeedSync)
          continue;
        if (var->isPartial())
          continue;
        VariableComparerResults r = variable_comparer.apply(var, sync_compare_args);
        nb_error += r.nbDifference();
      }
      if (nb_error != 0)
        info() << "Error in synchronization nb_error=" << nb_error
               << " entry_point=" << entry_point_name;
    }
  }

  if (m_common.m_verif_type == TimeLoopMngUtils::VerifSameReplica && pm->replication()->hasReplication()) {
    _checkVerifSameOnAllReplica(entry_point_name);
  }

  if ((m_common.m_verif_type == TimeLoopMngUtils::VerifRead || m_common.m_verif_type == TimeLoopMngUtils::VerifWrite) && do_verif) {
    Integer current_iter = m_sub_domain->commonVariables().globalIteration();
    if (current_iter >= 0) {
      {
        StringBuilder path = Directory(m_common.m_verif_path).file("verif_file");
        if (m_common.m_verif_same_parallel) {
          path += "_";
          path += pm->commRank();
        }

        StringBuilder sub_dir;
        sub_dir += "iter";
        sub_dir += current_iter;
        sub_dir += "/";
        sub_dir += entry_point_name;
        sub_dir += index;

        m_common.m_verifier_service->setFileName(path.toString());
        m_common.m_verifier_service->setSubDir(sub_dir.toString());
        m_common.m_verifier_service->setComputeDifferenceMethod(m_common.m_compute_diff_method);
      }
      bool parallel_sequential = pm->isParallel();
      if (m_common.m_verif_same_parallel)
        parallel_sequential = false;
      if (m_common.m_verif_type == TimeLoopMngUtils::VerifRead) {

        // Activate this part if we want to save the current values
#if 0
        {
          ServiceFinder2T<IVerifierService,ISubDomain> sf(app,sd);
          ScopedPtrT<IVerifierService> current_save(sf.find(service_name1));
          if (current_save.get()){
            current_save->setFileName(m_common.m_verifier_service->fileName()+"_current");
            current_save->setSubDir(m_common.m_verifier_service->subDir());
            current_save->writeReferenceFile();
          }
        }
#endif

        // In read mode, disable floating point exceptions to avoid
        // errors when comparing uninitialized variables
        {
          FloatingPointExceptionSentry fpes(false);
          m_common.m_verifier_service->doVerifFromReferenceFile(parallel_sequential,
                                                                platform::getEnvironmentVariable("STDENV_VERIF_SKIP_GHOSTS").null());
        }
      }
      if (m_common.m_verif_type == TimeLoopMngUtils::VerifWrite)
        m_common.m_verifier_service->writeReferenceFile();
    }
  }
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

void SubTimeLoopMng::
_checkVerifSameOnAllReplica(const String& entry_point_name)
{
  info() << "CHECK: comparing variables values on all replica"
         << " entry_point_name=" << entry_point_name;
  ISubDomain* sd = m_sub_domain;
  IParallelMng* replica_pm = sd->parallelMng()->replication()->replicaParallelMng();
  IVariableMng* vm = sd->variableMng();
  VariableCollection variables(vm->usedVariables());
  VariableList vars_to_check;
  for (VariableCollection::Enumerator i(variables); ++i;) {
    IVariable* var = *i;
    if (var->property() & IVariable::PNoReplicaSync)
      continue;
    if (var->isPartial())
      continue;
    // For now, we do not support comparison between replicas
    // of 'String' type variables.
    if (var->dataType() == DT_String)
      continue;
    vars_to_check.add(var);
  }
  VariableCollection common_vars = vm->utilities()->filterCommonVariables(replica_pm, vars_to_check, true);

  Integer nb_error = 0;
  VariableComparer variable_comparer;
  {
    VariableComparerArgs compare_args = variable_comparer.buildForCheckIfSameOnAllReplica();
    compare_args.setMaxPrint(10);
    FloatingPointExceptionSentry fpes(false);
    for (VariableCollection::Enumerator ivar(common_vars); ++ivar;) {
      IVariable* var = *ivar;
      VariableComparerResults r = variable_comparer.apply(var, compare_args);
      nb_error += r.nbDifference();
    }
  }

  if (nb_error != 0)
    info() << "Errors in comparing values between replica nb_error=" << nb_error
           << " entry_point=" << entry_point_name;
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

void SubTimeLoopMng::
setMaxIteration(Integer max_iteration)
{
  ARCANE_FATAL_IF((max_iteration < 0), ("Max iteration cannot be negative"));
  m_max_iteration = max_iteration;
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // End namespace Arcane

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/
