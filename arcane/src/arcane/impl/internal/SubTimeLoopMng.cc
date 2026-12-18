// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* SubTimeLoopMng.cc                                              (C) 2000-2026 */
/*                                                                           */
/* Time loop manager.                                                        */
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include "arcane/impl/internal/SubTimeLoopMng.h"

#include "arccore/base/Directory.h"

#include "arcane/utils/GoBackwardException.h"
#include "arcane/utils/FloatingPointExceptionSentry.h"
#include "arcane/utils/PlatformUtils.h"
#include "arcane/utils/StringBuilder.h"

#include "arcane/core/CommonVariables.h"
#include "arcane/core/IBackwardMng.h"
#include "arcane/core/IModule.h"
#include "arcane/core/IParallelMng.h"
#include "arcane/core/IParallelReplication.h"
#include "arcane/core/IVariableMng.h"
#include "arcane/core/IVariableUtilities.h"
#include "arcane/core/IVerifierService.h"
#include "arcane/core/ServiceFinder2.h"
#include "arcane/core/VariableCollection.h"

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace Arcane
{

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

int SubTimeLoopMng::
doOneIteration(Integer& index)
{
  m_nb_loop = 0;

  m_common.m_sub_loop_call.add(this);

  bool is_end = false;
  while (!is_end) {
    for (EntryPointList::Enumerator i(m_loop_entry_points); ++i; ++index) {
      IEntryPoint* ep = *i;

      if (ep->subTimeLoopMng() != nullptr) {
        m_current_entry_point_ptr = ep;
        ep->subTimeLoopMng()->doOneIteration(index);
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

    m_nb_loop++;
    m_nb_loop_total++;

    if (m_stop_compute) {
      m_stop_compute = false;
      is_end = true;
    }
  }

  m_common.m_sub_loop_call.removeAt(m_common.m_sub_loop_call.count() - 1);
  return 0;
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

void SubTimeLoopMng::
doExecNextEntryPoint(bool& is_last)
{
  if (!m_used_time_loop)
    ARCANE_FATAL("No time loop");

  is_last = true;

  const EntryPointList& cl = m_loop_entry_points;

  if (cl.empty())
    return;

  if (m_current_entry_point >= cl.count())
    m_current_entry_point = 0;

  _execOneEntryPoint(cl[m_current_entry_point]);

  ++m_current_entry_point;

  is_last = (m_current_entry_point >= cl.count());
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

IEntryPoint* SubTimeLoopMng::
nextEntryPoint()
{
  //return m_loop_entry_points->EntryPointList()[m_current_entry_point];
  const EntryPointList& cl = m_loop_entry_points;
  if (m_current_entry_point >= cl.count())
    return nullptr;
  return cl[m_current_entry_point];
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

void SubTimeLoopMng::
execInitEntryPoints(bool is_continue)
{
  m_common.m_sub_loop_call.add(this);

  String where = (is_continue) ? IEntryPoint::WContinueInit : IEntryPoint::WStartInit;

  for (EntryPointList::Enumerator i(m_init_entry_points); ++i;) {
    IEntryPoint* ic = *i;
    if (ic->subTimeLoopMng() == nullptr) {
      if (ic->where() == IEntryPoint::WInit || ic->where() == where)
        _execOneEntryPoint(ic);
    }
    else {
      m_current_entry_point_ptr = ic;
      ic->subTimeLoopMng()->execInitEntryPoints(is_continue);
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

  for (EntryPointList::Enumerator i(m_exit_entry_points); ++i;) {
    IEntryPoint* ic = *i;
    if (ic->subTimeLoopMng() == nullptr) {
      _execOneEntryPoint(ic);
    }
    else {
      m_current_entry_point_ptr = ic;
      ic->subTimeLoopMng()->execExitEntryPoints();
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

  for (EntryPointList::Enumerator i(m_restore_entry_points); ++i;) {
    IEntryPoint* ic = *i;
    if (ic->subTimeLoopMng() == nullptr) {
      _execOneEntryPoint(ic);
    }
    else {
      m_current_entry_point_ptr = ic;
      ic->subTimeLoopMng()->execRestoreEntryPoints();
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

  for (EntryPointList::Enumerator i(m_build_entry_points); ++i;) {
    IEntryPoint* ic = *i;
    if (ic->subTimeLoopMng() == nullptr) {
      if (ic->where() == IEntryPoint::WBuild)
        _execOneEntryPoint(ic);
    }
    else {
      m_current_entry_point_ptr = ic;
      ic->subTimeLoopMng()->execBuildEntryPoints();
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

  for (EntryPointList::Enumerator i(m_on_mesh_changed_entry_points); ++i;) {
    IEntryPoint* ic = *i;
    if (ic->subTimeLoopMng() == nullptr) {
      info() << "Execute: " << ic->name();
      _execOneEntryPoint(ic);
    }
    else {
      m_current_entry_point_ptr = ic;
      ic->subTimeLoopMng()->execOnMeshChangedEntryPoints();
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

  for (EntryPointList::Enumerator i(m_on_mesh_refinement_entry_points); ++i;) {
    IEntryPoint* ic = *i;
    if (ic->subTimeLoopMng() == nullptr) {
      info() << "Execute: " << ic->name();
      _execOneEntryPoint(ic);
    }
    else {
      m_current_entry_point_ptr = ic;
      ic->subTimeLoopMng()->execOnMeshRefinementEntryPoints();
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
  IParallelMng* pm = subDomain()->parallelMng();

  ISubDomain* sd = subDomain();
  IApplication* app = sd->application();
  VariableComparer variable_comparer;
  VariableComparerArgs sync_compare_args = variable_comparer.buildForCheckIfSync();
  sync_compare_args.setMaxPrint(5);

  if ((m_common.m_verif_type == TimeLoopMngCommon::VerifRead || m_common.m_verif_type == TimeLoopMngCommon::VerifWrite) && !m_common.m_verifier_service.get()) {
    String service_name1 = platform::getEnvironmentVariable("STDENV_VERIF_SERVICE");
    if (service_name1.empty())
      service_name1 = "ArcaneBasicVerifier2";

    ServiceFinder2T<IVerifierService, ISubDomain> sf(app, sd);
    m_common.m_verifier_service = sf.createReference(service_name1);
    if (!m_common.m_verifier_service.get()) {
      warning() << "No verification service is available."
                << " No verification will be performed";
      m_common.m_verif_type = TimeLoopMngCommon::VerifNone;
    }
    if (m_common.m_verifier_service.get()) {
      info() << "Use the service <" << service_name1
             << "> for verification";
    }
  }

  if (pm->isParallel()) {
    if (m_common.m_verif_type == TimeLoopMngCommon::VerifSync) {
      Integer nb_error = 0;
      VariableCollection variables(subDomain()->variableMng()->usedVariables());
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

  if (m_common.m_verif_type == TimeLoopMngCommon::VerifSameReplica && pm->replication()->hasReplication()) {
    _checkVerifSameOnAllReplica(entry_point_name);
  }

  if ((m_common.m_verif_type == TimeLoopMngCommon::VerifRead || m_common.m_verif_type == TimeLoopMngCommon::VerifWrite) && do_verif) {
    Integer current_iter = subDomain()->commonVariables().globalIteration();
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
      if (m_common.m_verif_type == TimeLoopMngCommon::VerifRead) {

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
      if (m_common.m_verif_type == TimeLoopMngCommon::VerifWrite)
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
  ISubDomain* sd = subDomain();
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

} // End namespace Arcane

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/
