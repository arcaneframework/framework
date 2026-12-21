// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* HowToTestModule.cc                                          (C) 2000-2026 */
/*                                                                           */
/* How to test my Arcane dev.                                                */
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

/*---------------------------------------------------------------------------*/
// Ordre :
// - arccore/common/*
// - arcane/utils/*
// - arcane/core/*
// - Fichier _axl.h
/*---------------------------------------------------------------------------*/

#include "arccore/common/List.h"

#include "arcane/core/ITimeLoop.h"
#include "arcane/core/ITimeLoopMng.h"
#include "arcane/core/TimeLoopEntryPointInfo.h"

/*---------------------------------------------------------------------------*/
// Il est nécessaire de modifier `how_to_test`.
/*---------------------------------------------------------------------------*/
#include "arcane/tests/how_to_test/HowToTest_axl.h"

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

/*---------------------------------------------------------------------------*/
// Les tests se placent dans le namespace ArcaneTest.
/*---------------------------------------------------------------------------*/
namespace ArcaneTest
{

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

using namespace Arcane;

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

class HowToTestModule
: public ArcaneHowToTestObject
{

 public:

  explicit HowToTestModule(const ModuleBuildInfo& mbi);
  ~HowToTestModule() override = default;

 public:

  /*---------------------------------------------------------------------------*/
  // Méthode pour remplacer le fichier .config.
  /*---------------------------------------------------------------------------*/
  static void staticInitialize(ISubDomain* sd);

 public:

  void init() override;
  void compute() override;
  void exit() override;

 private:

};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

HowToTestModule::
HowToTestModule(const ModuleBuildInfo& mbi)
: ArcaneHowToTestObject(mbi)
{}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

void HowToTestModule::
staticInitialize(ISubDomain* sd)
{
  String time_loop_name("HowToTestLoop");

  ITimeLoopMng* tlm = sd->timeLoopMng();
  ITimeLoop* time_loop = tlm->createTimeLoop(time_loop_name);

  {
    List<TimeLoopEntryPointInfo> clist;
    clist.add(TimeLoopEntryPointInfo("HowToTest.init"));
    time_loop->setEntryPoints(ITimeLoop::WInit, clist);
  }

  {
    List<TimeLoopEntryPointInfo> clist;
    clist.add(TimeLoopEntryPointInfo("HowToTest.compute"));
    time_loop->setEntryPoints(ITimeLoop::WComputeLoop, clist);
  }

  {
    StringList clist;
    clist.add("HowToTest");
    time_loop->setRequiredModulesName(clist);
    clist.clear();
    clist.add("ArcanePostProcessing");
    clist.add("ArcaneCheckpoint");
    time_loop->setOptionalModulesName(clist);
  }

  tlm->registerTimeLoop(time_loop);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

void HowToTestModule::
init()
{
  info() << "Module HowToTest INIT";
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

void HowToTestModule::
compute()
{
  info() << "Module HowToTest COMPUTE";
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

void HowToTestModule::
exit()
{
  info() << "Module HowToTest COMPUTE";
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

ARCANE_REGISTER_MODULE_HOWTOTEST(HowToTestModule);

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // End namespace ArcaneTest

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/
