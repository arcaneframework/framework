// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* ISubTimeLoopMng.h                                           (C) 2000-2026 */
/*                                                                           */
/* Sub time loop manager interface.                                          */
/*---------------------------------------------------------------------------*/
#ifndef ARCANE_CORE_ISUBTIMELOOPMNG_H
#define ARCANE_CORE_ISUBTIMELOOPMNG_H
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include "arcane/core/ArcaneTypes.h"

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace Arcane
{

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

class ISubTimeLoopMngInternal;

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

/*!
 * \brief Interface for sub time loop manager.
 *
 * The sub time loop consists of three parts, executed in the following order:
 * \arg initialization (Init)
 * \arg compute loop (ComputeLoop)
 * \arg termination (Exit)
 *
 * These parts must be specified in the main time loop list of entry points to
 * be called by Arcane.
 *
 * Initialization and termination are called only once.
 * However, the compute loop is executed as long as no one requests
 * an explicit stop via the stopComputeLoop() method.
 */
class ISubTimeLoopMng
{
 public:

  virtual ~ISubTimeLoopMng() = default;

 public:

  /*!
   * \brief Indicates that the compute loop must stop.
   *
   * If \a is_final_time is true, it indicates that the final time has been reached.
   * If \a has_error is true, it indicates that the calculation stopped due to an
   * error. In this case, the application return code will be different from 0.
   */
  virtual void stopComputeLoop(bool has_error) = 0;

  /*!
   * \brief Returns the list of 'ComputeLoop' type entry points in the sub time loop.
   */
  virtual EntryPointCollection loopEntryPoints() = 0;

  /*!
   * \brief List of all entry points for the current time loop.
   */
  virtual EntryPointCollection usedTimeLoopEntryPoints() = 0;

  /*!
   * \brief Returns the time loop used.
   */
  virtual ITimeLoop* usedTimeLoop() const = 0;

  /*!
   * \brief Executes the next entry point.
   *
   * \note If the next entry point is a sub time loop, this method will
   * execute the sub time loop.
   *
   * Returns in \a is_last \e true if the entry point that was just
   * executed is the last one of the iteration.
   */
  virtual void doExecNextEntryPoint(bool& is_last) = 0;

  /*!
   * \brief Returns the next entry point to execute or 0 if there is none.
   */
  virtual IEntryPoint* nextEntryPoint() = 0;

  /*!
   * \brief Starts the execution of a compute loop iteration.
   *
   * \retval 0 if the code should continue.
   * \retval >0 if the calculation stops normally.
   * \retval <0 if the calculation stops due to an error.
   */
  virtual int doOneIteration(Integer& index) = 0;

  /*!
   * \brief Executes the compute loop.
   *
   * The compute loop is executed until the stopComputeLoop() method is called
   * or the number of loops performed equals \a max_loop if \a max_loop is not 0.
   * \retval 1 if the code stops normally due to final time reached
   * \retval 2 if the code stops normally due to \a max_loop reached
   * \retval <0 if the calculation stops due to an error.
   */
  virtual int doComputeLoop(Integer& index, Integer max_loop) = 0;

  /*!
   * \brief Executes the exit entry points.
   */
  virtual void execExitEntryPoints() = 0;

  /*!
   * \brief Executes the build entry points.
   */
  virtual void execBuildEntryPoints() = 0;

  /*!
   * \brief Executes the initialization entry points.
   * \param is_continue is true if resuming.
   */
  virtual void execInitEntryPoints(bool is_continue) = 0;

  /*!
   * \brief Executes the entry points after load balancing.
   */
  //virtual void execLoadBalanceEntryPoints() =0;

  /*!
   * \brief Executes the entry points after a mesh change.
   */
  virtual void execOnMeshChangedEntryPoints() = 0;

  /*!
   * \brief Executes the entry points after refinement.
   */
  virtual void execOnMeshRefinementEntryPoints() = 0;

  /*!
   * \brief Executes the entry points after restoration.
   */
  virtual void execRestoreEntryPoints() = 0;

  /*!
   * \brief Returns the entry point currently being executed or 0 if there is none.
   */
  virtual IEntryPoint* currentEntryPoint() = 0;

  /*!
   * \brief Number of compute loops performed.
   *
   * If it's a sub time loop executed by a main time loop, the number of loops
   * is reset to 0 after a stopComputeLoop() call. To get the total number of
   * loops, use the \c nbLoopTotal() method.
   */
  virtual Integer nbLoop() const = 0;

  /*!
   * \brief Number of compute loops performed.
   */
  virtual Integer nbLoopTotal() const = 0;

  /*!
   * \brief Method allowing to set the number of iterations to do before stopping.
   */
  virtual void setMaxIteration(Integer max_iteration) = 0;

  /*!
   * \brief Method allowing to get the number of iterations to do before stopping.
   */
  virtual Integer maxIteration() = 0;

  /*!
   * \brief Positions the reason for stopping the code.
   */
  virtual void setStopReason(eTimeLoopStopReason reason) = 0;

  /*!
   * \brief Reason for stopping the code.
   *
   * If the value is eTimeLoopStopReason::NoStop, then the code
   * is not stopping.
   */
  virtual eTimeLoopStopReason stopReason() const = 0;

  /*!
   * \brief Observable on the instance.
   *
   * The type of the observable is given by \a type
   */
  virtual IObservable* observable(eTimeLoopEventType type) = 0;

 public:

  //! Internal Arcane API
  virtual ISubTimeLoopMngInternal* _internalApi() = 0;
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // namespace Arcane

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#endif
