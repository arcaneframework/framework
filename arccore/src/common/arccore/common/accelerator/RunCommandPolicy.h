// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* RunCommandPolicy.h                                          (C) 2000-2026 */
/*                                                                           */
/* Compile-time policies associated with a RunCommand.                       */
/*---------------------------------------------------------------------------*/
#ifndef ARCCORE_COMMON_ACCELERATOR_RUNCOMMANDPOLICY_H
#define ARCCORE_COMMON_ACCELERATOR_RUNCOMMANDPOLICY_H
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include "arccore/common/CommonGlobal.h"

#include <type_traits>

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace Arcane::Accelerator
{

/*!
 * \brief Compile-time list of policies for a RunCommand loop.
 *
 * A policy list is supplied as the template argument to
 * \c withRunCommandPolicy() or \c launchRunCommand(). For example:
 * \code
 * using MyPolicies = RunCommandPolicy<HostOnly>;
 * \endcode
 *
 * Use \c AddRunCommandPolicyT and \c RemoveRunCommandPolicyT to derive
 * new lists. A list cannot contain the same policy more than once when using
 * \c AddRunCommandPolicyT.
 */
template <typename... Policies>
struct RunCommandPolicy
{};

/*!
 * \brief Enables grid-stride iteration for a RunCommand loop.
 *
 * Used for CUDA and HIP loops. The number of strides is taken from the
 * RunCommand's \c addNbStride() setting. This policy has no effect on host
 * execution or the SYCL backend.
 */
struct EnableGridStride
{};

/*!
 * \brief Runs a RunCommand loop only on an accelerator.
 *
 * When the command uses a host execution policy, the loop body is skipped.
 */
struct AcceleratorOnly
{};

/*!
 * \brief Runs a RunCommand loop only on the host.
 *
 * When the command uses an accelerator execution policy, the loop body is
 * skipped. Host execution includes sequential and threaded execution.
 */
struct HostOnly
{};

namespace Impl
{

template <typename Policy, typename List>
struct HasRunCommandPolicy;

template <typename Policy, typename... Policies>
struct HasRunCommandPolicy<Policy, RunCommandPolicy<Policies...>>
: std::bool_constant<(std::is_same_v<Policy, Policies> || ...)>
{};

template <typename Head, typename List>
struct PrependRunCommandPolicy;

template <typename Head, typename... Policies>
struct PrependRunCommandPolicy<Head, RunCommandPolicy<Policies...>>
{
  using type = RunCommandPolicy<Head, Policies...>;
};

template <typename Policy, typename... Policies>
struct RemoveRunCommandPolicyImpl;

template <typename Policy>
struct RemoveRunCommandPolicyImpl<Policy>
{
  using type = RunCommandPolicy<>;
};

template <typename Policy, typename Head, typename... Tail>
struct RemoveRunCommandPolicyImpl<Policy, Head, Tail...>
{
 private:

  using TailList = typename RemoveRunCommandPolicyImpl<Policy, Tail...>::type;

 public:

  using type = std::conditional_t<
    std::is_same_v<Policy, Head>, TailList,
    typename PrependRunCommandPolicy<Head, TailList>::type>;
};

} // namespace Impl

//! True when a Policy occurs in a List.
template <typename Policy, typename List>
inline constexpr bool HasRunCommandPolicyV = Impl::HasRunCommandPolicy<Policy, List>::value;

/*!
 * \brief Type trait that appends a policy to a RunCommandPolicy list.
 *
 * Instantiation fails at compile time if the policy is already in the list.
 * Use \c AddRunCommandPolicyT to access the resulting list type.
 */
template <typename Policy, typename List>
struct AddRunCommandPolicy;

template <typename Policy, typename... Policies>
struct AddRunCommandPolicy<Policy, RunCommandPolicy<Policies...>>
{
  static_assert(!HasRunCommandPolicyV<Policy, RunCommandPolicy<Policies...>>,
                "RunCommandPolicy cannot contain duplicate policies");

  using type = RunCommandPolicy<Policies..., Policy>;
};

//! Alias for the policy list produced by AddRunCommandPolicy.
template <typename Policy, typename List>
using AddRunCommandPolicyT = typename AddRunCommandPolicy<Policy, List>::type;

/*!
 * \brief Type trait that removes every occurrence of a policy from a list.
 *
 * Use \c RemoveRunCommandPolicyT to access the resulting list type.
 */
template <typename Policy, typename List>
struct RemoveRunCommandPolicy;

template <typename Policy, typename... Policies>
struct RemoveRunCommandPolicy<Policy, RunCommandPolicy<Policies...>>
: Impl::RemoveRunCommandPolicyImpl<Policy, Policies...>
{};

//! Alias for the policy list produced by RemoveRunCommandPolicy.
template <typename Policy, typename List>
using RemoveRunCommandPolicyT = typename RemoveRunCommandPolicy<Policy, List>::type;

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // namespace Arcane::Accelerator

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#endif
