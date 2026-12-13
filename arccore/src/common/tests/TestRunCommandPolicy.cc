// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------

#include <gtest/gtest.h>

#include "arccore/common/accelerator/RunCommandPolicy.h"

using namespace Arcane::Accelerator;

namespace
{

struct PolicyA
{};
struct PolicyB
{};
struct PolicyC
{};

using EmptyPolicySet = RunCommandPolicy<>;
using PolicySet = RunCommandPolicy<PolicyA, PolicyB>;
using AddedPolicySet = AddRunCommandPolicyT<PolicyC, PolicySet>;
using RemovedPolicySet = RemoveRunCommandPolicyT<PolicyA, PolicySet>;
using RemoveAllPolicySet = RemoveRunCommandPolicyT<PolicyA, RunCommandPolicy<PolicyA, PolicyB, PolicyA>>;
using GridStridePolicySet = AddRunCommandPolicyT<EnableGridStride, RunCommandPolicy<>>;
using AcceleratorPolicySet = AddRunCommandPolicyT<AcceleratorOnly, RunCommandPolicy<>>;
using HostPolicySet = AddRunCommandPolicyT<HostOnly, RunCommandPolicy<>>;

static_assert(!HasRunCommandPolicyV<PolicyA, EmptyPolicySet>);
static_assert(HasRunCommandPolicyV<PolicyA, PolicySet>);
static_assert(!HasRunCommandPolicyV<PolicyC, PolicySet>);
static_assert(std::is_same_v<AddedPolicySet, RunCommandPolicy<PolicyA, PolicyB, PolicyC>>);
static_assert(std::is_same_v<RemovedPolicySet, RunCommandPolicy<PolicyB>>);
static_assert(std::is_same_v<RemoveAllPolicySet, RunCommandPolicy<PolicyB>>);
static_assert(HasRunCommandPolicyV<EnableGridStride, GridStridePolicySet>);
static_assert(HasRunCommandPolicyV<AcceleratorOnly, AcceleratorPolicySet>);
static_assert(HasRunCommandPolicyV<HostOnly, HostPolicySet>);

} // namespace

TEST(RunCommandPolicy, CompileTimeOperations)
{
  EXPECT_TRUE((HasRunCommandPolicyV<PolicyA, PolicySet>));
  EXPECT_FALSE((HasRunCommandPolicyV<PolicyC, PolicySet>));
  EXPECT_TRUE((std::is_same_v<AddedPolicySet, RunCommandPolicy<PolicyA, PolicyB, PolicyC>>));
  EXPECT_TRUE((std::is_same_v<RemovedPolicySet, RunCommandPolicy<PolicyB>>));
}
