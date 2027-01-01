// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2027 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* TestAlinaContext.cc                                         (C) 2000-2027 */
/*                                                                           */
/* Unit tests for the 'AlinaContext' class.                                  */
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include <gtest/gtest.h>

#include "arccore/alina/AlinaContext.h"

#include "arccore/common/accelerator/RunQueue.h"
#include "arccore/common/accelerator/Runner.h"

#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

using namespace Arcane;
using namespace Arcane::Alina;

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

// Check the const-correctness of the 'queue()' accessors: the const overload
// must return a const reference so that a const 'AlinaContext' cannot be used
// to modify the shared context.
static_assert(std::is_same_v<decltype(std::declval<const AlinaContext&>().queue()), const Accelerator::RunQueue&>);

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

using namespace Arcane::Accelerator;

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

TEST(alina_test_alina_context, default_context_has_null_queue)
{
  AlinaContext ctx;
  EXPECT_TRUE(ctx.queue().isNull());
}

/*---------------------------------------------------------------------------*/

TEST(alina_test_alina_context, construct_with_queue)
{
  Runner runner(eExecutionPolicy::Sequential);
  RunQueue queue(makeQueue(runner));
  AlinaContext ctx(queue);
  EXPECT_FALSE(ctx.queue().isNull());
}

/*---------------------------------------------------------------------------*/

TEST(alina_test_alina_context, copies_share_same_context)
{
  Runner runner(eExecutionPolicy::Sequential);
  RunQueue queue(makeQueue(runner));
  AlinaContext ctx(queue);
  AlinaContext copy1(ctx);
  AlinaContext copy2;
  copy2 = ctx;

  // All the copies reference the same implementation, so they share
  // the same 'RunQueue' instance.
  EXPECT_EQ(&ctx.queue(), &copy1.queue());
  EXPECT_EQ(&ctx.queue(), &copy2.queue());
  EXPECT_FALSE(copy1.queue().isNull());
  EXPECT_FALSE(copy2.queue().isNull());
}

/*---------------------------------------------------------------------------*/

TEST(alina_test_alina_context, distinct_contexts_are_independent)
{
  Runner runner(eExecutionPolicy::Sequential);
  RunQueue queue(makeQueue(runner));
  AlinaContext ctx1(queue);
  AlinaContext ctx2(queue);
  EXPECT_NE(&ctx1.queue(), &ctx2.queue());
}

/*---------------------------------------------------------------------------*/

TEST(alina_test_alina_context, move_transfers_context)
{
  Runner runner(eExecutionPolicy::Sequential);
  RunQueue queue(makeQueue(runner));
  AlinaContext ctx(queue);
  AlinaContext reference(ctx);
  AlinaContext moved(std::move(ctx));

  // The moved instance references the same implementation as before
  // the move.
  EXPECT_EQ(&reference.queue(), &moved.queue());
  EXPECT_FALSE(moved.queue().isNull());
}

/*---------------------------------------------------------------------------*/

TEST(alina_test_alina_context, self_copy_assignment_is_safe)
{
  Runner runner(eExecutionPolicy::Sequential);
  RunQueue queue(makeQueue(runner));
  AlinaContext ctx(queue);
  const Accelerator::RunQueue* addr = &ctx.queue();

  ctx = ctx;
  EXPECT_EQ(addr, &ctx.queue());
  EXPECT_FALSE(ctx.queue().isNull());
}

/*---------------------------------------------------------------------------*/

TEST(alina_test_alina_context, self_move_assignment_leaves_valid_instance)
{
  Runner runner(eExecutionPolicy::Sequential);
  RunQueue queue(makeQueue(runner));
  AlinaContext ctx(queue);

  ctx = std::move(ctx);

  // After a self move-assignment the instance must still be usable:
  // it can be assigned a new value and destroyed.
  AlinaContext other(queue);
  ctx = other;
  EXPECT_FALSE(ctx.queue().isNull());
}

/*---------------------------------------------------------------------------*/

TEST(alina_test_alina_context, concurrent_copy_and_destroy)
{
  // Exercise the atomic reference counter of the shared implementation.
  Runner runner(eExecutionPolicy::Sequential);
  RunQueue queue(makeQueue(runner));
  AlinaContext ctx(queue);
  constexpr int nb_threads = 4;
  constexpr int nb_iterations = 1000;

  std::vector<std::thread> threads;
  for (int i = 0; i < nb_threads; ++i)
  {
    threads.emplace_back([&ctx]() {
      for (int j = 0; j < nb_iterations; ++j)
      {
        AlinaContext copy(ctx);
        (void)copy;
      }
    });
  }
  for (auto& t : threads)
    t.join();

  // The original context must still be valid after all the copies
  // have been destroyed.
  EXPECT_FALSE(ctx.queue().isNull());
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/
