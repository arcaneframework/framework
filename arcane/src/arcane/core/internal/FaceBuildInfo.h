// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* FaceBuildInfo.h                                             (C) 2000-2026 */
/*                                                                           */
/* Information to build a face.                                              */
/*---------------------------------------------------------------------------*/
#ifndef ARCANE_CORE_INTERNAL_FACEBUILDINFO_H
#define ARCANE_CORE_INTERNAL_FACEBUILDINFO_H
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include "arcane/core/ItemTypeId.h"

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace Arcane
{

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/
/*!
 * \brief Information to build a face.
 *
 * This is used when adding faces in a mesh.
 * Instances of this class are temporary objects and should not be kept in
 * other instances
 */
class ARCANE_CORE_EXPORT FaceBuildInfo
{
 public:

  FaceBuildInfo(Int64 uid, ItemTypeId type_id, Int16 nb_node)
  : m_unique_id(uid)
  , m_type_id(type_id)
  , m_nb_node(nb_node)
  {}

 public:

  //! Type of the face entity
  Int64 uniqueId() const { return m_unique_id; }
  //! Type of the face entity
  ItemTypeId typeId() const { return m_type_id; }
  //! Number of nodes of the face
  Int16 nbNode() const { return m_nb_node; }

 private:

  Int64 m_unique_id = NULL_ITEM_UNIQUE_ID;
  ItemTypeId m_type_id = ITI_NullType;
  Int16 m_nb_node = 0;
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // End namespace Arcane

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#endif
