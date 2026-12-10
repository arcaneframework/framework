// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* ItemTypeMng.cc                                              (C) 2000-2026 */
/*                                                                           */
/* Mesh entity type manager.                                                 */
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include "arcane/core/ItemTypeMng.h"

#include "arcane/utils/ITraceMng.h"
#include "arcane/utils/TraceAccessor.h"
#include "arcane/utils/IStackTraceService.h"
#include "arcane/utils/IOException.h"
#include "arcane/utils/FatalErrorException.h"
#include "arcane/utils/MultiBuffer.h"
#include "arcane/utils/PlatformUtils.h"

#include "arcane/core/ArcaneTypes.h"
#include "arcane/core/ItemTypeId.h"
#include "arcane/core/ItemTypeInfoBuilder.h"
#include "arcane/core/IParallelSuperMng.h"
#include "arcane/core/ItemTypeInfoBuilder.h"
#include "arcane/core/IMesh.h"
#include "arcane/core/MeshKind.h"
#include "arcane/core/ISubDomain.h"
#include "arcane/core/IApplication.h"

#include "arcane/core/internal/FaceBuildInfo.h"

// AMR
#include "arcane/ItemRefinementPattern.h"
#include "internal/ItemTypeMngInternal.h"

#include <map>
#include <set>
#include <fstream>

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace Arcane
{
namespace
{
  constexpr Int16 global_max_nb_node_for_polygon = 512;

  // Number of nodes for additional polygon types.
  // Types up to ITI_Octogon8 still exist.
  Int16 global_polygon_begin_nb_node = 9;
} // namespace

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

const Integer ItemTypeMng::m_nb_builtin_item_type = NB_BASIC_ITEM_TYPE;

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

ItemTypeMng::
ItemTypeMng()
{
  m_internal_api = new ItemTypeMngInternal(this);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

ItemTypeMng::
~ItemTypeMng()
{
  delete m_internal_api;
  delete m_types_buffer;
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

void ItemTypeMng::
build(IMesh* mesh)
{
  if (m_initialized)
    ARCANE_FATAL("ItemTypeMng instance is already initialized");
  // Retrieves the IParallelSuperMng via the application.
  // Once the singleton instance is removed, we can
  // simply use the IParallelMng.
  IParallelSuperMng* super_pm = mesh->subDomain()->application()->parallelSuperMng();
  _buildTypes(mesh, super_pm, mesh->traceMng());
  m_initialized = true;
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

void ItemTypeMng::
build(IParallelSuperMng* parallel_mng, ITraceMng* trace)
{
  _buildSingleton(parallel_mng, trace);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

std::unique_ptr<ItemTypeMng> ItemTypeMng::
createStandalone()
{
  std::unique_ptr<ItemTypeMng> x(new ItemTypeMng());
  x->_buildTypes(nullptr, nullptr, nullptr);
  x->m_initialized = true;
  return x;
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

void ItemTypeMng::
_buildSingleton(IParallelSuperMng* parallel_mng, ITraceMng* trace)
{
  // With MPC, this function can be called multiple times
  // in different threads. Since all threads share
  // the same singleton, only the first thread actually performs the initialization.
  // WARNING: This is incompatible with the readTypes() mode
  // or reading connectivities from an ARCANE_ITEM_TYPE_FILE.
  Int32 max_rank = parallel_mng->commSize() + 1;
  Int32 init_counter = ++m_initialized_counter;
  if (init_counter == 1) {
    _buildTypes(nullptr, parallel_mng, trace);
    m_initialized = true;
    m_initialized_counter = max_rank;
  }
  else
    // Those that do not perform the initialization must wait until this
    // is done.
    while (init_counter < max_rank)
      init_counter = m_initialized_counter.load();
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/
/*!
 * \brief Constructs the entity types.
 *
 * \note For the singleton instance, \a mesh is null.
 * \note For the standalone instance every parameter is null.
 */
void ItemTypeMng::
_buildTypes(IMesh* mesh, IParallelSuperMng* parallel_mng, ITraceMng* trace)
{
  // Constructs the element connectivity.
  // For classical elements, the connectivity is the same as
  // that of VTK, available in the document:
  //
  // https://vtk.org/wp-content/uploads/2015/04/file-formats.pdf

  using Dimension = ItemTypeInfoBuilder::Dimension;
  bool is_non_manifold = false;
  if (mesh)
    is_non_manifold = mesh->meshKind().isNonManifold();

  m_trace = trace;
  m_types.resize(m_nb_builtin_item_type);
  m_types_buffer = new MultiBufferT<ItemTypeInfoBuilder>();

  // Null
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_NullType] = type;

    type->setInfos(this, IT_NullType, "NullType", Dimension::DimUnknown, 0, 0, 0);
  }

  // Vertex
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Vertex] = type;

    type->setInfos(this, IT_Vertex, "Vertex", Dimension::Dim0, 0, 0, 0);
    // TODO check if this type is allowed for cells.
    // If not, a type should be defined
    // for 0D cells that are equivalent to points.
  }

  // FaceVertex (face for 1D meshes)
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_FaceVertex] = type;

    type->setInfos(this, IT_FaceVertex, "FaceVertex", Dimension::Dim0, 1, 0, 0);
    type->setIsValidForCell(false);
  }

  // Line2
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Line2] = type;

    type->setInfos(this, IT_Line2, "Line2", Dimension::Dim1, 2, 0, 0);
    type->setIsValidForCell(true);
  }

  // Line3
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Line3] = type;

    type->setInfos(this, IT_Line3, "Line3", Dimension::Dim1, 3, 0, 0);
    type->setOrder(2, m_types[ITI_Line2]);
    type->setIsValidForCell(false);
  }

  // Line4
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Line4] = type;

    type->setInfos(this, IT_Line4, "Line4", Dimension::Dim1, 4, 0, 0);
    type->setOrder(3, m_types[ITI_Line2]);
    type->setIsValidForCell(false);
  }

  // CellLine2 (cells for 1D meshes)
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_CellLine2] = type;

    type->setInfos(this, IT_CellLine2, "CellLine2", Dimension::Dim1, 2, 0, 2);

    type->addFaceVertex(0, 0);
    type->addFaceVertex(1, 1);
  }

  /*
   * For polygons, faces and edges are identical.
   *
   * \note When declaring edges, we provide the faces that are
   * joined to the current edge
   */

  // Triangle3
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Triangle3] = type;

    type->setInfos(this, IT_Triangle3, "Triangle3", Dimension::Dim2, 3, 3, 3);

    type->addEdgeAndFaceLine(0, { 0, 1 }, { 1, 2 });
    type->addEdgeAndFaceLine(1, { 1, 2 }, { 2, 0 });
    type->addEdgeAndFaceLine(2, { 2, 0 }, { 0, 1 });
  }

  // Triangle6
  {
    // TODO: For now, like triangle3
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Triangle6] = type;

    type->setInfos(this, IT_Triangle6, "Triangle6", Dimension::Dim2, 6, 3, 3);
    type->setOrder(2, m_types[ITI_Triangle3]);

    type->addFaceLine3(0, 0, 1, 3);
    type->addFaceLine3(1, 1, 2, 4);
    type->addFaceLine3(2, 2, 0, 5);

    type->addEdge(0, 0, 1, 1, 2);
    type->addEdge(1, 1, 2, 2, 0);
    type->addEdge(2, 2, 0, 0, 1);
  }

  // Triangle10
  {
    // TODO: For now, like triangle3
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Triangle10] = type;

    type->setInfos(this, IT_Triangle10, "Triangle10", Dimension::Dim2, 10, 3, 3);
    type->setOrder(3, m_types[ITI_Triangle3]);
    type->setHasCenterNode(true);

    type->addFaceLine4(0, 0, 1, 3, 4);
    type->addFaceLine4(1, 1, 2, 5, 6);
    type->addFaceLine4(2, 2, 0, 7, 8);

    type->addEdge(0, 0, 1, 1, 2);
    type->addEdge(1, 1, 2, 2, 0);
    type->addEdge(2, 2, 0, 0, 1);
  }

  // Quad4
  {
    _addPolygonType(IT_Quad4, 4, "Quad4");
  }

  // Quad8
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Quad8] = type;

    type->setInfos(this, IT_Quad8, "Quad8", Dimension::Dim2, 8, 4, 4);
    type->setOrder(2, m_types[ITI_Quad4]);

    type->addFaceLine3(0, 0, 1, 4);
    type->addFaceLine3(1, 1, 2, 5);
    type->addFaceLine3(2, 2, 3, 6);
    type->addFaceLine3(3, 3, 0, 7);

    type->addEdge(0, 0, 1, 3, 1);
    type->addEdge(1, 1, 2, 0, 2);
    type->addEdge(2, 2, 3, 1, 3);
    type->addEdge(3, 3, 0, 2, 0);
  }

  // Quad9
  {
    // Like Quad8 but with an extra node in the middle of the quadrangle
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Quad9] = type;

    type->setInfos(this, IT_Quad9, "Quad9", Dimension::Dim2, 9, 4, 4);
    type->setOrder(2, m_types[ITI_Quad4]);
    type->setHasCenterNode(true);

    type->addFaceLine3(0, 0, 1, 4);
    type->addFaceLine3(1, 1, 2, 5);
    type->addFaceLine3(2, 2, 3, 6);
    type->addFaceLine3(3, 3, 0, 7);

    type->addEdge(0, 0, 1, 3, 1);
    type->addEdge(1, 1, 2, 0, 2);
    type->addEdge(2, 2, 3, 1, 3);
    type->addEdge(3, 3, 0, 2, 0);
  }

  // Pentagon5
  {
    _addPolygonType(IT_Pentagon5, 5, "Pentagon5");
  }

  // Hexagon6
  {
    _addPolygonType(IT_Hexagon6, 6, "Hexagon6");
  }

  // Hexaedron8
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Hexaedron8] = type;

    type->setInfos(this, IT_Hexaedron8, "Hexaedron8", Dimension::Dim3, 8, 12, 6);

    type->addFaceQuad(0, 0, 3, 2, 1);
    type->addFaceQuad(1, 0, 4, 7, 3);
    type->addFaceQuad(2, 0, 1, 5, 4);
    type->addFaceQuad(3, 4, 5, 6, 7);
    type->addFaceQuad(4, 1, 2, 6, 5);
    type->addFaceQuad(5, 2, 3, 7, 6);

    type->addEdge(0, 0, 1, 2, 0);
    type->addEdge(1, 1, 2, 4, 0);
    type->addEdge(2, 2, 3, 5, 0);
    type->addEdge(3, 3, 0, 1, 0);
    type->addEdge(4, 0, 4, 1, 2);
    type->addEdge(5, 1, 5, 2, 4);
    type->addEdge(6, 2, 6, 4, 5);
    type->addEdge(7, 3, 7, 5, 1);
    type->addEdge(8, 4, 5, 3, 2);
    type->addEdge(9, 5, 6, 3, 4);
    type->addEdge(10, 6, 7, 3, 5);
    type->addEdge(11, 7, 4, 3, 1);
  }

  // Hexaedron20
  {
    // For now, like Hexaedron8
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Hexaedron20] = type;

    type->setInfos(this, IT_Hexaedron20, "Hexaedron20", Dimension::Dim3, 20, 12, 6);
    type->setOrder(2, m_types[ITI_Hexaedron8]);

    type->addFaceQuad8(0, 0, 4, 7, 3, 16, 15, 19, 11);
    type->addFaceQuad8(1, 1, 2, 6, 5, 9, 18, 13, 17);
    type->addFaceQuad8(2, 0, 1, 5, 4, 8, 17, 12, 16);
    type->addFaceQuad8(3, 0, 3, 2, 1, 11, 10, 9, 8);
    type->addFaceQuad8(4, 2, 3, 7, 6, 10, 19, 14, 18);
    type->addFaceQuad8(5, 4, 5, 6, 7, 12, 13, 14, 15);

    type->addEdge(0, 0, 1, 2, 0);
    type->addEdge(1, 1, 2, 4, 0);
    type->addEdge(2, 2, 3, 5, 0);
    type->addEdge(3, 3, 0, 1, 0);
    type->addEdge(4, 0, 4, 1, 2);
    type->addEdge(5, 1, 5, 2, 4);
    type->addEdge(6, 2, 6, 4, 5);
    type->addEdge(7, 3, 7, 5, 1);
    type->addEdge(8, 4, 5, 3, 2);
    type->addEdge(9, 5, 6, 3, 4);
    type->addEdge(10, 6, 7, 3, 5);
    type->addEdge(11, 7, 4, 3, 1);
  }

  // Hexaedron27
  {
    // For now, like Hexaedron8
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Hexaedron27] = type;

    type->setInfos(this, IT_Hexaedron27, "Hexaedron27", Dimension::Dim3, 27, 12, 6);
    type->setOrder(2, m_types[ITI_Hexaedron8]);
    type->setHasCenterNode(true);

    type->addFaceQuad9(0, 0, 4, 7, 3, 16, 15, 19, 11, 20);
    type->addFaceQuad9(1, 1, 2, 6, 5, 9, 18, 13, 17, 21);
    type->addFaceQuad9(2, 0, 1, 5, 4, 8, 17, 12, 16, 22);
    type->addFaceQuad9(3, 0, 3, 2, 1, 11, 10, 9, 8, 24);
    type->addFaceQuad9(4, 2, 3, 7, 6, 10, 19, 14, 18, 23);
    type->addFaceQuad9(5, 4, 5, 6, 7, 12, 13, 14, 15, 25);

    type->addEdge(0, 0, 1, 2, 0);
    type->addEdge(1, 1, 2, 4, 0);
    type->addEdge(2, 2, 3, 5, 0);
    type->addEdge(3, 3, 0, 1, 0);
    type->addEdge(4, 0, 4, 1, 2);
    type->addEdge(5, 1, 5, 2, 4);
    type->addEdge(6, 2, 6, 4, 5);
    type->addEdge(7, 3, 7, 5, 1);
    type->addEdge(8, 4, 5, 3, 2);
    type->addEdge(9, 5, 6, 3, 4);
    type->addEdge(10, 6, 7, 3, 5);
    type->addEdge(11, 7, 4, 3, 1);
  }

  // Pyramid5
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Pyramid5] = type;

    type->setInfos(this, IT_Pyramid5, "Pyramid5", Dimension::Dim3, 5, 8, 5);

    type->addFaceQuad(0, 0, 3, 2, 1);
    type->addFaceTriangle(1, 0, 4, 3);
    type->addFaceTriangle(2, 0, 1, 4);
    type->addFaceTriangle(3, 1, 2, 4);
    type->addFaceTriangle(4, 2, 3, 4);

    type->addEdge(0, 0, 1, 2, 0);
    type->addEdge(1, 1, 2, 3, 0);
    type->addEdge(2, 2, 3, 4, 0);
    type->addEdge(3, 3, 0, 1, 0);
    type->addEdge(4, 0, 4, 1, 2);
    type->addEdge(5, 1, 4, 2, 3);
    type->addEdge(6, 2, 4, 3, 4);
    type->addEdge(7, 3, 4, 4, 1);
  }

  // Pyramid13
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Pyramid13] = type;
    type->setInfos(this, IT_Pyramid13, "Pyramid13", Dimension::Dim3, 13, 8, 5);
    type->setOrder(2, m_types[ITI_Pyramid5]);

    type->addFaceQuad8(0, 0, 3, 2, 1, 5, 6, 7, 8);
    type->addFaceTriangle6(1, 0, 4, 3, 9, 12, 8);
    type->addFaceTriangle6(2, 0, 1, 4, 5, 10, 9);
    type->addFaceTriangle6(3, 1, 2, 4, 6, 11, 10);
    type->addFaceTriangle6(4, 2, 3, 4, 7, 12, 11);

    type->addEdge(0, 0, 1, 2, 0);
    type->addEdge(1, 1, 2, 3, 0);
    type->addEdge(2, 2, 3, 4, 0);
    type->addEdge(3, 3, 0, 1, 0);
    type->addEdge(4, 0, 4, 1, 2);
    type->addEdge(5, 1, 4, 2, 3);
    type->addEdge(6, 2, 4, 3, 4);
    type->addEdge(7, 3, 4, 4, 1);
  }

  // Pentaedron6
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Pentaedron6] = type;

    type->setInfos(this, IT_Pentaedron6, "Pentaedron6", Dimension::Dim3, 6, 9, 5);

    type->addFaceTriangle(0, 0, 2, 1);
    type->addFaceQuad(1, 0, 3, 5, 2);
    type->addFaceQuad(2, 0, 1, 4, 3);
    type->addFaceTriangle(3, 3, 4, 5);
    type->addFaceQuad(4, 1, 2, 5, 4);

    type->addEdge(0, 0, 1, 2, 0);
    type->addEdge(1, 1, 2, 4, 0);
    type->addEdge(2, 2, 0, 1, 0);
    type->addEdge(3, 0, 3, 1, 2);
    type->addEdge(4, 1, 4, 2, 4);
    type->addEdge(5, 2, 5, 4, 1);
    type->addEdge(6, 3, 4, 3, 2);
    type->addEdge(7, 4, 5, 3, 4);
    type->addEdge(8, 5, 3, 3, 1);
  }

  // Pentaedron15
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Pentaedron15] = type;

    type->setInfos(this, IT_Pentaedron15, "Pentaedron15", Dimension::Dim3, 15, 9, 5);
    type->setOrder(2, m_types[ITI_Pentaedron6]);

    type->addFaceTriangle6(0, 0, 2, 1, 6, 7, 8);
    type->addFaceQuad8(1, 0, 3, 5, 2, 12, 11, 14, 8);
    type->addFaceQuad8(2, 0, 1, 4, 3, 6, 13, 9, 3);
    type->addFaceTriangle6(3, 3, 4, 5, 9, 10, 11);
    type->addFaceQuad8(4, 1, 2, 5, 4, 7, 14, 10, 13);

    type->addEdge(0, 0, 1, 2, 0);
    type->addEdge(1, 1, 2, 4, 0);
    type->addEdge(2, 2, 0, 1, 0);
    type->addEdge(3, 0, 3, 1, 2);
    type->addEdge(4, 1, 4, 2, 4);
    type->addEdge(5, 2, 5, 4, 1);
    type->addEdge(6, 3, 4, 3, 2);
    type->addEdge(7, 4, 5, 3, 4);
    type->addEdge(8, 5, 3, 3, 1);
  }

  // Tetraedron4
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Tetraedron4] = type;

    type->setInfos(this, IT_Tetraedron4, "Tetraedron4", Dimension::Dim3, 4, 6, 4);

    type->addFaceTriangle(0, 0, 2, 1);
    type->addFaceTriangle(1, 0, 3, 2);
    type->addFaceTriangle(2, 0, 1, 3);
    type->addFaceTriangle(3, 1, 2, 3);

    type->addEdge(0, 0, 1, 2, 0);
    type->addEdge(1, 1, 2, 3, 0);
    type->addEdge(2, 2, 0, 1, 0);
    type->addEdge(3, 0, 3, 1, 2);
    type->addEdge(4, 1, 3, 2, 3);
    type->addEdge(5, 2, 3, 3, 1);
  }

  // Tetraedron10
  {
    // For now, like Tetraedron4
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Tetraedron10] = type;

    type->setInfos(this, IT_Tetraedron10, "Tetraedron10", Dimension::Dim3, 10, 6, 4);
    type->setOrder(2, m_types[ITI_Tetraedron4]);

    type->addFaceTriangle6(0, 0, 2, 1, 6, 5, 4);
    type->addFaceTriangle6(1, 0, 3, 2, 7, 9, 6);
    type->addFaceTriangle6(2, 0, 1, 3, 4, 8, 7);
    type->addFaceTriangle6(3, 1, 2, 3, 5, 9, 8);

    type->addEdge(0, 0, 1, 2, 0);
    type->addEdge(1, 1, 2, 3, 0);
    type->addEdge(2, 2, 0, 1, 0);
    type->addEdge(3, 0, 3, 1, 2);
    type->addEdge(4, 1, 3, 2, 3);
    type->addEdge(5, 2, 3, 3, 1);
  }

  // Heptaedron10
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Heptaedron10] = type;

    type->setInfos(this, IT_Heptaedron10, "Heptaedron10", Dimension::Dim3, 10, 15, 7);

    type->addFacePentagon(0, 0, 4, 3, 2, 1);
    type->addFacePentagon(1, 5, 6, 7, 8, 9);
    type->addFaceQuad(2, 0, 1, 6, 5);
    type->addFaceQuad(3, 1, 2, 7, 6);
    type->addFaceQuad(4, 2, 3, 8, 7);
    type->addFaceQuad(5, 3, 4, 9, 8);
    type->addFaceQuad(6, 4, 0, 5, 9);

    type->addEdge(0, 0, 1, 2, 0);
    type->addEdge(1, 1, 2, 3, 0);
    type->addEdge(2, 2, 3, 4, 0);
    type->addEdge(3, 3, 4, 5, 0);
    type->addEdge(4, 4, 0, 6, 0);
    type->addEdge(5, 5, 6, 1, 2);
    type->addEdge(6, 6, 7, 1, 3);
    type->addEdge(7, 7, 8, 1, 4);
    type->addEdge(8, 8, 9, 1, 5);
    type->addEdge(9, 9, 5, 1, 6);
    type->addEdge(10, 0, 5, 6, 2);
    type->addEdge(11, 1, 6, 2, 3);
    type->addEdge(12, 2, 7, 3, 4);
    type->addEdge(13, 3, 8, 4, 5);
    type->addEdge(14, 4, 9, 5, 6);
  }

  // Octaedron12
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Octaedron12] = type;

    type->setInfos(this, IT_Octaedron12, "Octaedron12", Dimension::Dim3, 12, 18, 8);

    type->addFaceHexagon(0, 0, 5, 4, 3, 2, 1);
    type->addFaceHexagon(1, 6, 7, 8, 9, 10, 11);
    type->addFaceQuad(2, 0, 1, 7, 6);
    type->addFaceQuad(3, 1, 2, 8, 7);
    type->addFaceQuad(4, 2, 3, 9, 8);
    type->addFaceQuad(5, 3, 4, 10, 9);
    type->addFaceQuad(6, 4, 5, 11, 10);
    type->addFaceQuad(7, 5, 0, 6, 11);

    type->addEdge(0, 0, 1, 2, 0);
    type->addEdge(1, 1, 2, 3, 0);
    type->addEdge(2, 2, 3, 4, 0);
    type->addEdge(3, 3, 4, 5, 0);
    type->addEdge(4, 4, 5, 6, 0);
    type->addEdge(5, 5, 0, 7, 0);
    type->addEdge(6, 6, 7, 1, 2);
    type->addEdge(7, 7, 8, 1, 3);
    type->addEdge(8, 8, 9, 1, 4);
    type->addEdge(9, 9, 10, 1, 5);
    type->addEdge(10, 10, 11, 1, 6);
    type->addEdge(11, 11, 6, 1, 7);
    type->addEdge(12, 0, 6, 7, 2);
    type->addEdge(13, 1, 7, 2, 3);
    type->addEdge(14, 2, 8, 3, 4);
    type->addEdge(15, 3, 9, 4, 5);
    type->addEdge(16, 4, 10, 5, 6);
    type->addEdge(17, 5, 11, 6, 7);
  }

  // HemiHexa7
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_HemiHexa7] = type;

    type->setInfos(this, IT_HemiHexa7, "HemiHexa7", Dimension::Dim3, 7, 11, 6);

    type->addFaceTriangle(0, 0, 1, 2);
    type->addFaceQuad(1, 0, 2, 3, 4);
    type->addFaceQuad(2, 0, 5, 6, 1);
    type->addFaceTriangle(3, 0, 4, 5);
    type->addFaceQuad(4, 1, 6, 3, 2);
    type->addFaceQuad(5, 3, 6, 5, 4);

    type->addEdge(0, 0, 1, 0, 2);
    type->addEdge(1, 1, 2, 0, 4);
    type->addEdge(2, 2, 0, 0, 1);
    type->addEdge(3, 2, 3, 1, 4);
    type->addEdge(4, 3, 4, 1, 5);
    type->addEdge(5, 4, 5, 3, 5);
    type->addEdge(6, 5, 0, 3, 2);
    type->addEdge(7, 0, 4, 3, 1);
    type->addEdge(8, 5, 6, 2, 5);
    type->addEdge(9, 6, 1, 2, 4);
    type->addEdge(10, 3, 6, 5, 4);
  }

  // HemiHexa6
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_HemiHexa6] = type;

    type->setInfos(this, IT_HemiHexa6, "HemiHexa6", Dimension::Dim3, 6, 10, 6);

    type->addFaceTriangle(0, 0, 1, 2);
    type->addFaceQuad(1, 0, 2, 3, 4);
    type->addFaceQuad(2, 0, 5, 3, 1);
    type->addFaceTriangle(3, 0, 4, 5);
    type->addFaceTriangle(4, 1, 3, 2);
    type->addFaceTriangle(5, 3, 5, 4);

    type->addEdge(0, 0, 1, 0, 2);
    type->addEdge(1, 1, 2, 0, 4);
    type->addEdge(2, 2, 0, 0, 1);
    type->addEdge(3, 2, 3, 1, 4);
    type->addEdge(4, 3, 4, 1, 5);
    type->addEdge(5, 4, 5, 3, 5);
    type->addEdge(6, 5, 0, 3, 2);
    type->addEdge(7, 0, 4, 3, 1);
    type->addEdge(8, 5, 3, 2, 5);
    type->addEdge(9, 3, 1, 2, 4);
  }

  // HemiHexa5
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_HemiHexa5] = type;

    type->setInfos(this, IT_HemiHexa5, "HemiHexa5", Dimension::Dim3, 5, 7, 4);

    type->addFaceTriangle(0, 0, 1, 2);
    type->addFaceQuad(1, 0, 2, 3, 4);
    type->addFaceQuad(2, 0, 4, 3, 1);
    type->addFaceTriangle(3, 1, 3, 2);

    type->addEdge(0, 0, 1, 0, 2);
    type->addEdge(1, 1, 2, 0, 3);
    type->addEdge(2, 2, 0, 0, 1);
    type->addEdge(3, 2, 3, 1, 3);
    type->addEdge(4, 3, 1, 2, 3);
    type->addEdge(5, 3, 4, 1, 2);
    type->addEdge(6, 4, 0, 1, 2);
  }

  // AntiWedgeLeft6
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_AntiWedgeLeft6] = type;

    type->setInfos(this, IT_AntiWedgeLeft6, "AntiWedgeLeft6", Dimension::Dim3, 6, 10, 6);

    type->addFaceTriangle(0, 0, 2, 1);
    type->addFaceQuad(1, 0, 3, 5, 2);
    type->addFaceQuad(2, 0, 1, 4, 3);
    type->addFaceTriangle(3, 3, 4, 5);
    type->addFaceTriangle(4, 1, 2, 4);
    type->addFaceTriangle(5, 2, 5, 4);

    type->addEdge(0, 0, 1, 0, 2);
    type->addEdge(1, 1, 2, 4, 0);
    type->addEdge(2, 2, 0, 1, 0);
    type->addEdge(3, 0, 3, 1, 2);
    type->addEdge(4, 1, 4, 2, 4);
    type->addEdge(5, 2, 5, 5, 1);
    type->addEdge(6, 3, 4, 3, 2);
    type->addEdge(7, 4, 5, 3, 5);
    type->addEdge(8, 5, 3, 3, 1);
    type->addEdge(9, 2, 4, 4, 5);
  }

  // AntiWedgeRight6
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_AntiWedgeRight6] = type;

    type->setInfos(this, IT_AntiWedgeRight6, "AntiWedgeRight6", Dimension::Dim3, 6, 10, 6);

    type->addFaceTriangle(0, 0, 2, 1);
    type->addFaceQuad(1, 0, 3, 5, 2);
    type->addFaceQuad(2, 0, 1, 4, 3);
    type->addFaceTriangle(3, 3, 4, 5);
    type->addFaceTriangle(4, 1, 2, 5);
    type->addFaceTriangle(5, 1, 5, 4);

    type->addEdge(0, 0, 1, 0, 2);
    type->addEdge(1, 1, 2, 4, 0);
    type->addEdge(2, 2, 0, 1, 0);
    type->addEdge(3, 0, 3, 1, 2);
    type->addEdge(4, 1, 4, 2, 5);
    type->addEdge(5, 2, 5, 4, 1);
    type->addEdge(6, 3, 4, 3, 2);
    type->addEdge(7, 4, 5, 3, 5);
    type->addEdge(8, 5, 3, 3, 1);
    type->addEdge(9, 1, 5, 5, 4);
  }

  // DiTetra5
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_DiTetra5] = type;

    type->setInfos(this, IT_DiTetra5, "DiTetra5", Dimension::Dim3, 5, 9, 6);

    type->addFaceTriangle(0, 0, 1, 3);
    type->addFaceTriangle(1, 1, 2, 3);
    type->addFaceTriangle(2, 2, 0, 3);
    type->addFaceTriangle(3, 1, 0, 4);
    type->addFaceTriangle(4, 2, 1, 4);
    type->addFaceTriangle(5, 0, 2, 4);

    type->addEdge(0, 0, 1, 0, 3);
    type->addEdge(1, 1, 2, 1, 4);
    type->addEdge(2, 2, 0, 2, 5);
    type->addEdge(3, 0, 3, 2, 0);
    type->addEdge(4, 1, 3, 0, 1);
    type->addEdge(5, 2, 3, 1, 2);
    type->addEdge(6, 0, 4, 3, 5);
    type->addEdge(7, 1, 4, 4, 3);
    type->addEdge(8, 2, 4, 5, 4);
  }

  // DualNode
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_DualNode] = type;

    type->setInfos(this, IT_DualNode, "DualNode", 1, 0, 0);
  }
  // DualEdge
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_DualEdge] = type;

    type->setInfos(this, IT_DualEdge, "DualEdge", 1, 0, 0);
  }
  // DualFace
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_DualFace] = type;

    type->setInfos(this, IT_DualFace, "DualFace", 1, 0, 0);
  }
  // DualCell
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_DualCell] = type;

    type->setInfos(this, IT_DualCell, "DualCell", 1, 0, 0);
  }
  // DualParticle
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_DualParticle] = type;

    type->setInfos(this, IT_DualParticle, "DualParticle", 1, 0, 0);
  }
  // Link
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Link] = type;

    type->setInfos(this, IT_Link, "Link", 0, 0, 0);
  }

  // Enneedron14
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Enneedron14] = type;

    type->setInfos(this, IT_Enneedron14, "Enneedron14", Dimension::Dim3, 14, 21, 9);

    type->addFaceHeptagon(0, 0, 6, 5, 4, 3, 2, 1);
    type->addFaceHeptagon(1, 7, 8, 9, 10, 11, 12, 13);
    type->addFaceQuad(2, 0, 1, 8, 7);
    type->addFaceQuad(3, 1, 2, 9, 8);
    type->addFaceQuad(4, 2, 3, 10, 9);
    type->addFaceQuad(5, 3, 4, 11, 10);
    type->addFaceQuad(6, 4, 5, 12, 11);
    type->addFaceQuad(7, 5, 6, 13, 12);
    type->addFaceQuad(8, 6, 0, 7, 13);

    type->addEdge(0, 0, 1, 2, 0);
    type->addEdge(1, 1, 2, 3, 0);
    type->addEdge(2, 2, 3, 4, 0);
    type->addEdge(3, 3, 4, 5, 0);
    type->addEdge(4, 4, 5, 6, 0);
    type->addEdge(5, 5, 6, 7, 0);
    type->addEdge(6, 6, 0, 8, 0);
    type->addEdge(7, 7, 8, 1, 2);
    type->addEdge(8, 8, 9, 1, 3);
    type->addEdge(9, 9, 10, 1, 4);
    type->addEdge(10, 10, 11, 1, 5);
    type->addEdge(11, 11, 12, 1, 6);
    type->addEdge(12, 12, 13, 1, 7);
    type->addEdge(13, 13, 7, 1, 8);
    type->addEdge(14, 0, 7, 8, 2);
    type->addEdge(15, 1, 8, 1, 2);
    type->addEdge(16, 2, 9, 2, 3);
    type->addEdge(17, 3, 10, 3, 4);
    type->addEdge(18, 4, 11, 4, 5);
    type->addEdge(19, 5, 12, 5, 6);
    type->addEdge(20, 6, 13, 6, 7);
  }
  // Decaedron16
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Decaedron16] = type;

    type->setInfos(this, IT_Decaedron16, "Decaedron16", Dimension::Dim3, 16, 24, 10);

    type->addFaceOctogon(0, 0, 7, 6, 5, 4, 3, 2, 1);
    type->addFaceOctogon(1, 8, 9, 10, 11, 12, 13, 14, 15);
    type->addFaceQuad(2, 0, 1, 9, 8);
    type->addFaceQuad(3, 1, 2, 10, 9);
    type->addFaceQuad(4, 2, 3, 11, 10);
    type->addFaceQuad(5, 3, 4, 12, 11);
    type->addFaceQuad(6, 4, 5, 13, 12);
    type->addFaceQuad(7, 5, 6, 14, 13);
    type->addFaceQuad(8, 6, 7, 15, 14);
    type->addFaceQuad(9, 7, 0, 8, 15);

    type->addEdge(0, 0, 1, 2, 0);
    type->addEdge(1, 1, 2, 3, 0);
    type->addEdge(2, 2, 3, 4, 0);
    type->addEdge(3, 3, 4, 5, 0);
    type->addEdge(4, 4, 5, 6, 0);
    type->addEdge(5, 5, 6, 7, 0);
    type->addEdge(6, 6, 7, 8, 0);
    type->addEdge(7, 7, 0, 9, 0);
    type->addEdge(8, 8, 9, 1, 2);
    type->addEdge(9, 9, 10, 1, 3);
    type->addEdge(10, 10, 11, 1, 4);
    type->addEdge(11, 11, 12, 1, 5);
    type->addEdge(12, 12, 13, 1, 6);
    type->addEdge(13, 13, 14, 1, 7);
    type->addEdge(14, 14, 15, 1, 8);
    type->addEdge(15, 15, 8, 1, 9);
    type->addEdge(16, 0, 8, 9, 2);
    type->addEdge(17, 1, 9, 2, 3);
    type->addEdge(18, 2, 10, 3, 4);
    type->addEdge(19, 3, 11, 4, 5);
    type->addEdge(20, 4, 12, 5, 6);
    type->addEdge(21, 5, 13, 6, 7);
    type->addEdge(22, 6, 14, 7, 8);
    type->addEdge(23, 7, 15, 8, 9);
  }

  // Heptagon7
  {
    _addPolygonType(IT_Heptagon7, 7, "Heptagon7");
  }

  // Octogon8
  {
    _addPolygonType(IT_Octogon8, 8, "Octogon8");
  }

  // Cell3D_Line2
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Cell3D_Line2] = type;

    type->setInfos(this, IT_Cell3D_Line2, "Cell3D_Line2", Dimension::Dim1, 2, 0, 0);
  }

  // CellLine3 (order 2 cell for 1D meshes)
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_CellLine3] = type;

    type->setInfos(this, IT_CellLine3, "CellLine3", Dimension::Dim1, 3, 0, 2);
    type->setOrder(2, m_types[ITI_CellLine2]);

    type->addFaceVertex(0, 0);
    type->addFaceVertex(1, 1);
  }

  // CellLine4 (order 3 mesh for 1D meshes)
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_CellLine4] = type;

    type->setInfos(this, IT_CellLine4, "CellLine4", Dimension::Dim1, 4, 0, 2);
    type->setOrder(3, m_types[ITI_CellLine2]);

    type->addFaceVertex(0, 0);
    type->addFaceVertex(1, 1);
  }

  // Cell3D_Line3
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Cell3D_Line3] = type;

    type->setInfos(this, IT_Cell3D_Line3, "Cell3D_Line3", Dimension::Dim1, 3, 0, 0);
    type->setOrder(2, m_types[ITI_Cell3D_Line2]);
  }

  // Cell3D_Line4
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Cell3D_Line4] = type;

    type->setInfos(this, IT_Cell3D_Line4, "Cell3D_Line4", Dimension::Dim1, 4, 0, 0);
    type->setOrder(3, m_types[ITI_Cell3D_Line2]);
  }

  // Cell3D_Triangle3
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Cell3D_Triangle3] = type;
    Int32 nb_face = 3;
    Int32 nb_edge = 0;
    if (is_non_manifold)
      std::swap(nb_face, nb_edge);

    type->setInfos(this, IT_Cell3D_Triangle3, "Cell3D_Triangle3", Dimension::Dim2, 3, nb_edge, nb_face);

    if (is_non_manifold) {
      type->addEdge2D(0, 0, 1);
      type->addEdge2D(1, 1, 2);
      type->addEdge2D(2, 2, 0);
    }
    else {
      type->addFaceLine(0, 0, 1);
      type->addFaceLine(1, 1, 2);
      type->addFaceLine(2, 2, 0);
    }
  }

  // Cell3D_Triangle6
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Cell3D_Triangle6] = type;
    Int32 nb_face = 3;
    Int32 nb_edge = 0;
    if (is_non_manifold)
      std::swap(nb_face, nb_edge);

    type->setInfos(this, IT_Cell3D_Triangle6, "Cell3D_Triangle6", Dimension::Dim2, 6, nb_edge, nb_face);
    type->setOrder(2, m_types[ITI_Cell3D_Triangle3]);

    if (is_non_manifold) {
      type->addEdge2D(0, 0, 1);
      type->addEdge2D(1, 1, 2);
      type->addEdge2D(2, 2, 0);
    }
    else {
      type->addFaceLine3(0, 0, 1, 3);
      type->addFaceLine3(1, 1, 2, 4);
      type->addFaceLine3(2, 2, 0, 5);
    }
  }

  // Cell3D_Triangle10
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Cell3D_Triangle10] = type;
    Int32 nb_face = 3;
    Int32 nb_edge = 0;
    if (is_non_manifold)
      std::swap(nb_face, nb_edge);

    type->setInfos(this, IT_Cell3D_Triangle6, "Cell3D_Triangle10", Dimension::Dim2, 6, nb_edge, nb_face);
    type->setOrder(2, m_types[ITI_Cell3D_Triangle3]);

    if (is_non_manifold) {
      type->addEdge2D(0, 0, 1);
      type->addEdge2D(1, 1, 2);
      type->addEdge2D(2, 2, 0);
    }
    else {
      type->addFaceLine4(0, 0, 1, 3, 4);
      type->addFaceLine4(1, 1, 2, 5, 6);
      type->addFaceLine4(2, 2, 0, 7, 8);
    }
  }

  // Cell3D_Quad4
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Cell3D_Quad4] = type;
    Int32 nb_face = 4;
    Int32 nb_edge = 0;
    if (is_non_manifold)
      std::swap(nb_face, nb_edge);

    type->setInfos(this, IT_Cell3D_Quad4, "Cell3D_Quad4", Dimension::Dim2, 4, nb_edge, nb_face);
    if (is_non_manifold) {
      type->addEdge2D(0, 0, 1);
      type->addEdge2D(1, 1, 2);
      type->addEdge2D(2, 2, 3);
      type->addEdge2D(3, 3, 0);
    }
    else {
      type->addFaceLine(0, 0, 1);
      type->addFaceLine(1, 1, 2);
      type->addFaceLine(2, 2, 3);
      type->addFaceLine(3, 3, 0);
    }
  }

  // Cell3D_Quad8
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Cell3D_Quad8] = type;

    Int32 nb_face = 4;
    Int32 nb_edge = 0;
    if (is_non_manifold)
      std::swap(nb_face, nb_edge);

    type->setInfos(this, IT_Cell3D_Quad8, "Cell3D_Quad8", Dimension::Dim2, 8, nb_edge, nb_face);
    type->setOrder(2, m_types[ITI_Cell3D_Quad4]);

    if (is_non_manifold) {
      type->addEdge2D(0, 0, 1);
      type->addEdge2D(1, 1, 2);
      type->addEdge2D(2, 2, 3);
      type->addEdge2D(3, 3, 0);
    }
    else {
      type->addFaceLine3(0, 0, 1, 4);
      type->addFaceLine3(1, 1, 2, 5);
      type->addFaceLine3(2, 2, 3, 6);
      type->addFaceLine3(3, 3, 0, 7);
    }
  }

  // Cell3D_Quad9
  {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_Cell3D_Quad9] = type;

    Int32 nb_face = 4;
    Int32 nb_edge = 0;
    if (is_non_manifold)
      std::swap(nb_face, nb_edge);

    type->setInfos(this, IT_Cell3D_Quad9, "Cell3D_Quad9", Dimension::Dim2, 9, nb_edge, nb_face);
    type->setOrder(2, m_types[ITI_Cell3D_Quad4]);

    if (is_non_manifold) {
      type->addEdge2D(0, 0, 1);
      type->addEdge2D(1, 1, 2);
      type->addEdge2D(2, 2, 3);
      type->addEdge2D(3, 3, 0);
    }
    else {
      type->addFaceLine3(0, 0, 1, 4);
      type->addFaceLine3(1, 1, 2, 5);
      type->addFaceLine3(2, 2, 3, 6);
      type->addFaceLine3(3, 3, 0, 7);
    }
  }

  if (parallel_mng) {
    // Polygon & Polyhedron: generic item types
    String arcane_item_type_file = platform::getEnvironmentVariable("ARCANE_ITEM_TYPE_FILE");
    if (!arcane_item_type_file.null()) {
      // verify the existence of item type file. if doesn't exist return an exception
      _readTypes(parallel_mng, arcane_item_type_file);
    }
  }

  // Calculate face->edge relationships
  // This operation must be called at the end of the build phase
  for (Integer i = 0; i < m_types.size(); ++i) {
    ItemTypeInfoBuilder* type = static_cast<ItemTypeInfoBuilder*>(m_types[i]);
    if (!type)
      ARCANE_FATAL("ItemType '{0}' is not defined", type);
    type->computeFaceEdgeInfos();
  }
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

void ItemTypeMng::
buildPolygonTypes()
{
  if (m_has_polygon_type)
    return;
  m_has_polygon_type = true;

  // Adds generic polygon types for faces
  // They start at 9 nodes.
  const Int16 begin_nb_node = global_polygon_begin_nb_node;
  Int16 max_nb_node = 21;
  Int16 max_type = IT_GenericPolygon + max_nb_node - begin_nb_node;
  ItemTypeInfo* null_type = typeFromId(IT_NullType);
  if (m_types.size() <= max_type)
    // Fill empty types with the null entity type.
    m_types.resize(max_type, null_type);
  for (Int16 i = begin_nb_node; i < max_nb_node; ++i) {
    String name = String::format("Polygon{0}", i);
    _addPolygonType(IT_GenericPolygon + i - begin_nb_node, i, name);
  }

  // Adds generic polygon types for cells
  m_polygon_types_for_cells.resize(global_max_nb_node_for_polygon);
  for (Int16 nb_node = 0; nb_node < global_max_nb_node_for_polygon; ++nb_node) {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_polygon_types_for_cells[nb_node] = type;
    type->setInfos(this, ITI_GenericPolygon, "Polygon", ItemTypeInfoBuilder::Dimension::Dim2, nb_node, nb_node, nb_node);
    type->setIsValidForCell(true);

    for (Int32 j = 0; j < nb_node; ++j)
      type->addFaceLine(j, j, (j + 1) % nb_node);

    for (Integer j = 0; j < nb_node; ++j) {
      Int32 previous_node = (j - 1) % nb_node;
      Int32 next_node = (j + 1) % nb_node;
      type->addEdge(j, j, next_node, previous_node, next_node);
    }
  }

  // Build the type for generic polygon
  {
    ItemTypeInfo* null_type = m_types[IT_NullType];
    if (m_types.size() <= IT_GenericPolygon)
      m_types.resize(IT_GenericPolygon + 1, null_type);
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_GenericPolygon] = type;
    type->setInfos(this, ITI_GenericPolygon, "Polygon", ItemTypeInfoBuilder::Dimension::Dim2, 0, 0, 0);
    //type->setInfos(this, IT_GenericPolyhedron, "Polyhedron", ItemTypeInfoBuilder::Dimension::Dim3, 0, 0, 0);
  }

  // Build the type for generic polyhedra.
  // This is a type with id 'IT_GenericPolyhedron' and with no nodes, edges and faces.
  // The real temporary type can be built using _fillTemporaryTypeForPolyhedron().
  {
    ItemTypeInfo* null_type = m_types[IT_NullType];
    if (m_types.size() <= IT_GenericPolyhedron)
      m_types.resize(IT_GenericPolyhedron + 1, null_type);
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    m_types[IT_GenericPolyhedron] = type;
    type->setInfos(this, IT_GenericPolyhedron, "Polyhedron", ItemTypeInfoBuilder::Dimension::Dim3, 0, 0, 0);
  }
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

ItemTypeInfo* ItemTypeMng::
_getPolygonTypeInfoForCell(Int16 nb_node) const
{
  if (nb_node < 0 || nb_node >= global_max_nb_node_for_polygon)
    ARCANE_FATAL("Invalid number of node ('{0}') for polygon. Valid range is 0 to {1}.", global_max_nb_node_for_polygon);
  return m_polygon_types_for_cells[nb_node];
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/
/*!
 * \brief Adds a generic polygon type
 *
 * Adds a degree 1 polygon type with \a nb_node nodes.
 * The type will have index \a type_id and name \a type_name.
 */
void ItemTypeMng::
_addPolygonType(Int16 type_id, Int32 nb_node, const String& type_name)
{
  ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
  m_types[type_id] = type;
  type->setInfos(this, type_id, type_name, ItemTypeInfoBuilder::Dimension::Dim2, nb_node, nb_node, nb_node);

  for (Int32 j = 0; j < nb_node; ++j)
    type->addFaceLine(j, j, (j + 1) % nb_node);

  for (Integer j = 0; j < nb_node; ++j) {
    Int32 previous_node = (j - 1) % nb_node;
    Int32 next_node = (j + 1) % nb_node;
    type->addEdge(j, j, next_node, previous_node, next_node);
  }
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

void ItemTypeMng::
printTypes(std::ostream& ostr)
{
  ARCANE_ASSERT((m_initialized), ("Cannot use not built ItemTypeMng"));
  Integer nb_type = m_types.size();
  ostr << "** Number of types " << nb_type << '\n';
  for (Integer i = 0; i < nb_type; ++i) {
    ItemTypeInfo* type = m_types[i];
    ostr << " - Type " << type->typeId()
         << " Name: " << type->typeName()
         << " Nodes: " << type->nbLocalNode()
         << " Faces " << type->nbLocalFace() << '\n';
    for (Integer z = 0, sz = type->nbLocalFace(); z < sz; ++z) {
      ItemTypeInfo::LocalFace lf = type->localFace(z);
      ostr << " - - Face " << z << ":";
      for (Integer zk = 0, szk = lf.nbNode(); zk < szk; ++zk) {
        ostr << " " << lf.node(zk);
      }
      ostr << "\n";
    }
    ostr << "\n";
  }
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/
/*!
 * \brief Reading a Voronoi type file.
 *
 *  A Voronoi cell is a polytope whose number of faces and nodes
 *  varies from one cell to another. Here, the type of each cell is read from
 *  a type file associated with a given input mesh.
 *  This file is passed via the environment variable: ARCANE_ITEM_TYPE_FILE
 *  Ex: setenv ARCANE_ITEM_TYPE_FILE PATH_TO_FILE/item_file
 *  The file format is as follows:
 *
 *  nb_type
 *  type_id nb_faces nb_edges
 *  nb_node_face0 node0_face0 ... nodeN_face1
 *  .                 .               .
 *  .                 .               .
 *  .                 .               .
 *  nb_node_faceN node0_faceN ... nodeN_faceN
 *
 *  node0_edge0 node1_edge1 lefFace_edge0 rightFace_edge0
 *  .
 *  .
 *  .
 *  node0_edgeN node1_edge1 lefFace_edgeN rightFace_edgeN
 */
void ItemTypeMng::
_readTypes(IParallelSuperMng* pm, const String& filename)
{
  m_trace->info() << "Reading additional item types from file '" << filename << "'";

  UniqueArray<Byte> bytes;
  Integer size = 0;

  // Parallel reading
  if (pm->commRank() == 0) {
    long unsigned int file_length = platform::getFileLength(filename);
    if (file_length == 0)
      throw IOException(A_FUNCINFO, "ARCANE_ITEM_TYPE_FILE is an empty file");
    std::ifstream ifile;
    ifile.open(filename.localstr(), std::ios::binary);
    if (ifile.fail())
      throw IOException(A_FUNCINFO, "Cannot open ARCANE_ITEM_TYPE_FILE item type file");
    bytes.resize(arcaneCheckArraySize(file_length + 1));
    ifile.read((char*)bytes.data(), file_length);
    bytes[(Integer)file_length] = '\0';
    if (ifile.bad())
      throw IOException(A_FUNCINFO, "Cannot read ARCANE_ITEM_TYPE_FILE item type file");
    size = bytes.size();
  }
  {
    IntegerArrayView bs(1, &size);
    pm->broadcast(bs, 0);
  }
  bytes.resize(size);
  if (size != 0) {
    pm->broadcast(bytes, 0);
  }
  else { // CC: add ending '\0'
    bytes.resize(1);
    bytes[0] = '\0';
  }

  // Already built polygons (size => identifier)
  typedef std::map<Integer, Integer> PolygonMapper;
  PolygonMapper built_polygons;
  built_polygons[3] = IT_Triangle3;
  built_polygons[4] = IT_Quad4;
  built_polygons[5] = IT_Pentagon5;
  built_polygons[6] = IT_Hexagon6;
  typedef std::set<Integer> KnownTypes;
  KnownTypes known_types;
  for (Integer i_type = 0; i_type < ItemTypeMng::nbBuiltInItemType(); ++i_type)
    known_types.insert(i_type);

  if (ItemTypeMng::nbBuiltInItemType() != m_types.size())
    ARCANE_FATAL("Invalid initialization of built-in item types");

  // Analyze the type file
  std::istringstream ifile((char*)bytes.unguardedBasePointer(), std::istringstream::in);
  Integer nb_type = 0;
  ifile >> nb_type;

  m_types.resize(ItemTypeMng::nbBuiltInItemType() + nb_type);
  Int16 typeId = -1, nbN = 0, nbE = 0, nbF = 0;
  for (Integer i = 0; i < nb_type; ++i) {
    ItemTypeInfoBuilder* type = m_types_buffer->allocOne();
    ifile >> typeId >> nbF >> nbE;
    if (typeId >= nb_type || typeId < 0)
      ARCANE_THROW(IOException, "Polyhedron reader cannot allow typeId {0}", typeId);
    typeId += ItemTypeMng::nbBuiltInItemType(); // index translation
    if (known_types.find(typeId) != known_types.end())
      ARCANE_FATAL("Already existing typeId {0}", typeId);
    known_types.insert(typeId);
    if (nbE == nbF) // 2d case nbN == nbE == nbF
    {
      nbN = nbE;
    }
    else
      nbN = nbE - nbF + 2; // Calculation of the number of nodes nbN from nbE and nbF (Euler's formula)

    type->setInfos(this, typeId, String::format("Polyhedron{0}_{1}-{2}-{3}", typeId, nbN, nbE, nbF), nbN, nbE, nbF);
    m_trace->debug(Trace::High) << "Adding " << type->typeName() << " type #"
                                << typeId - ItemTypeMng::nbBuiltInItemType() << " with " << nbN << " nodes, "
                                << nbE << " edges, " << nbF << " faces.";
    m_types[typeId] = type;
    for (Integer iface = 0; iface < nbF; ++iface) {
      ifile >> nbN;
      UniqueArray<Integer> nodeFace(nbN);
      for (Integer inodeFace = 0; inodeFace < nbN; ++inodeFace) {
        ifile >> nodeFace[inodeFace];
      }
      PolygonMapper::const_iterator finder = built_polygons.find(nbN);
      Int16 face_type = IT_NullType;
      if (finder != built_polygons.end()) {
        face_type = finder->second;
        m_trace->debug(Trace::High) << "\tAdding already existing face type " << face_type
                                    << " for face " << iface << " with " << nbN << " nodes";
      }
      else {
        ItemTypeInfoBuilder* type2 = m_types_buffer->allocOne();

        face_type = m_types.size();
        m_types.add(type2);
        built_polygons[nbN] = face_type;

        type2->setInfos(this, face_type, String::format("Polygon{0}", nbN), nbN, nbN, nbN);
        for (Integer j = 0; j < nbN; ++j)
          type2->addFaceLine(j, j, (j + 1) % nbN);

        for (Integer j = 0; j < nbN; ++j)
          type2->addEdge(j, j, (j + 1) % nbN, (j - 1 + nbN) % nbN, (j + 1) % nbN);
        m_trace->debug(Trace::High) << "\tAdding new face type " << face_type
                                    << " for face " << iface << " with " << nbN << " nodes";
      }
      type->addFaceGeneric(iface, face_type, nodeFace);
    }
    Integer node0, node1, leftFace, rightFace;
    for (Integer iedge = 0; iedge < nbE; ++iedge) {
      ifile >> node0 >> node1 >> leftFace >> rightFace;
      type->addEdge(iedge, node0, node1, leftFace, rightFace);
    }
  }

  m_trace->debug(Trace::High) << "Total number of types : " << m_types.size();
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

Integer ItemTypeMng::
nbBasicItemType()
{
  return _singleton()->types().size();
}

Integer ItemTypeMng::
nbBuiltInItemType()
{
  return m_nb_builtin_item_type;
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

//! AMR
Int32 ItemTypeMng::
nbHChildrenByItemType(Integer type)
{
  switch (type) {
  case IT_Line2:
    return 2;
  case IT_Triangle3:
    return 4;
  case IT_Quad4:
    return 4;
  case IT_Pentagon5:
    return 4;
  case IT_Hexagon6:
    return 4;
  case IT_Tetraedron4:
    return 8;
  case IT_Pyramid5:
    return 0;
  case IT_Pentaedron6:
    return 8;
  case IT_Hexaedron8:
    return 8;
  case IT_Heptaedron10:
  case IT_Octaedron12:
  case IT_HemiHexa7:
  case IT_HemiHexa6:
  case IT_HemiHexa5:
  case IT_AntiWedgeLeft6:
  case IT_AntiWedgeRight6:
  case IT_DiTetra5:
    return 0;
  default:
    ARCANE_FATAL("Not supported Item Type '{0}'", type);
  }
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

ItemTypeMng* ItemTypeMng::singleton_instance = 0;

ItemTypeMng* ItemTypeMng::
_singleton()
{
  if (!singleton_instance)
    singleton_instance = new ItemTypeMng();
  return singleton_instance;
}

void ItemTypeMng::
_destroySingleton()
{
  //GG: It crashes on Windows. Check why.
#ifndef ARCANE_OS_WIN32
  delete singleton_instance;
#endif
  singleton_instance = nullptr;
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

ConstArrayView<ItemTypeInfo*> ItemTypeMng::
types() const
{
  ARCANE_ASSERT((m_initialized), ("Cannot use not built ItemTypeMng"));
  return m_types;
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

ItemTypeInfo* ItemTypeMng::
typeFromId(Integer id) const
{
  ARCANE_ASSERT((m_initialized), ("Cannot use not built ItemTypeMng"));
  return m_types[id];
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

ItemTypeInfo* ItemTypeMng::
typeFromId(ItemTypeId id) const
{
  ARCANE_ASSERT((m_initialized), ("Cannot use not built ItemTypeMng"));
  return m_types[id.typeId()];
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

String ItemTypeMng::
typeName(Integer id) const
{
  return typeFromId(id)->typeName();
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

String ItemTypeMng::
typeName(ItemTypeId id) const
{
  return typeFromId(id)->typeName();
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

// Copy of the obsolete function Item::typeName().
// TODO: see why there is a test on nBasicItemType().
String ItemTypeMng::
_legacyTypeName(Integer t)
{
  if (t >= 0 && t < nbBasicItemType())
    return _singleton()->typeFromId(t)->typeName();
  return "InvalidType";
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

bool ItemTypeMng::
hasGeneralCells(IMesh* mesh) const
{
  auto has_general_cells = false;
  if (m_mesh_with_general_cells.find(mesh) != m_mesh_with_general_cells.end()) {
    has_general_cells = true;
  }
  return has_general_cells;
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

void ItemTypeMng::
setMeshWithGeneralCells(IMesh* mesh) noexcept
{
  ARCANE_ASSERT(mesh, ("Trying to indicate a null mesh contains general cells."));
  m_mesh_with_general_cells.insert(mesh);
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

ItemTypeInfo* ItemTypeMng::
getPolygonTypeInfo(Int16 nb_node) const
{
  ItemTypeId polygon_type;
  if (nb_node == 3)
    polygon_type = ITI_Triangle3;
  else if (nb_node == 4)
    polygon_type = ITI_Quad4;
  else if (nb_node == 5)
    polygon_type = ITI_Pentagon5;
  else if (nb_node == 6)
    polygon_type = ITI_Hexagon6;
  else if (nb_node == 7)
    polygon_type = ITI_Heptagon7;
  else if (nb_node == 8)
    polygon_type = ITI_Octogon8;
  else if (nb_node > 8 && nb_node < 20) {
    if (!m_has_polygon_type)
      ARCANE_THROW(NotSupportedException, "extended polygon requested (nb_node={0}) but ItemTypeMng::buildPolygonTypes() has not been called", nb_node);
    polygon_type = ItemTypeId(ITI_GenericPolygon.typeId() + nb_node - 9);
  }
  else
    ARCANE_THROW(NotSupportedException, "polygon with nb_node={0} (3<=nb_node<=20)", nb_node);
  return m_types[polygon_type];
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/
/*!
 * \brief Fill a type to create a custom temporary type for generic Polyhedron.
 *
 * Fill \a type with information for a polyhedron.
 * \a ids_buffer will be used to store connectivities informations.
 * It must remain valid until the type is no longer used.
 *
 * \param nb_node number of nodes of the polyhedron.
 * \pram faces_nb_node number of nodes of each face.
 * \param faces_nodes list of nodes of the faces. The elements
 * from `0` to `faces_nb_node[0]-1` are the node index of the first face,
 * the elements from `faces_nb_nodes[0]` to `face_nb_nodes[0]+faces_nb_node[1]-1`
 * are the nodes index of the second face and so on.
 */
void ItemTypeMng::
_fillTemporaryTypeForPolyhedron(ItemTypeInfoBuilder* type, Array<Int32>* ids_buffer, Int16 nb_node,
                                ConstArrayView<Int16> faces_nb_nodes,
                                ConstArrayView<Int16> faces_nodes)
{
  Int32 nb_face = faces_nb_nodes.size();
  // TODO: need compute number of edges.
  type->_setInfos(ids_buffer, ITI_GenericPolyhedron, "Polyhedron", ItemTypeInfoBuilder::Dimension::Dim3, nb_node, 0, nb_face);
  type->setIsValidForCell(true);
  Int32 index_in_face_node = 0;
  for (Int32 i = 0; i < nb_face; ++i) {
    Int16 nb_node_in_face = faces_nb_nodes[i];
    ConstArrayView<Int16> nodes = faces_nodes.subConstView(index_in_face_node, nb_node_in_face);
    ItemTypeInfo* poly_face_type = getPolygonTypeInfo(nb_node_in_face);
    type->addFaceGeneric(i, poly_face_type->itemTypeId(), nodes);
    index_in_face_node += nb_node_in_face;
  }
  //type->computeFaceEdgeInfos();
}

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // End namespace Arcane

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/
