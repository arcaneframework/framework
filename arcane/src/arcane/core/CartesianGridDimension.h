// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* CartesianMeshDimension.h                                    (C) 2000-2026 */
/*                                                                           */
/* Information about the dimensions of a Cartesian grid.                     */
/*---------------------------------------------------------------------------*/
#ifndef ARCANE_CORE_CARTESIANGRIDDIMENSION_H
#define ARCANE_CORE_CARTESIANGRIDDIMENSION_H
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include "arcane/utils/Vector3.h"
#include "arcane/utils/Vector2.h"

#include "arcane/core/ArcaneTypes.h"

#include <array>

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

namespace Arcane
{

// Temporary for friend classes
namespace mesh
{
  class DynamicMeshCartesian2DBuilder;
  class DynamicMeshCartesian3DBuilder;
  class CartesianFaceUniqueIdBuilder;
} // namespace mesh

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

/*!
 * \brief Information about the dimensions of a Cartesian grid.
 *
 * This class allows obtaining, based on the number of cells in
 * each direction, the various information about the dimensions
 * of the mesh.
 */
class ARCANE_CORE_EXPORT CartesianGridDimension
{
  friend mesh::DynamicMeshCartesian2DBuilder;
  friend mesh::DynamicMeshCartesian3DBuilder;
  friend mesh::CartesianFaceUniqueIdBuilder;
  friend class CartesianMeshUniqueIdRenumbering;
  friend class CartesianMeshCoarsening;
  friend class CartesianMeshCoarsening2;

 public:

  /*!
   * \brief Class for calculating the uniqueId() of a node in 2D based on
   * its position in the grid.
   */
  class NodeUniqueIdComputer2D
  {
    friend CartesianGridDimension;

   private:

    NodeUniqueIdComputer2D(Int64 base_offset, Int64 nb_node_x)
    : m_base_offset(base_offset)
    , m_nb_node_x(nb_node_x)
    {}

   public:

    Int64 compute(Int64 x, Int64 y)
    {
      return m_base_offset + x + y * m_nb_node_x;
    }

    std::array<Int64, 4> computeForCell(Int64 x, Int64 y)
    {
      std::array<Int64, 4> node_uids;
      node_uids[0] = compute(x + 0, y + 0);
      node_uids[1] = compute(x + 1, y + 0);
      node_uids[2] = compute(x + 1, y + 1);
      node_uids[3] = compute(x + 0, y + 1);
      return node_uids;
    }

   private:

    Int64 m_base_offset;
    Int64 m_nb_node_x;
  };

  /*!
   * \brief Class for calculating the uniqueId() of a cell in 2D based on
   * its position in the grid.
   */
  class CellUniqueIdComputer2D
  {
    friend CartesianGridDimension;
    friend mesh::CartesianFaceUniqueIdBuilder;
    friend class CartesianMeshUniqueIdRenumbering;

   private:

    CellUniqueIdComputer2D(Int64 base_offset, Int64 all_nb_cell_x)
    : m_base_offset(base_offset)
    , m_all_nb_cell_x(all_nb_cell_x)
    {}

   public:

    Int64 compute(Int64 x, Int64 y)
    {
      return m_base_offset + x + y * m_all_nb_cell_x;
    }
    Int64x3 compute(Int64 unique_id)
    {
      Int64 uid = unique_id - m_base_offset;
      const Int64 y = uid / m_all_nb_cell_x;
      const Int64 x = uid % m_all_nb_cell_x;
      return Int64x3(x, y, 0);
    }

   private:

    Int64 m_base_offset;
    Int64 m_all_nb_cell_x;
  };

  /*!
   * \brief Class for calculating the uniqueId() of a face in 2D based on
   * its position in the grid.
   */
  class FaceUniqueIdComputer2D
  {
    friend CartesianGridDimension;

   private:

    FaceUniqueIdComputer2D(Int64 base_offset, Int64 nb_cell_x, Int64 nb_face_x, Int64 nb_face_dir_x)
    : m_base_offset(base_offset)
    , m_nb_cell_x(nb_cell_x)
    , m_nb_face_x(nb_face_x)
    , m_nb_face_dir_x(nb_face_dir_x)
    {}

   public:

    //! Calculates the uniqueIds() of the 4 faces of the topological coordinate cell (x,y)
    std::array<Int64, 4> computeForCell(Int64 x, Int64 y)
    {
      std::array<Int64, 4> face_uids;

      // Faces according to Y
      face_uids[0] = m_base_offset + (x + 0) + ((y + 0) * m_nb_cell_x) + m_nb_face_dir_x;
      face_uids[2] = m_base_offset + (x + 0) + ((y + 1) * m_nb_cell_x) + m_nb_face_dir_x;

      // Faces according to X
      face_uids[1] = m_base_offset + (x + 1) + (y + 0) * m_nb_face_x;
      face_uids[3] = m_base_offset + (x + 0) + (y + 0) * m_nb_face_x;

      return face_uids;
    }

   private:

    Int64 m_base_offset;
    Int64 m_nb_cell_x;
    Int64 m_nb_face_x;
    Int64 m_nb_face_dir_x;
  };

  /*!
   * \brief Class for calculating the uniqueId() of a node in 3D based on
   * its position in the grid.
   */
  class NodeUniqueIdComputer3D
  {
    friend CartesianGridDimension;

   private:

    NodeUniqueIdComputer3D(Int64 base_offset, Int64 nb_node_x, Int64 nb_node_xy)
    : m_base_offset(base_offset)
    , m_nb_node_x(nb_node_x)
    , m_nb_node_xy(nb_node_xy)
    {}

   public:

    Int64 compute(Int64 x, Int64 y, Int64 z)
    {
      return m_base_offset + x + y * m_nb_node_x + z * m_nb_node_xy;
    }

    std::array<Int64, 8> computeForCell(Int64 x, Int64 y, Int64 z)
    {
      std::array<Int64, 8> node_uids;
      node_uids[0] = compute(x + 0, y + 0, z + 0);
      node_uids[1] = compute(x + 1, y + 0, z + 0);
      node_uids[2] = compute(x + 1, y + 1, z + 0);
      node_uids[3] = compute(x + 0, y + 1, z + 0);
      node_uids[4] = compute(x + 0, y + 0, z + 1);
      node_uids[5] = compute(x + 1, y + 0, z + 1);
      node_uids[6] = compute(x + 1, y + 1, z + 1);
      node_uids[7] = compute(x + 0, y + 1, z + 1);
      return node_uids;
    }

   private:

    Int64 m_base_offset;
    Int64 m_nb_node_x;
    Int64 m_nb_node_xy;
  };

  /*!
   * \brief Class for calculating the uniqueId() of a cell in 3D based on
   * its position in the grid.
   */
  class CellUniqueIdComputer3D
  {
    friend CartesianGridDimension;
    friend mesh::CartesianFaceUniqueIdBuilder;

   private:

    CellUniqueIdComputer3D(Int64 base_offset, Int64 all_nb_cell_x, Int64 all_nb_cell_xy)
    : m_base_offset(base_offset)
    , m_all_nb_cell_x(all_nb_cell_x)
    , m_all_nb_cell_xy(all_nb_cell_xy)
    {}

   public:

    //! Calculates the uniqueId() based on coordinates
    Int64 compute(Int64 x, Int64 y, Int64 z)
    {
      return m_base_offset + x + y * m_all_nb_cell_x + z * m_all_nb_cell_xy;
    }
    //! Calculates the coordinates based on the uniqueId().
    Int64x3 compute(Int64 unique_id)
    {
      Int64 uid = unique_id - m_base_offset;
      Int64 z = uid / m_all_nb_cell_xy;
      Int64 v = uid - (z * m_all_nb_cell_xy);
      Int64 y = v / m_all_nb_cell_x;
      Int64 x = v % m_all_nb_cell_x;
      return Int64x3(x, y, z);
    }

   private:

    Int64 m_base_offset;
    Int64 m_all_nb_cell_x;
    Int64 m_all_nb_cell_xy;
  };

  /*!
   * \brief Class for calculating the uniqueId() of a face in 2D based on
   * its position in the grid.
   */
  class FaceUniqueIdComputer3D
  {
    friend CartesianGridDimension;

   private:

    FaceUniqueIdComputer3D(Int64 base_offset, Int64 nb_cell_x, Int64 nb_face_x, Int64x3 nb_face_dir,
                           Int64 total_nb_face_xy, Int64 total_nb_face_x)
    : m_base_offset(base_offset)
    , m_nb_cell_x(nb_cell_x)
    , m_nb_face_x(nb_face_x)
    , m_nb_face_dir(nb_face_dir)
    , m_total_nb_face_xy(total_nb_face_xy)
    , m_total_nb_face_x(total_nb_face_x)
    {}

   public:

    //! Calculates the uniqueIds() of the 6 faces of the topological coordinate cell (x,y,z)
    std::array<Int64, 6> computeForCell(Int64 x, Int64 y, Int64 z)
    {
      std::array<Int64, 6> face_uids;

      // Faces according to Z
      face_uids[0] = (x + 0) + ((y + 0) * m_nb_cell_x) + ((z + 0) * m_nb_face_dir.z) + m_total_nb_face_xy;
      face_uids[3] = (x + 0) + ((y + 0) * m_nb_cell_x) + ((z + 1) * m_nb_face_dir.z) + m_total_nb_face_xy;

      // Faces according to X
      face_uids[1] = (x + 0) + ((y + 0) * m_nb_face_x) + ((z + 0) * m_nb_face_dir.x);
      face_uids[4] = (x + 1) + ((y + 0) * m_nb_face_x) + ((z + 0) * m_nb_face_dir.x);

      // Faces according to Y
      face_uids[2] = (x + 0) + ((y + 0) * m_nb_cell_x) + ((z + 0) * m_nb_face_dir.y) + m_total_nb_face_x;
      face_uids[5] = (x + 0) + ((y + 1) * m_nb_cell_x) + ((z + 0) * m_nb_face_dir.y) + m_total_nb_face_x;

      for (Int32 i = 0; i < 6; ++i)
        face_uids[i] += m_base_offset;

      return face_uids;
    }

   private:

    Int64 m_base_offset;
    Int64 m_nb_cell_x;
    Int64 m_nb_face_x;
    Int64x3 m_nb_face_dir;
    Int64 m_total_nb_face_xy;
    Int64 m_total_nb_face_x;
  };

 public:

  CartesianGridDimension() = default;
  //! Constructs a 2D grid of dimension (nb_cell_x,nb_cell_y)
  CartesianGridDimension(Int64 nb_cell_x, Int64 nb_cell_y);
  //! Constructs a 3D grid of dimension (nb_cell_x,nb_cell_y,nb_cell_z)
  CartesianGridDimension(Int64 nb_cell_x, Int64 nb_cell_y, Int64 nb_cell_z);
  //! Constructs a 2D grid of dimension \a dims
  explicit CartesianGridDimension(const Int64x2& dims);
  //! Constructs a 3D grid of dimension \a dims
  explicit CartesianGridDimension(const Int64x3& dims);
  //! Constructs a 2D grid of dimension \a dims
  explicit CartesianGridDimension(const Int32x2& dims);
  //! Constructs a 3D grid of dimension \a dims
  explicit CartesianGridDimension(const Int32x3& dims);

 public:

  //! Number of cells in each direction
  constexpr Int64x3 nbCell() const { return m_nb_cell; }

  //! Number of nodes in each direction
  constexpr Int64x3 nbNode() const { return m_nb_node; }

  //! Number of faces in each direction
  constexpr Int64x3 nbFace() const { return m_nb_face; }

  //! Total number of faces parallel to a given direction
  constexpr Int64x3 nbFaceParallelToDirection() const { return m_nb_face_oriented; }

  //! Total number of cells
  constexpr Int64 totalNbCell() const { return m_total_nb_cell; }

 public:

  //! Instance to calculate the uniqueIds() of nodes for this grid
  NodeUniqueIdComputer2D getNodeComputer2D(Int64 offset) const
  {
    return { offset, m_nb_node.x };
  }
  //! Instance to calculate the uniqueIds() of nodes for this grid
  NodeUniqueIdComputer3D getNodeComputer3D(Int64 offset) const
  {
    return { offset, m_nb_node.x, m_nb_node.x * m_nb_node.y };
  }
  //! Instance to calculate the uniqueIds() of cells for this grid
  CellUniqueIdComputer2D getCellComputer2D(Int64 offset) const
  {
    return { offset, m_nb_cell.x };
  }
  //! Instance to calculate the uniqueIds() of cells for this grid
  CellUniqueIdComputer3D getCellComputer3D(Int64 offset) const
  {
    return { offset, m_nb_cell.x, m_nb_cell.x * m_nb_cell.y };
  }
  //! Instance to calculate the uniqueIds() of faces for this grid
  FaceUniqueIdComputer2D getFaceComputer2D(Int64 offset) const
  {
    Int64x3 nb_face_dir = nbFaceParallelToDirection();
    return { offset, m_nb_cell.x, m_nb_face.x, nb_face_dir.x };
  }
  //! Instance to calculate the uniqueIds() of faces for this grid
  FaceUniqueIdComputer3D getFaceComputer3D(Int64 offset) const
  {
    Int64x3 nb_face_dir = nbFaceParallelToDirection();
    Int64 total_nb_face_xy = (nb_face_dir.x + nb_face_dir.y) * m_nb_cell.z;
    Int64 total_nb_face_x = (nb_face_dir.x * m_nb_cell.z);
    return { offset, m_nb_cell.x, m_nb_face.x, nb_face_dir, total_nb_face_xy, total_nb_face_x };
  }

 private:

  //! Number of cells in each direction
  Int64x3 m_nb_cell;
  //! Number of nodes in each direction
  Int64x3 m_nb_node;
  //! Number of faces in each direction
  Int64x3 m_nb_face;
  //! Total number of faces in a given orientation
  Int64x3 m_nb_face_oriented;

  Int64 m_nb_cell_xy = 0;
  Int64 m_total_nb_cell = 0;

 private:

  void _init();
};

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

} // namespace Arcane

/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#endif
