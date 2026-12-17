// -*- tab-width: 2; indent-tabs-mode: nil; coding: utf-8-with-signature -*-
//-----------------------------------------------------------------------------
// Copyright 2000-2026 CEA (www.cea.fr) IFPEN (www.ifpenergiesnouvelles.com)
// See the top-level COPYRIGHT file for details.
// SPDX-License-Identifier: Apache-2.0
//-----------------------------------------------------------------------------
/*---------------------------------------------------------------------------*/
/* MeshSchedule.cpp                                            (C) 2000-2026 */
/*                                                                           */
/* Asynchronous Mesh structure based on Neo kernel                           */
/*---------------------------------------------------------------------------*/
/*---------------------------------------------------------------------------*/

#include <stdexcept>
#include <numeric>

#include "Mesh.h"
#include "Neo.h"
#include "MeshKernel.h"

/*-----------------------------------------------------------------------------*/
/*-----------------------------------------------------------------------------*/

void Neo::Mesh::_filterNullItems(std::vector<Neo::utils::Int32>& connected_item_lids, std::vector<int>& nb_connected_item_per_item) {
  auto index = 0;
  bool has_null_item = false;
  for (auto& nb_item : nb_connected_item_per_item) {
    auto nb_item_copy = nb_item;
    for (auto i = 0 ; i < nb_item_copy ; ++i){
      if (connected_item_lids[index] == Neo::utils::NULL_ITEM_LID) {
        --nb_item;
        has_null_item = true;
      }
      ++index;
    }
  }
  if (!has_null_item) return;
  std::vector<Neo::utils::Int32> non_null_connected_items;
  non_null_connected_items.reserve(connected_item_lids.size());
  std::copy_if(connected_item_lids.begin(),connected_item_lids.end(),
      std::back_inserter(non_null_connected_items),
      [](int value){return value != Neo::utils::NULL_ITEM_LID;});

  connected_item_lids = std::move(non_null_connected_items);
  connected_item_lids.shrink_to_fit();
}

/*-----------------------------------------------------------------------------*/


template <typename ItemRangeT>
void Neo::Mesh::_scheduleAddConnectivity(Neo::Family& source_family, Neo::ItemRangeWrapper<ItemRangeT> source_items_wrapper,
                                         Neo::Family& target_family, std::vector<int> nb_connected_item_per_item,
                                         std::vector<Neo::utils::Int64> connected_item_uids,
                                         std::string const& connectivity_unique_name,
                                         ConnectivityOperation add_or_modify) {
  // add connectivity property if doesn't exist
  source_family.addMeshArrayProperty<Neo::utils::Int32>(connectivity_unique_name);
  // add orientation property (only used for oriented connectivity)
  std::string orientation_name = _connectivityOrientationPropertyName(source_family.name(), target_family.name());
  source_family.addMeshArrayProperty<Neo::utils::Int32>(orientation_name);
  // Create connectivity wrapper and add it to mesh
  auto& connectivity_property = source_family.getConcreteProperty<Mesh::ConnectivityPropertyType>(connectivity_unique_name);
  auto& connectivity_orientation = source_family.getConcreteProperty<Mesh::ConnectivityPropertyType>(orientation_name);
  Connectivity current_connectivity = Connectivity{ source_family, target_family,
                                                    connectivity_unique_name, connectivity_property,
                                                    connectivity_orientation };
  auto [inserted_connectivity_iterator, is_inserted] = m_connectivities.insert(std::make_pair(connectivity_unique_name, current_connectivity));
  auto& source_family_con = m_connectivities_per_family[{ source_family.itemKind(), source_family.name() }];
  if (std::find(source_family_con.begin(),
                source_family_con.end(),
                current_connectivity) == source_family_con.end()) {
    source_family_con.push_back(current_connectivity);
  }
  if (!is_inserted && add_or_modify == ConnectivityOperation::Add && !inserted_connectivity_iterator->second.isEmpty()) {
    throw std::invalid_argument("Cannot include already inserted connectivity " + connectivity_unique_name + ". Choose ConnectivityOperation::Modify");
  }
  auto nb_connected_item_sum = std::accumulate(nb_connected_item_per_item.begin(),nb_connected_item_per_item.end(),0);
  if (connected_item_uids.empty() || nb_connected_item_per_item.empty() || nb_connected_item_sum == 0) {
    Neo::printer(m_rank) << "== Algorithm: register empty connectivity between " << source_family.m_name << "  and  " << target_family.m_name << Neo::endline;
    return;
  }
  auto isolated_items_property_name = _isolatedItemLidsPropertyName(source_family, target_family);
  source_family.addMeshScalarProperty<Neo::utils::Int32>(isolated_items_property_name);
  m_mesh_graph->addAlgorithm(
  Neo::MeshKernel::InProperty{ source_family, source_family.lidPropName(), PropertyStatus::ExistingProperty },
  Neo::MeshKernel::InProperty{ target_family, target_family.lidPropName(), PropertyStatus::ExistingProperty },
  Neo::MeshKernel::OutProperty{ source_family, connectivity_unique_name },
  "RegisterConnectivity"+connectivity_unique_name,
  // Neo::MeshKernel::OutProperty{ source_family, isolated_items_property_name }, // todo to remove isolated items
  [connected_item_uids{ std::move(connected_item_uids) },
   nb_connected_item_per_item{ std::move(nb_connected_item_per_item) },
   source_items_wrapper, &source_family, &target_family, rank(m_rank),this, add_or_modify]
                                                        (Neo::ItemLidsProperty const& source_family_lids_property,
                                                         Neo::ItemLidsProperty const& target_family_lids_property,
                                                         Neo::MeshArrayPropertyT<Neo::utils::Int32>& source2target) mutable {
    Neo::printer(rank) << "== Algorithm: register connectivity between " << source_family.m_name << "  and  " << target_family.m_name << Neo::endline;
    ItemRange const& source_items = source_items_wrapper.get();
    auto connected_item_lids = target_family_lids_property[connected_item_uids];
    _filterNullItems(connected_item_lids, nb_connected_item_per_item);
    auto nb_connected_item_sum = std::accumulate(nb_connected_item_per_item.begin(),nb_connected_item_per_item.end(),0);
    if (nb_connected_item_sum == 0) {
      Neo::printer(rank) << "== Algorithm: register empty connectivity between " << source_family.m_name << "  and  " << target_family.m_name << Neo::endline;
      return;
    }
    if (connected_item_lids.empty() || nb_connected_item_per_item.empty()) return;
    if (source2target.isInitializableFrom(source_items)) {
      source2target.resize(std::move(nb_connected_item_per_item));
      source2target.init(source_items, std::move(connected_item_lids));
    }
    else {
      if (add_or_modify == ConnectivityOperation::ModifyAndAddToExisting && !source2target.isEmpty()) {
        std::vector<utils::Int32> source_items_having_connection;
        source_items_having_connection.reserve(source_items.size());
        for (auto const item : source_items) {
          if (item < source2target.size())
            source_items_having_connection.push_back(item);
        }
        std::vector<int> nb_connected_item_new(nb_connected_item_per_item.size(),0);
        auto item_index = 0;
        auto dbg_lid = source_family_lids_property[std::vector<Neo::utils::Int64>{56}][0];
        for (auto const item : source_items_having_connection) {
          nb_connected_item_new[item_index] += source2target[item].size();
          nb_connected_item_new[item_index] += nb_connected_item_per_item[item_index];
          if (item == dbg_lid && source_family.itemKind()==ItemKind::IK_Face) {
            Neo::printer(m_rank) << "NB item for uid 56 " << nb_connected_item_new[item_index] << Neo::endline;
            for (auto connected_item : source2target[dbg_lid]) {
              Neo::printer(m_rank) << "Connected item to uid 56 " << connected_item << Neo::endline;
            }
          }
          ++item_index;
        }
        auto nb_connected_item_sum_new = std::accumulate(nb_connected_item_new.begin(),nb_connected_item_new.end(),0);
        std::vector<utils::Int32> connected_items_lids_new;
        connected_items_lids_new.reserve(nb_connected_item_sum_new);
        auto connected_item_offset = 0;
        item_index = 0;
        for (auto const item : source_items_having_connection) {
          std::set<utils::Int32> already_connected_items;
          for (auto const connected_item : source2target[item]) {
            connected_items_lids_new.push_back(connected_item);
            already_connected_items.insert(connected_item);
          }
          for (auto connected_item_index = 0; connected_item_index < nb_connected_item_per_item[item_index]; ++connected_item_index) {
            auto connected_item_lid = connected_item_lids[connected_item_offset];
            if (!already_connected_items.contains(connected_item_lid)) {
              connected_items_lids_new.push_back(connected_item_lid);
            }
            else {
              --nb_connected_item_new[item_index];
            }
            ++connected_item_offset;
          }
          ++item_index;
        }
        nb_connected_item_per_item = std::move(nb_connected_item_new);
        connected_item_lids = std::move(connected_items_lids_new);
      }
      source2target.append(source_items, connected_item_lids,
                           nb_connected_item_per_item);
    }
    source2target.debugPrint(rank);
  });

  // update connectivity of target family removed items: this algorithm must be persistant (not removed by a call to applyScheduledOperations)
  auto target_family_removed_item_property_name = _removeItemPropertyName(target_family);
  target_family.addMeshScalarProperty<Neo::utils::Int32>(target_family_removed_item_property_name);
  auto removed_target_item_index_prop_name = Mesh::removedTargetItemIndexfilteredItemPropertyName(connectivity_unique_name);
  source_family.addMeshArrayProperty<Neo::utils::Int32>(removed_target_item_index_prop_name);
  m_mesh_graph->addAlgorithm(
  Neo::MeshKernel::InProperty{ target_family, target_family_removed_item_property_name },
  Neo::MeshKernel::OutProperty{ source_family, connectivity_unique_name },
  Neo::MeshKernel::OutProperty{ source_family, isolated_items_property_name },
  "UpdateConnectivity_"+connectivity_unique_name+"_AfterTargetItemRemoval",
  [&source_family, &target_family,rank(m_rank),this,removed_target_item_index_prop_name](
  Neo::MeshScalarPropertyT<Neo::utils::Int32> const& target_family_removed_items,
  Neo::MeshArrayPropertyT<Neo::utils::Int32>& connectivity,
  Neo::MeshScalarPropertyT<Neo::utils::Int32>& isolated_items) {
    Neo::printer(rank) << "== Algorithm: update connectivity after target family remove items " << connectivity.m_name << Neo::endline;
    // Todo must be an out prop (and remove capture of filtered_item_property_name)
    auto& null_item_connected = source_family.getConcreteProperty<Neo::MeshArrayPropertyT<Neo::utils::Int32>>(removed_target_item_index_prop_name);
    auto source_item_range = source_family.all();
    isolated_items.init(source_item_range, 0);
    std::vector<int> sizes(connectivity.size() ,0);
    std::vector<Neo::utils::Int32> null_item_connected_data;
    std::vector<Neo::utils::Int32> source_item_connected_to_null_item;
    null_item_connected_data.reserve(source_family.nbElements());
    source_item_connected_to_null_item.reserve(source_family.nbElements());
    for (auto item : source_item_range) {
      auto connected_items = connectivity[item];
      auto nb_disconnected_items = 0;
      auto connected_item_index = 0;
      for (auto& connected_item : connected_items) {
        if (connected_item == Neo::utils::NULL_ITEM_LID) {
          ++nb_disconnected_items;
        }
        else if (target_family_removed_items[connected_item] == 1) {
          connected_item = Neo::utils::NULL_ITEM_LID;
          ++nb_disconnected_items;
          sizes.at(item)++;
          null_item_connected_data.push_back(connected_item_index);
          source_item_connected_to_null_item.push_back(item);
        }
        ++connected_item_index;
      }
      if (nb_disconnected_items == connected_items.size()) {// all connected items are removed; item is isolated for this connectivity
        // add to isolated items removal property
        isolated_items[item] = 1;
      }
    }
    // Update connectivity
    null_item_connected.init(sizes,null_item_connected_data);
    null_item_connected.debugPrint(rank);
    connectivity.removeValues(null_item_connected);
  },
  Neo::MeshKernel::AlgorithmPropertyGraph::AlgorithmPersistence::KeepAfterExecution);

  // update connectivity of source family removed items: this algorithm must be persistant
  // todo register it before target family removed items ?
  auto source_family_removed_item_property_name = _removeItemPropertyName(source_family);
  source_family.addMeshScalarProperty<Neo::utils::Int32>(source_family_removed_item_property_name);
  m_mesh_graph->addAlgorithm(
  Neo::MeshKernel::InProperty{ source_family, source_family_removed_item_property_name },
  Neo::MeshKernel::OutProperty{ source_family, connectivity_unique_name },
  "UpdateConnectivity_"+connectivity_unique_name+"_AfterSourceItemRemoval",
  [&source_family,rank(m_rank)](
  Neo::MeshScalarPropertyT<Neo::utils::Int32> const& source_family_removed_items,
  Neo::MeshArrayPropertyT<Neo::utils::Int32>& connectivity) {
    Neo::printer(rank) << "== Algorithm: update connectivity after source family remove items " << connectivity.m_name << Neo::endline;
    std::vector<Neo::utils::Int32> removed_source_items{};
    removed_source_items.reserve(source_family.nbElements());
    auto index = 0;
    for (auto item_status : source_family_removed_items) {
      if (item_status == 1) {
        removed_source_items.push_back(index);
        }
      ++index;
    }
    ItemRange removed_source_item_range{ ItemLocalIds{ removed_source_items } };
    auto zero_sizes = std::vector<int>(removed_source_items.size(), 0);
    connectivity.append(removed_source_item_range,{},zero_sizes);
    },
    MeshKernel::AlgorithmPropertyGraph::AlgorithmPersistence::KeepAfterExecution
  );

  // Add an algorithm to remove isolated items
  m_mesh_graph->addAlgorithm(
  Neo::MeshKernel::InProperty{ source_family, isolated_items_property_name },
  Neo::MeshKernel::OutProperty{ source_family, source_family.lidPropName() },
  Neo::MeshKernel::OutProperty { source_family, connectivity_unique_name},
  "RemoveIsolatedItemsIn"+source_family.name(),
  [&source_family,rank(m_rank)](
  Neo::MeshScalarPropertyT<Neo::utils::Int32> const& isolated_items,
  Neo::ItemLidsProperty& item_lids_property,
  Neo::MeshArrayPropertyT<Neo::utils::Int32>& connectivity){
    Neo::printer(rank) << "== Algorithm: remove isolated items in " << source_family.name() << Neo::endline;
    std::vector<utils::Int32> removed_item_lids{};
    removed_item_lids.reserve(source_family.nbElements());
    for (auto item : source_family.all()) {
      if (isolated_items[item] == 1) {
        removed_item_lids.push_back(item);
      }
    }
    std::sort(removed_item_lids.begin(), removed_item_lids.end());
    Neo::printer(rank) << "Removed items " << removed_item_lids << Neo::endline;
    isolated_items.debugPrint(rank);
    auto& item_uids = source_family.getConcreteProperty<MeshScalarPropertyT<utils::Int64>>(uniqueIdPropertyName(source_family.name()));
    auto removed_item_uids = item_uids[removed_item_lids];
    auto removed_items = item_lids_property.remove(removed_item_uids);
    // Update connectivity: the item (source family) is isolated, to be removed from connectivity
    // Cannot be done by targeting the algorithm update connectivity after source family remove items since it leads to a cycle int the DAG
    ItemRange removed_source_item_range{ ItemLocalIds{ removed_item_lids } };
    auto zero_sizes = std::vector<int>(removed_item_lids .size(), 0);
    connectivity.append(removed_source_item_range,{},zero_sizes);
    connectivity.debugPrint(rank);
    item_lids_property.debugPrint(rank);

  }, Neo::MeshKernel::AlgorithmPropertyGraph::AlgorithmPersistence::KeepAfterExecution);
  for (auto&& family_iterator : m_families) {
    auto& connected_family = *family_iterator.second;
    if (connected_family == target_family || connected_family == source_family) {
      continue; // do not update for the current connectivity already treated. And if you do : cycle in graph.
    }
    m_mesh_graph->addAlgorithm(
      Neo::MeshKernel::InProperty{ source_family, _isolatedItemLidsPropertyName(source_family, connected_family) },
      Neo::MeshKernel::OutProperty{ source_family, connectivity_unique_name },
      "UpdateConnectivity"+connectivity_unique_name+"WithIsolatedItemRemovalIn"+source_family.name(),
      [rank(m_rank),connectivity_unique_name,&source_family](
        Neo::MeshScalarPropertyT<Neo::utils::Int32> const& isolated_items,
        Neo::MeshArrayPropertyT<Neo::utils::Int32>& connectivity) {
        // update with source modification
        Neo::printer(rank) << "Algorithm: update " << connectivity_unique_name << " with isolated items removal in source family " << source_family.name() << Neo::endline;
        std::vector<Neo::utils::Int32> removed_source_items{};
        removed_source_items.reserve(source_family.nbElements());
        auto index = 0;
        for (auto item_status : isolated_items) {
          if (item_status == 1) {
            removed_source_items.push_back(index);
            }
          ++index;
        }
        ItemRange removed_source_item_range{ ItemLocalIds{ removed_source_items } };
        auto zero_sizes = std::vector<int>(removed_source_items.size(), 0);
        connectivity.append(removed_source_item_range,{},zero_sizes);
        connectivity.debugPrint(rank);
      },Neo::MeshKernel::AlgorithmPropertyGraph::AlgorithmPersistence::KeepAfterExecution);
  }
  for (auto&& family_iterator : m_families) {
    auto& connected_family = *family_iterator.second;
    if (connected_family == source_family || connected_family == target_family) {
      continue; // do not update for the current connectivity already treated. And if you do : cycle in graph.
    }
    m_mesh_graph->addAlgorithm(
      Neo::MeshKernel::InProperty{ target_family, _isolatedItemLidsPropertyName(target_family, connected_family) },
      Neo::MeshKernel::OutProperty{ source_family, connectivity_unique_name },
      "UpdateConnectivity"+connectivity_unique_name+"WithIsolatedItemRemovalIn"+target_family.name(),
      [rank(m_rank),connectivity_unique_name,&source_family,&target_family](
        Neo::MeshScalarPropertyT<Neo::utils::Int32> const& target_family_isolated_items,
        Neo::MeshArrayPropertyT<Neo::utils::Int32>& connectivity) {
        // update with target modification
        Neo::printer(rank) << "Algorithm: update " << connectivity_unique_name << " with isolated items removal in target family " << target_family.name() << Neo::endline;
        MeshArrayPropertyT<utils::Int32> null_item_connected;
        auto source_item_range = source_family.all();
        std::vector<int> sizes(connectivity.size() ,0);
        std::vector<Neo::utils::Int32> null_item_connected_data;
        // std::vector<Neo::utils::Int32> source_item_connected_to_null_item;
        null_item_connected_data.reserve(source_family.nbElements());
        // source_item_connected_to_null_item.reserve(source_family.nbElements());
        for (auto item : source_item_range) {
          auto connected_items = connectivity[item];
          auto connected_item_index = 0;
          for (auto& connected_item : connected_items) {
            if (connected_item != utils::NULL_ITEM_LID && target_family_isolated_items[connected_item] == 1) {
              connected_item = utils::NULL_ITEM_LID;
              sizes.at(item)++;
              null_item_connected_data.push_back(connected_item_index);
            }
            ++connected_item_index;
          }
        }
        // Update connectivity
        null_item_connected.init(sizes,null_item_connected_data);
        connectivity.removeValues(null_item_connected);
        connectivity.debugPrint(rank);
      },Neo::MeshKernel::AlgorithmPropertyGraph::AlgorithmPersistence::KeepAfterExecution);
  }
}

/*-----------------------------------------------------------------------------*/

template <typename ItemRangeT>
void Neo::Mesh::_scheduleAddConnectivityOrientation(Neo::Family& source_family, Neo::ItemRangeWrapper<ItemRangeT> source_items_wrapper,
                                                    Neo::Family& target_family, std::vector<int> nb_connected_item_per_item,
                                                    std::vector<int> source_item_orientation_in_target_item,
                                                    bool do_check_orientation) {
  // add orientation property if doesn't exist
  std::string orientation_property_name = _connectivityOrientationPropertyName(source_family.name(), target_family.name());
  source_family.addMeshArrayProperty<Neo::utils::Int32>(orientation_property_name);
  m_mesh_graph->addAlgorithm(
  Neo::MeshKernel::InProperty{ source_family, source_family.lidPropName() },
  Neo::MeshKernel::OutProperty{ source_family, orientation_property_name },
  "Compute"+orientation_property_name,
  [source_item_orientation_in_target_item{ std::move(source_item_orientation_in_target_item) },
   nb_connected_item_per_item{ std::move(nb_connected_item_per_item) }, source_items_wrapper,
   &source_family, &target_family,rank(m_rank)](Neo::ItemLidsProperty const& source_family_lids_property,
                                   Neo::MeshArrayPropertyT<int>& item_orientation) {
    Neo::printer(rank) << "== Algorithm: add orientation in connectivity between "
                 << source_family.m_name << "  and  " << target_family.m_name
                 << Neo::endline;
    ItemRange const& source_items = source_items_wrapper.get();
    if (item_orientation.isInitializableFrom(source_items)) {
      item_orientation.resize(std::move(nb_connected_item_per_item));
      item_orientation.init(source_items, std::move(source_item_orientation_in_target_item));
    }
    else {
      item_orientation.append(source_items, source_item_orientation_in_target_item,
                              nb_connected_item_per_item);
    }
    item_orientation.debugPrint(rank);
  });
  if (do_check_orientation) {
    _addConnectivityOrientationCheck(source_family, target_family);
  }
}

/*-----------------------------------------------------------------------------*/

// Todo change the order to match .h declarations

void Neo::Mesh::scheduleAddConnectivity(Neo::Family& source_family, Neo::ItemRange const& source_items,
                                        Neo::Family& target_family, std::vector<int> nb_connected_item_per_item,
                                        std::vector<Neo::utils::Int64> connected_item_uids,
                                        std::string const& connectivity_unique_name,
                                        ConnectivityOperation add_or_modify) {
  _scheduleAddConnectivity(source_family, Neo::ItemRangeWrapper<const ItemRange>{ source_items }, target_family,
                           std::move(nb_connected_item_per_item), std::move(connected_item_uids), connectivity_unique_name, add_or_modify);
}

/*-----------------------------------------------------------------------------*/

void Neo::Mesh::scheduleAddConnectivity(Neo::Family& source_family, Neo::FutureItemRange& source_items,
                                        Neo::Family& target_family, std::vector<int> nb_connected_item_per_item,
                                        std::vector<Neo::utils::Int64> connected_item_uids,
                                        std::string const& connectivity_unique_name,
                                        ConnectivityOperation add_or_modify) {
  _scheduleAddConnectivity(source_family, Neo::ItemRangeWrapper<FutureItemRange>{ source_items },
                           target_family, std::move(nb_connected_item_per_item),
                           std::move(connected_item_uids),
                           connectivity_unique_name, add_or_modify);
}

/*-----------------------------------------------------------------------------*/

void Neo::Mesh::scheduleAddConnectivity(Neo::Family& source_family, Neo::ItemRange const& source_items,
                                        Neo::Family& target_family, int nb_connected_item_per_item,
                                        std::vector<Neo::utils::Int64> connected_item_uids,
                                        std::string const& connectivity_unique_name,
                                        ConnectivityOperation add_or_modify) {
  NEO_ASSERT(source_items.size() * nb_connected_item_per_item == static_cast<int>(connected_item_uids.size()),
    "source items and connected item uids sizes are not coherent with nb_connected_item_per_item");
  std::vector<int> nb_connected_item_per_item_array(source_items.size(), nb_connected_item_per_item);
  scheduleAddConnectivity(source_family, source_items, target_family,
                          std::move(nb_connected_item_per_item_array),
                          std::move(connected_item_uids),
                          connectivity_unique_name, add_or_modify);
}

/*-----------------------------------------------------------------------------*/

void Neo::Mesh::scheduleAddConnectivity(Neo::Family& source_family, Neo::FutureItemRange& source_items,
                                        Neo::Family& target_family, int nb_connected_item_per_item,
                                        std::vector<Neo::utils::Int64> connected_item_uids,
                                        std::string const& connectivity_unique_name,
                                        ConnectivityOperation add_or_modify) {
  NEO_ASSERT(connected_item_uids.size() % nb_connected_item_per_item == 0,
    "Connected item uids size is not compatible with nb_connected_item_per_item");
  auto source_item_size = connected_item_uids.size() / nb_connected_item_per_item;
  std::vector<int> nb_connected_item_per_item_array(source_item_size, nb_connected_item_per_item);
  _scheduleAddConnectivity(source_family, Neo::ItemRangeWrapper<FutureItemRange>{ source_items }, target_family,
                           std::move(nb_connected_item_per_item_array),
                           std::move(connected_item_uids),
                           connectivity_unique_name, add_or_modify);
}

/*-----------------------------------------------------------------------------*/

void Neo::Mesh::scheduleAddOrientedConnectivity(Neo::Family& source_family, Neo::FutureItemRange& source_items,
                                                Neo::Family& target_family, int nb_connected_item_per_item,
                                                std::vector<Neo::utils::Int64> connected_item_uids,
                                                const std::string& connectivity_unique_name,
                                                std::vector<Neo::utils::Int32> source_item_orientation_in_target_item,
                                                Neo::Mesh::ConnectivityOperation add_or_modify, bool do_check_orientation) {
  auto source_item_size = connected_item_uids.size() / nb_connected_item_per_item;
  std::vector<Neo::utils::Int32> nb_connected_item_per_item_array(source_item_size, nb_connected_item_per_item);
  scheduleAddOrientedConnectivity(source_family, source_items,
                                  target_family, std::move(nb_connected_item_per_item_array),
                                  std::move(connected_item_uids), connectivity_unique_name,
                                  std::move(source_item_orientation_in_target_item), add_or_modify, do_check_orientation);
}

/*-----------------------------------------------------------------------------*/

void Neo::Mesh::scheduleAddOrientedConnectivity(Neo::Family& source_family, Neo::ItemRange const& source_items,
                                                Neo::Family& target_family, int nb_connected_item_per_item,
                                                std::vector<Neo::utils::Int64> connected_item_uids,
                                                std::string const& connectivity_unique_name,
                                                std::vector<Neo::utils::Int32> source_item_orientation_in_target_item,
                                                Neo::Mesh::ConnectivityOperation add_or_modify,
                                                bool do_check_orientation) {
  auto source_item_size = connected_item_uids.size() / nb_connected_item_per_item;
  std::vector<Neo::utils::Int32> nb_connected_item_per_item_array(source_item_size, nb_connected_item_per_item);
  scheduleAddOrientedConnectivity(source_family, source_items,
                                  target_family, std::move(nb_connected_item_per_item_array),
                                  std::move(connected_item_uids), connectivity_unique_name,
                                  std::move(source_item_orientation_in_target_item), add_or_modify, do_check_orientation);
}

/*-----------------------------------------------------------------------------*/

void Neo::Mesh::scheduleAddOrientedConnectivity(Neo::Family& source_family, Neo::FutureItemRange& source_items,
                                                Neo::Family& target_family, std::vector<int> nb_connected_item_per_item,
                                                std::vector<Neo::utils::Int64> connected_item_uids, std::string const& connectivity_unique_name,
                                                std::vector<Neo::utils::Int32> source_item_orientation_in_target_item,
                                                ConnectivityOperation add_or_modify, bool do_check_orientation) {
  scheduleAddConnectivity(source_family, source_items, target_family,
                          nb_connected_item_per_item, // cannot move nb_connected_item_per_item, is needed for connectivityOrientation
                          std::move(connected_item_uids), connectivity_unique_name, add_or_modify);
  _scheduleAddConnectivityOrientation(source_family, Neo::ItemRangeWrapper<FutureItemRange>{ source_items },
                                      target_family, nb_connected_item_per_item,
                                      std::move(source_item_orientation_in_target_item),
                                      do_check_orientation);
}

/*-----------------------------------------------------------------------------*/

void Neo::Mesh::scheduleAddOrientedConnectivity(Neo::Family& source_family, Neo::ItemRange const& source_items,
                                                Neo::Family& target_family, std::vector<int> nb_connected_item_per_item,
                                                std::vector<Neo::utils::Int64> connected_item_uids,
                                                std::string const& connectivity_unique_name,
                                                std::vector<int> source_item_orientation_in_target_item,
                                                ConnectivityOperation add_or_modify,
                                                bool do_check_orientation) {
  scheduleAddConnectivity(source_family, source_items, target_family,
                          nb_connected_item_per_item,
                          std::move(connected_item_uids), connectivity_unique_name, add_or_modify);
  _scheduleAddConnectivityOrientation(source_family, Neo::ItemRangeWrapper<const ItemRange>{ source_items },
                                      target_family, nb_connected_item_per_item,
                                      std::move(source_item_orientation_in_target_item),
                                      do_check_orientation);
}

/*-----------------------------------------------------------------------------*/
/*-----------------------------------------------------------------------------*/
