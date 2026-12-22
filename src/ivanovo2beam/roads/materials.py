"""BeamNG decal road and marking material library.

Defines PBR materials for road surfaces (asphalt, concrete, dirt, gravel)
and Russian GOST R 51256 / 52289 road markings, reusing BeamNG's shipped
DDS/PNG assets by path where appropriate and deterministically synthesizing
GOST-specific marking textures under ``levels/<id>/art/road/``.
"""

from __future__ import annotations

import copy
import io
import json
import zlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ivanovo2beam.beamng.level import stable_uuid
from ivanovo2beam.roads._raster import Image, ImageDraw


def _alias_material(source: dict[str, Any], alias_name: str, level_id: str) -> dict[str, Any]:
    """Deep-copy a material definition under a distinct alias name and UUID."""
    copied = copy.deepcopy(source)
    copied["name"] = alias_name
    copied["mapTo"] = alias_name
    copied["persistentId"] = stable_uuid(level_id, "Material", alias_name)
    return copied


def build_road_materials_json(level_id: str) -> dict[str, Any]:
    """Build the material definitions for roads and markings.

    Emitted to ``levels/<id>/art/road/main.materials.json``.

    Args:
        level_id: Level identifier for deterministic UUIDs.

    Returns:
        JSON-serialisable dict of material objects.
    """
    materials: dict[str, Any] = {
        "road_asphalt_2lane": {
            "name": "road_asphalt_2lane",
            "mapTo": "road_asphalt_2lane",
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", "road_asphalt_2lane"),
            "Stages": [
                {
                    # Weathered medium-grey Russian asphalt matching Sheremetevsky Prospekt (sRGB ~150-160 sunlit)
                    # and BeamNG west_coast_usa m_asphalt_02 (baseColorFactor ~0.837).
                    "ambientOcclusionMap": "/assets/materials/tileable/road/road_asphalt_light/t_road_asphalt1_ao.data.dds",
                    "baseColorFactor": [0.80, 0.79, 0.76, 1.0],
                    "baseColorMap": "/assets/materials/decalroad/asphalt/road_rubber_sticky/t_road_asphalt1_b.color.dds",
                    "detailMap": "/assets/materials/tileable/road/road_asphalt_light/asphalt1_detail.data.dds",
                    "detailNormalMap": "/assets/materials/tileable/road/road_asphalt/t_asphalt_track_nm.normal.dds",
                    "detailNormalMapStrength": 0.90,
                    "detailScale": [5, 5],
                    "metallicFactor": 0.0,
                    "normalMap": "/assets/materials/tileable/road/road_asphalt_light/t_road_asphalt1_nm.normal.dds",
                    "opacityMap": "/assets/materials/tileable/road/road_asphalt_light/t_road_asphalt2_o.data.dds",
                    "roughnessFactor": 0.86,
                    "roughnessMap": "/assets/materials/decalroad/asphalt/m_asphalt_02/t_asphalt1_r.data.dds",
                },
                {
                    "baseColorFactor": None,
                    "detailScale": None,
                },
                {},
                {},
            ],
            "alphaRef": 0,
            "annotation": "ASPHALT",
            "castShadows": False,
            "groundType": "ASPHALT_OLD",
            "materialTag0": "RoadAndPath",
            "materialTag1": "beamng",
            "specularStrength0": "0",
            "translucent": True,
            "translucentZWrite": False,
            "version": 1.5,
        },
        "road1_concrete": {
            "name": "road1_concrete",
            "mapTo": "road1_concrete",
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", "road1_concrete"),
            "Stages": [
                {
                    "ambientOcclusionMap": "/assets/materials/decalroad/concrete/decalroad_concrete/t_highway_concrete_ao.data.dds",
                    "baseColorFactor": [0.62, 0.61, 0.59, 1.0],
                    "baseColorMap": "/assets/materials/decalroad/concrete/decalroad_concrete/t_highway_concrete_b.color.dds",
                    "normalMap": "/assets/materials/decalroad/concrete/decalroad_concrete/t_highway_concrete_nm.normal.dds",
                    "opacityMap": "/assets/materials/tileable/road/road_asphalt_light/t_road_asphalt2_o.data.dds",
                    "roughnessFactor": 0.84,
                    "roughnessMap": "/assets/materials/decalroad/concrete/decalroad_concrete/t_highway_concrete_r.data.dds",
                    "detailScale": [4, 4],
                },
            ],
            "alphaRef": 0,
            "annotation": "CONCRETE",
            "castShadows": False,
            "groundType": "CONCRETE",
            "materialTag0": "RoadAndPath",
            "materialTag1": "beamng",
            "specularStrength0": "0",
            "translucent": True,
            "translucentZWrite": False,
            "version": 1.5,
        },
        "m_dirt_road": {
            "name": "m_dirt_road",
            "mapTo": "m_dirt_road",
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", "m_dirt_road"),
            "Stages": [
                {
                    "ambientOcclusionMap": "/assets/materials/decalroad/dirt/dirt_road_flows/t_dirt_road_flows_ao.data.dds",
                    "baseColorFactor": [0.83, 0.80, 0.71, 1.0],
                    "baseColorMap": "/assets/materials/decalroad/dirt/dirt_road_flows/t_dirt_road_flows_b.color.dds",
                    "normalMap": "/assets/materials/decalroad/dirt/dirt_road_flows/t_dirt_road_flows_nm.normal.dds",
                    "opacityMap": "/assets/materials/decalroad/dirt/dirt_road_flows/t_dirt_road_flows_o.data.dds",
                    "roughnessMap": "/assets/materials/decalroad/dirt/dirt_road_flows/t_dirt_road_flows_r.data.dds",
                    "detailScale": [4, 4],
                },
            ],
            "alphaRef": 0,
            "annotation": "DIRT",
            "castShadows": False,
            "groundType": "DIRT",
            "materialTag0": "RoadAndPath",
            "materialTag1": "beamng",
            "specularStrength0": "0",
            "translucent": True,
            "translucentZWrite": False,
            "version": 1.5,
        },
        "m_dirt_road_gravels": {
            "name": "m_dirt_road_gravels",
            "mapTo": "m_dirt_road_gravels",
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", "m_dirt_road_gravels"),
            "Stages": [
                {
                    "ambientOcclusionMap": "/assets/materials/decalroad/dirt/dirt_road_gravels/t_dirt_road_gravels_ao.data.dds",
                    "baseColorFactor": [0.87, 0.84, 0.78, 1.0],
                    "baseColorMap": "/assets/materials/decalroad/dirt/dirt_road_gravels/t_dirt_road_gravels_b.color.dds",
                    "normalMap": "/assets/materials/decalroad/dirt/dirt_road_gravels/t_dirt_road_gravels_nm.normal.dds",
                    "opacityMap": "/assets/materials/decalroad/dirt/dirt_road_flows/t_dirt_road_flows_o.data.dds",
                    "roughnessMap": "/assets/materials/decalroad/dirt/dirt_road_gravels/t_dirt_road_gravels_r.data.dds",
                    "detailScale": [4, 4],
                },
            ],
            "alphaRef": 0,
            "annotation": "GRAVEL",
            "castShadows": False,
            "groundType": "GRAVEL",
            "materialTag0": "RoadAndPath",
            "materialTag1": "beamng",
            "specularStrength0": "0",
            "translucent": True,
            "translucentZWrite": False,
            "version": 1.5,
        },
        "road_invisible": {
            "name": "road_invisible",
            "mapTo": "road_invisible",
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", "road_invisible"),
            "Stages": [
                {
                    "baseColorFactor": [0.0, 0.0, 0.0, 0.0],
                    "opacityFactor": 0.0,
                },
            ],
            "alphaRef": 0,
            "castShadows": False,
            "translucent": True,
            "translucentZWrite": False,
            "version": 1.5,
        },
        "m_road_asphalt_edge_grass": {
            "name": "m_road_asphalt_edge_grass",
            "mapTo": "m_road_asphalt_edge_grass",
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", "m_road_asphalt_edge_grass"),
            "Stages": [
                {
                    "ambientOcclusionMap": "/assets/materials/decalroad/asphalt/ECA_road_edge_dirt_grass/t_eca_asphalt_dirt_grass_edge_ao.data.dds",
                    "baseColorFactor": [0.66, 0.70, 0.54, 0.88],
                    "baseColorMap": "/assets/materials/decalroad/asphalt/ECA_road_edge_dirt_grass/t_eca_asphalt_dirt_grass_edge_b.color.dds",
                    "detailNormalMap": "/assets/materials/decalroad/asphalt/ECA_road_edge_dirt_grass/t_asphalt_edge_brake_up_02_nm.normal.dds",
                    "detailNormalMapStrength": 1.2,
                    "detailScale": [0.5, 0.25],
                    "normalMap": "/assets/materials/decalroad/asphalt/ECA_road_edge_dirt_grass/t_eca_asphalt_dirt_grass_edge_nm.normal.dds",
                    "opacityMap": "/assets/materials/decalroad/asphalt/ECA_road_edge_dirt_grass/t_eca_asphalt_dirt_grass_edge_o.data.dds",
                    "roughnessFactor": 0.944999993,
                    "roughnessMap": "/assets/materials/decalroad/asphalt/ECA_road_edge_dirt_grass/t_eca_asphalt_dirt_grass_edge_r.data.dds",
                    "specular": [0.45, 0.45, 0.45, 1.0],
                },
                {
                    "specular": [0.45, 0.45, 0.45, 0.008],
                },
                {},
                {},
            ],
            "castShadows": False,
            "materialTag0": "RoadAndPath",
            "materialTag1": "beamng",
            "specularStrength0": "0.35",
            "translucent": True,
            "translucentZWrite": False,
            "version": 1.5,
        },
        "m_road_asphalt_edge_dirt": {
            "name": "m_road_asphalt_edge_dirt",
            "mapTo": "m_road_asphalt_edge_dirt",
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", "m_road_asphalt_edge_dirt"),
            "Stages": [
                {
                    "ambientOcclusionMap": "/assets/materials/decalroad/asphalt/ECA_road_edge_dirt/t_eca_asphalt_dirt_edge_02_ao.data.dds",
                    "baseColorFactor": [0.76, 0.72, 0.64, 0.88],
                    "baseColorMap": "/assets/materials/decalroad/asphalt/ECA_road_edge_dirt/t_eca_asphalt_dirt_edge_02_b.color.dds",
                    "detailNormalMap": "/assets/materials/decalroad/asphalt/ECA_road_edge_dirt_grass/t_asphalt_edge_brake_up_02_nm.normal.dds",
                    "detailNormalMapStrength": 1.0,
                    "detailScale": [0.5, 0.25],
                    "normalMap": "/assets/materials/decalroad/asphalt/ECA_road_edge_dirt/t_eca_asphalt_dirt_edge_02_nm.normal.dds",
                    "opacityMap": "/assets/materials/decalroad/asphalt/ECA_road_edge_dirt/t_eca_asphalt_dirt_edge_02_o.data.dds",
                    "roughnessFactor": 0.94,
                    "roughnessMap": "/assets/materials/decalroad/asphalt/ECA_road_edge_dirt/t_eca_asphalt_dirt_edge_02_r.data.dds",
                    "specular": [0.40, 0.40, 0.40, 1.0],
                },
                {},
                {},
                {},
            ],
            "castShadows": False,
            "materialTag0": "RoadAndPath",
            "materialTag1": "beamng",
            "specularStrength0": "0.3",
            "translucent": True,
            "translucentZWrite": False,
            "version": 1.5,
        },
        "m_line_white": {
            "name": "m_line_white",
            "mapTo": "m_line_white",
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", "m_line_white"),
            "Stages": [
                {
                    # Matte thermoplastic off-white road paint (#EAE8E0); Stage 1 AsphaltRoad_variation_01_d removed
                    # to eliminate bluish sky-reflection glare on oblique driver views.
                    "ambientOcclusionMap": "/assets/materials/decalroad/lines/chalk_marking/t_line_white_ao.data.dds",
                    "baseColorFactor": [0.885, 0.882, 0.845, 0.92],
                    "baseColorMap": "/assets/materials/decalroad/lines/line_white/t_line_white_b.color.dds",
                    "metallicFactor": 0.0,
                    "normalMap": "/assets/materials/decalroad/lines/line_white/t_line_white_nm.normal.dds",
                    "opacityFactor": 0.86,
                    "opacityMap": "/assets/materials/decalroad/lines/line_white/t_line_white_o.data.dds",
                    "roughnessFactor": 0.93,
                    "specular": [0.02, 0.02, 0.02, 1.0],
                },
                {},
                {},
                {},
            ],
            "alphaRef": 96,
            "annotation": "SOLID_LINE",
            "castShadows": False,
            "groundType": "ASPHALT",
            "materialTag0": "RoadAndPath",
            "materialTag1": "beamng",
            "specularStrength0": "0",
            "translucent": True,
            "translucentZWrite": True,
            "version": 1.5,
        },
        "m_line_white_discontinue": {
            "name": "m_line_white_discontinue",
            "mapTo": "m_line_white_discontinue",
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", "m_line_white_discontinue"),
            "Stages": [
                {
                    # Dashed matte thermoplastic off-white paint (#EAE8E0); no Stage 1 sky-tinted variation DDS.
                    "ambientOcclusionMap": "/assets/materials/decalroad/lines/line_white_discontinue/t_line_white_discontinue_ao.data.dds",
                    "baseColorFactor": [0.885, 0.882, 0.845, 0.92],
                    "baseColorMap": "/assets/materials/decalroad/lines/line_white_discontinue/t_line_white_discontinue_b.color.dds",
                    "metallicFactor": 0.0,
                    "normalMap": "/assets/materials/decalroad/lines/line_white_discontinue/t_line_white_discontinue_nm.normal.dds",
                    "opacityFactor": 0.86,
                    "opacityMap": "/assets/materials/decalroad/lines/line_white_discontinue/t_line_white_discontinue_o.data.dds",
                    "roughnessFactor": 0.93,
                    "specular": [0.02, 0.02, 0.02, 1.0],
                },
                {},
                {},
                {},
            ],
            "alphaRef": 96,
            "annotation": "DASHED_LINE",
            "castShadows": False,
            "groundType": "ASPHALT",
            "materialTag0": "RoadAndPath",
            "materialTag1": "beamng",
            "specularStrength0": "0",
            "translucent": True,
            "translucentZWrite": True,
            "version": 1.5,
        },
        "m_line_yellow": {
            "name": "m_line_yellow",
            "mapTo": "m_line_yellow",
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", "m_line_yellow"),
            "Stages": [
                {
                    "ambientOcclusionMap": "/assets/materials/decalroad/lines/chalk_marking/t_line_white_ao.data.dds",
                    "baseColorFactor": [0.80, 0.64, 0.28, 0.90],
                    "baseColorMap": "/assets/materials/decalroad/lines/line_white/t_line_white_b.color.dds",
                    "metallicFactor": 0.0,
                    "normalMap": "/assets/materials/decalroad/lines/line_white/t_line_white_nm.normal.dds",
                    "opacityFactor": 0.86,
                    "opacityMap": "/assets/materials/decalroad/lines/line_white/t_line_white_o.data.dds",
                    "roughnessFactor": 0.93,
                    "specular": [0.02, 0.02, 0.02, 1.0],
                },
                {},
                {},
                {},
            ],
            "alphaRef": 96,
            "annotation": "SOLID_LINE",
            "castShadows": False,
            "groundType": "ASPHALT",
            "materialTag0": "RoadAndPath",
            "materialTag1": "beamng",
            "specularStrength0": "0",
            "translucent": True,
            "translucentZWrite": True,
            "version": 1.5,
        },
        "m_line_yellow_double": {
            "name": "m_line_yellow_double",
            "mapTo": "m_line_yellow_double",
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", "m_line_yellow_double"),
            "Stages": [
                {
                    "ambientOcclusionMap": "/assets/materials/decalroad/lines/line_yellow_double/t_line_yellow_double_ao.data.dds",
                    "baseColorFactor": [0.80, 0.64, 0.28, 0.90],
                    "baseColorMap": "/assets/materials/decalroad/lines/line_yellow_double/t_line_yellow_double_b.color.dds",
                    "metallicFactor": 0.0,
                    "normalMap": "/assets/materials/decalroad/lines/line_yellow_double/t_line_yellow_double_nm.normal.dds",
                    "opacityFactor": 0.86,
                    "opacityMap": "/assets/materials/decalroad/lines/line_yellow_double/t_line_yellow_double_o.data.dds",
                    "roughnessFactor": 0.93,
                    "specular": [0.02, 0.02, 0.02, 1.0],
                },
                {},
                {},
                {},
            ],
            "alphaRef": 96,
            "annotation": "SOLID_LINE",
            "castShadows": False,
            "groundType": "ASPHALT",
            "materialTag0": "RoadAndPath",
            "materialTag1": "beamng",
            "specularStrength0": "0",
            "translucent": True,
            "translucentZWrite": True,
            "version": 1.5,
        },
        # Verified BeamNG 0.41 surface wear, wheel-rut, crack, tar-joint & asphalt variation overlays
        "m_asphalt_wear_ruts": {
            "name": "m_asphalt_wear_ruts",
            "mapTo": "m_asphalt_wear_ruts",
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", "m_asphalt_wear_ruts"),
            "Stages": [
                {
                    "ambientOcclusionMap": "/assets/materials/decalroad/treadmark/m_gm_trackwear/t_asphalt_trackwear_ao.data.dds",
                    "baseColorFactor": [0.66, 0.65, 0.63, 0.55],
                    "baseColorMap": "/assets/materials/decalroad/treadmark/m_gm_trackwear/t_asphalt_trackwear_b.color.dds",
                    "metallicFactor": 0.0,
                    "normalMap": "/assets/materials/decalroad/treadmark/m_gm_trackwear/t_asphalt_trackwear_nm.normal.dds",
                    "opacityFactor": 0.72,
                    "opacityMap": "/assets/materials/decalroad/treadmark/m_gm_trackwear/t_asphalt_trackwear_o.data.dds",
                    "roughnessFactor": 0.74,
                    "roughnessMap": "/assets/materials/decalroad/treadmark/m_gm_trackwear/t_asphalt_trackwear_r.data.dds",
                },
                {},
                {},
                {},
            ],
            "alphaRef": 0,
            "annotation": "ASPHALT",
            "castShadows": False,
            "groundType": "ASPHALT_OLD",
            "materialTag0": "RoadAndPath",
            "materialTag1": "beamng",
            "specularStrength0": "0",
            "translucent": True,
            "translucentZWrite": False,
            "version": 1.5,
        },
        "m_asphalt_cracks_overlay": {
            "name": "m_asphalt_cracks_overlay",
            "mapTo": "m_asphalt_cracks_overlay",
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", "m_asphalt_cracks_overlay"),
            "Stages": [
                {
                    "ambientOcclusionMap": "/assets/materials/decalroad/asphalt/m_asphalt_cracks/t_asphalt_cracks_02_ao.data.dds",
                    "baseColorFactor": [0.55, 0.54, 0.52, 0.70],
                    "baseColorMap": "/assets/materials/decalroad/asphalt/m_asphalt_cracks/t_asphalt_cracks_02_b.color.dds",
                    "metallicFactor": 0.0,
                    "normalMap": "/assets/materials/decalroad/asphalt/m_asphalt_cracks/t_asphalt_cracks_02_nm.normal.dds",
                    "opacityFactor": 0.78,
                    "opacityMap": "/assets/materials/decalroad/asphalt/m_asphalt_cracks/t_asphalt_cracks_02_o.data.dds",
                    "roughnessFactor": 0.88,
                    "roughnessMap": "/assets/materials/decalroad/asphalt/m_asphalt_cracks/t_asphalt_cracks_02_r.data.dds",
                },
                {},
                {},
                {},
            ],
            "alphaRef": 0,
            "annotation": "ASPHALT",
            "castShadows": False,
            "groundType": "ASPHALT_OLD",
            "materialTag0": "RoadAndPath",
            "materialTag1": "beamng",
            "specularStrength0": "0",
            "translucent": True,
            "translucentZWrite": False,
            "version": 1.5,
        },
        "m_asphalt_patch_strip": {
            "name": "m_asphalt_patch_strip",
            "mapTo": "m_asphalt_patch_strip",
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", "m_asphalt_patch_strip"),
            "Stages": [
                {
                    "ambientOcclusionMap": "/assets/materials/decalroad/asphalt/AsphaltRoad_joint_01/t_asphalt_repair_joint_01_ao.data.dds",
                    "baseColorFactor": [0.62, 0.61, 0.59, 0.75],
                    "baseColorMap": "/assets/materials/decalroad/asphalt/AsphaltRoad_joint_01/t_asphalt_repair_joint_01_b.color.dds",
                    "metallicFactor": 0.0,
                    "normalMap": "/assets/materials/decalroad/asphalt/AsphaltRoad_joint_01/t_asphalt_repair_joint_01_nm.normal.dds",
                    "opacityFactor": 0.80,
                    "opacityMap": "/assets/materials/decalroad/asphalt/AsphaltRoad_joint_01/t_asphalt_repair_joint_01_o.data.dds",
                    "roughnessFactor": 0.72,
                    "roughnessMap": "/assets/materials/decalroad/asphalt/AsphaltRoad_joint_01/t_asphalt_repair_joint_01_r.data.dds",
                },
                {},
                {},
                {},
            ],
            "alphaRef": 0,
            "annotation": "ASPHALT",
            "castShadows": False,
            "groundType": "ASPHALT_OLD",
            "materialTag0": "RoadAndPath",
            "materialTag1": "beamng",
            "specularStrength0": "0",
            "translucent": True,
            "translucentZWrite": False,
            "version": 1.5,
        },
        "m_asphalt_variation_overlay": {
            "name": "m_asphalt_variation_overlay",
            "mapTo": "m_asphalt_variation_overlay",
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", "m_asphalt_variation_overlay"),
            "Stages": [
                {
                    "ambientOcclusionMap": "/assets/materials/decalroad/asphalt/AsphaltRoad_variation_01/t_asphalt_variation_01_ao.data.dds",
                    "baseColorFactor": [0.74, 0.74, 0.73, 0.52],
                    "baseColorMap": "/assets/materials/decalroad/asphalt/AsphaltRoad_variation_01/t_asphalt_variation_01_b.color.dds",
                    "metallicFactor": 0.0,
                    "normalMap": "/assets/materials/decalroad/asphalt/AsphaltRoad_variation_01/t_asphalt_variation_01_nm.normal.dds",
                    "opacityFactor": 0.50,
                    "opacityMap": "/assets/materials/decalroad/asphalt/AsphaltRoad_variation_01/t_asphalt_variation_01_o.data.dds",
                    "roughnessFactor": 0.88,
                    "roughnessMap": "/assets/materials/decalroad/asphalt/AsphaltRoad_variation_01/t_asphalt_variation_01_r.data.dds",
                },
                {},
                {},
                {},
            ],
            "alphaRef": 0,
            "annotation": "ASPHALT",
            "castShadows": False,
            "groundType": "ASPHALT_OLD",
            "materialTag0": "RoadAndPath",
            "materialTag1": "beamng",
            "specularStrength0": "0",
            "translucent": True,
            "translucentZWrite": False,
            "version": 1.5,
        },
        "m_asphalt_damaged_overlay": {
            "name": "m_asphalt_damaged_overlay",
            "mapTo": "m_asphalt_damaged_overlay",
            "class": "Material",
            "persistentId": stable_uuid(level_id, "Material", "m_asphalt_damaged_overlay"),
            "Stages": [
                {
                    "ambientOcclusionMap": "/assets/materials/decalroad/asphalt/m_asphalt_damaged_01/t_asphalt_damaged_01_ao.data.dds",
                    "baseColorFactor": [0.70, 0.70, 0.69, 0.64],
                    "baseColorMap": "/assets/materials/decalroad/asphalt/m_asphalt_damaged_01/t_asphalt_damaged_01_b.color.dds",
                    "metallicFactor": 0.0,
                    "normalMap": "/assets/materials/decalroad/asphalt/m_asphalt_damaged_01/t_asphalt_damaged_01_nm.normal.dds",
                    "opacityFactor": 0.62,
                    "opacityMap": "/assets/materials/decalroad/asphalt/m_asphalt_damaged_01/t_asphalt_damaged_01_o.data.dds",
                    "roughnessFactor": 0.90,
                    "roughnessMap": "/assets/materials/decalroad/asphalt/m_asphalt_damaged_01/t_asphalt_damaged_01_r.data.dds",
                },
                {},
                {},
                {},
            ],
            "alphaRef": 0,
            "annotation": "ASPHALT",
            "castShadows": False,
            "groundType": "ASPHALT_OLD",
            "materialTag0": "RoadAndPath",
            "materialTag1": "beamng",
            "specularStrength0": "0",
            "translucent": True,
            "translucentZWrite": False,
            "version": 1.5,
        },
    }

    # Add deep-copied aliases matching common game material names
    for alias_name, source_name in (
        ("AsphaltRoad_variation_two_way", "road_asphalt_2lane"),
        ("line_white", "m_line_white"),
        ("line_white_discontinue", "m_line_white_discontinue"),
        ("line_yellow", "m_line_yellow"),
        ("line_yellow_double", "m_line_yellow_double"),
    ):
        materials[alias_name] = _alias_material(materials[source_name], alias_name, level_id)

    # Russian GOST R 51256 / 52289 procedural marking materials
    for mat_name, tex_stem, annotation in _GOST_MARKING_SPECS:
        materials[mat_name] = _build_gost_marking_material(level_id, mat_name, tex_stem, annotation)

    materials["m_line_white_1_11"] = _alias_material(
        materials["m_line_white_1_11_forward"], "m_line_white_1_11", level_id
    )

    return materials


_GOST_WHITE_RGB = (214, 211, 204)  # Realistic weathered matte thermoplastic off-white
_GOST_YELLOW_RGB = (206, 158, 54)  # Desaturated weathered Russian ochre-yellow road paint
_GOST_ASPHALT_GAP_RGB = (102, 100, 96)  # Medium weathered grey asphalt RGB in unpainted gaps prevents dark/white mip bleed

_GOST_MARKING_SPECS: tuple[tuple[str, str, str], ...] = (
    ("m_line_white_double", "t_gost_1_3_double", "SOLID_LINE"),
    ("m_line_white_approach", "t_gost_1_6_approach", "DASHED_LINE"),
    ("m_line_white_1_11_forward", "t_gost_1_11_forward", "SOLID_LINE"),
    ("m_line_white_1_11_backward", "t_gost_1_11_backward", "SOLID_LINE"),
    ("m_marking_bus_A", "t_gost_1_23_1_bus_a", "ROAD_MARKING"),
    ("m_marking_stopline", "t_gost_1_12_stopline", "SOLID_LINE"),
    ("m_marking_yield_triangles", "t_gost_1_13_yield", "ROAD_MARKING"),
    ("m_marking_zebra_white", "t_gost_1_14_zebra_white", "ROAD_MARKING"),
    ("m_marking_zebra_bicolour", "t_gost_1_14_zebra_bicolour", "ROAD_MARKING"),
    ("m_marking_island_hatch", "t_gost_1_16_hatch", "ROAD_MARKING"),
    ("m_marking_arrow_straight", "t_gost_1_18_straight", "ROAD_MARKING"),
    ("m_marking_arrow_left", "t_gost_1_18_left", "ROAD_MARKING"),
    ("m_marking_arrow_right", "t_gost_1_18_right", "ROAD_MARKING"),
    ("m_marking_arrow_straight_left", "t_gost_1_18_straight_left", "ROAD_MARKING"),
    ("m_marking_arrow_straight_right", "t_gost_1_18_straight_right", "ROAD_MARKING"),
    ("m_marking_arrow_left_right", "t_gost_1_18_left_right", "ROAD_MARKING"),
)


def _build_gost_marking_material(
    level_id: str,
    mat_name: str,
    tex_stem: str,
    annotation: str,
) -> dict[str, Any]:
    """Build a BeamNG DecalRoad material referencing synthesized GOST PNG maps."""
    tex_root = f"/levels/{level_id}/art/road"
    return {
        "name": mat_name,
        "mapTo": mat_name,
        "class": "Material",
        "persistentId": stable_uuid(level_id, "Material", mat_name),
        "Stages": [
            {
                "ambientOcclusionMap": "/assets/materials/decalroad/lines/chalk_marking/t_line_white_ao.data.dds",
                "baseColorFactor": [0.885, 0.882, 0.858, 0.90],
                "baseColorMap": f"{tex_root}/{tex_stem}_b.png",
                "metallicFactor": 0.0,
                "normalMap": "/assets/materials/decalroad/lines/line_white/t_line_white_nm.normal.dds",
                "opacityFactor": 0.86,
                "opacityMap": f"{tex_root}/{tex_stem}_o.png",
                "roughnessFactor": 0.94,
                "specular": [0.02, 0.02, 0.02, 1.0],
            },
            {},
            {},
            {},
        ],
        "alphaRef": 96,
        "annotation": annotation,
        "castShadows": False,
        "groundType": "ASPHALT",
        "materialTag0": "RoadAndPath",
        "materialTag1": "beamng",
        "specularStrength0": "0",
        "translucent": True,
        "translucentZWrite": True,
        "version": 1.5,
    }


def _apply_paint_wear(
    color_rgb: np.ndarray,
    alpha_mask: np.ndarray,
    seed_key: str,
) -> tuple[Image.Image, Image.Image]:
    """Apply realistic deterministic asphalt grain, tire-scuff wear & chipping to paint masks."""
    rng = np.random.default_rng(zlib.crc32(seed_key.encode("utf-8")) & 0xFFFFFFFF)
    h, w = alpha_mask.shape
    mask_f = alpha_mask.astype(np.float32) / 255.0

    # Apply stronger asphalt grain & tire-scuff wear on wide painted markings (zebras, arrows, stoplines)
    # while keeping narrow longitudinal lines crisply readable (continuous min alpha > 150).
    is_wide_marking = any(k in seed_key for k in ("zebra", "stopline", "hatch", "1_18_", "bus_a"))
    fine_std = 0.09 if is_wide_marking else 0.055
    coarse_lo = -0.14 if is_wide_marking else -0.08
    base_alpha = 0.87 if is_wide_marking else 0.92
    fine = rng.normal(0.0, fine_std, size=(h, w)).astype(np.float32)
    coarse_h, coarse_w = max(4, h // 8), max(4, w // 8)
    coarse = rng.uniform(coarse_lo, 0.06, size=(coarse_h, coarse_w)).astype(np.float32)
    coarse_up = np.asarray(
        Image.fromarray(((coarse + 0.16) * 800.0).clip(0, 255).astype(np.uint8), mode="L").resize(
            (w, h), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    ) / 800.0 - 0.16

    scuff = np.zeros((h, w), dtype=np.float32)
    if is_wide_marking:
        xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        # Two subtle tire track bands across tile + light rubber streaks
        track_env = (
            np.exp(-((xs - 0.30) / 0.12) ** 2) + np.exp(-((xs - 0.72) / 0.12) ** 2)
        )
        scuff = -0.10 * track_env

    alpha_mod = np.clip(mask_f * (base_alpha + fine + coarse_up + scuff), 0.0, 1.0)
    # Zero out tiny stray values outside paint
    alpha_mod[mask_f < 0.05] = 0.0
    alpha_u8 = np.rint(alpha_mod * 255.0).astype(np.uint8)

    # Darken scuffed/aggregate-pitted paint subtly toward weathered asphalt dust
    val_jitter = rng.integers(-10, 8, size=(h, w, 1), dtype=np.int16)
    scuff_darken = (scuff * 165.0).astype(np.int16)[..., None]
    rgb_worn = np.clip(color_rgb.astype(np.int16) + val_jitter + scuff_darken, 0, 255).astype(np.uint8)
    # Fill unpainted transparent gap pixels with neutral dark asphalt RGB so GPU mipmapping
    # at oblique driver angles never bleeds white across 1.3 double-solid center gaps or dashes.
    unpainted = mask_f < 0.05
    if np.any(unpainted):
        rgb_worn[unpainted] = np.asarray(_GOST_ASPHALT_GAP_RGB, dtype=np.uint8)
    rgba = np.dstack((rgb_worn, alpha_u8))
    return Image.fromarray(rgba, mode="RGBA"), Image.fromarray(alpha_u8, mode="L")


def _new_canvas(w: int, h: int, scale: int = 2) -> tuple[Image.Image, Image.Image, ImageDraw.ImageDraw, ImageDraw.ImageDraw]:
    """Create supersampled RGB color and grayscale opacity canvases."""
    rgb_img = Image.new("RGB", (w * scale, h * scale), _GOST_WHITE_RGB)
    mask_img = Image.new("L", (w * scale, h * scale), 0)
    return rgb_img, mask_img, ImageDraw.Draw(rgb_img), ImageDraw.Draw(mask_img)


def _downsample_canvas(rgb_img: Image.Image, mask_img: Image.Image, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    rgb_ds = rgb_img.resize((w, h), Image.Resampling.LANCZOS)
    mask_ds = mask_img.resize((w, h), Image.Resampling.LANCZOS)
    return np.asarray(rgb_ds, dtype=np.uint8), np.asarray(mask_ds, dtype=np.uint8)


def _draw_arrow_polys(
    draw_m: ImageDraw.ImageDraw,
    w: int,
    h: int,
    kind: str,
) -> None:
    """Draw GOST 1.18 arrow silhouette aligned with live-verified BeamNG DecalRoad UV.

    Empirically verified on live BeamNG 0.40.6.0 ``DecalRoad`` screenshots
    (``ivanovo_city_slice`` poses ``01`` and ``06``):
    - Longitudinal V-axis: ``nodes[0] -> nodes[1]`` maps bottom-to-top on the PNG
      (``y = h`` at ``nodes[0]`` -> ``y = 0`` at ``nodes[1]``).
    - Lateral U-axis is NON-mirrored relative to viewer travel: ``u = 0`` (PNG left,
      ``x < 0.5 * w``) maps to the **LEFT** side of travel, and ``u = 1`` (PNG
      right, ``x > 0.5 * w``) maps to the **RIGHT** side of travel.
    """
    cx = w * 0.50
    hw_stem = w * 0.085
    y_tail = h * 0.92
    y_tip = h * 0.08

    # Base vertical stem (tail at bottom y=0.92*h -> head at top y=0.08*h)
    if "straight" in kind:
        draw_m.rectangle([cx - hw_stem, h * 0.28, cx + hw_stem, y_tail], fill=255)
        draw_m.polygon(
            [
                (cx - w * 0.24, h * 0.32),
                (cx + w * 0.24, h * 0.32),
                (cx, y_tip),
            ],
            fill=255,
        )
    else:
        draw_m.rectangle([cx - hw_stem, h * 0.44, cx + hw_stem, y_tail], fill=255)

    for side in ("left", "right"):
        if side not in kind:
            continue
        # Live-verified non-mirrored U-axis: world left -> u=0 (-x, PNG left); world right -> u=1 (+x, PNG right).
        sgn = -1.0 if side == "left" else 1.0
        # Turn branch curving forward (upward toward y=0) & outward toward x=0 (left) or x=w (right)
        tip_x = cx + sgn * w * 0.42
        tip_y = h * 0.34 if "straight" in kind else h * 0.24
        neck_x = cx + sgn * w * 0.23
        neck_y = h * 0.46 if "straight" in kind else h * 0.38
        stem_y0 = h * 0.66 if "straight" in kind else h * 0.62
        stem_y1 = h * 0.50 if "straight" in kind else h * 0.44
        # Branch arm
        draw_m.polygon(
            [
                (cx, stem_y0),
                (cx, stem_y1),
                (neck_x, neck_y - h * 0.05),
                (neck_x, neck_y + h * 0.05),
            ],
            fill=255,
        )
        # Turn arrowhead
        perp_x = -sgn * w * 0.03
        head_back_x = neck_x - sgn * w * 0.02
        draw_m.polygon(
            [
                (head_back_x + perp_x, tip_y - h * 0.10),
                (head_back_x + perp_x, tip_y + h * 0.14),
                (tip_x, tip_y),
            ],
            fill=255,
        )


def _synthesize_gost_texture(tex_stem: str) -> tuple[Image.Image, Image.Image]:
    """Deterministically synthesize ``(base_rgba, opacity_l)`` for one GOST texture."""
    if tex_stem == "t_gost_1_3_double":
        w, h = 128, 256
        rgb_img, mask_img, _, dm = _new_canvas(w, h)
        sw, sh = w * 2, h * 2
        # Crisp high-contrast GOST 1.3 double solid: 26% left band, 40% dark asphalt gap (~16 cm),
        # 26% right band so the two parallel lines stay unmistakably distinct at oblique eye distance.
        dm.rectangle([int(sw * 0.04), 0, int(sw * 0.30), sh], fill=255)
        dm.rectangle([int(sw * 0.70), 0, int(sw * 0.96), sh], fill=255)
    elif tex_stem == "t_gost_1_6_approach":
        w, h = 64, 256
        rgb_img, mask_img, _, dm = _new_canvas(w, h)
        sw, sh = w * 2, h * 2
        # 3:1 stroke-to-gap ratio
        dm.rectangle([int(sw * 0.16), 0, int(sw * 0.84), int(sh * 0.75)], fill=255)
    elif tex_stem in {"t_gost_1_11_forward", "t_gost_1_11_backward"}:
        w, h = 128, 256
        rgb_img, mask_img, _, dm = _new_canvas(w, h)
        sw, sh = w * 2, h * 2
        # Live-verified non-mirrored U-axis: forward traffic drives on right-of-travel -> u=1 (PNG right 0.60..0.92);
        # backward traffic drives on left-of-travel -> u=0 (PNG left 0.08..0.40).
        solid_box = (int(sw * 0.60), int(sw * 0.92)) if tex_stem.endswith("forward") else (int(sw * 0.08), int(sw * 0.40))
        dash_box = (int(sw * 0.08), int(sw * 0.40)) if tex_stem.endswith("forward") else (int(sw * 0.60), int(sw * 0.92))
        dm.rectangle([solid_box[0], 0, solid_box[1], sh], fill=255)
        dm.rectangle([dash_box[0], int(sh * 0.05), dash_box[1], int(sh * 0.40)], fill=255)
        dm.rectangle([dash_box[0], int(sh * 0.55), dash_box[1], int(sh * 0.90)], fill=255)
    elif tex_stem == "t_gost_1_12_stopline":
        w, h = 128, 128
        rgb_img, mask_img, _, dm = _new_canvas(w, h)
        sw, sh = w * 2, h * 2
        dm.rectangle([int(sw * 0.04), 0, int(sw * 0.96), sh], fill=255)
    elif tex_stem == "t_gost_1_13_yield":
        w, h = 128, 128
        rgb_img, mask_img, _, dm = _new_canvas(w, h)
        sw, sh = w * 2, h * 2
        # Transverse yield ribbon runs right-of-heading -> left-of-heading (T_ribbon = left_normal).
        # Under BeamNG's live-verified non-mirrored U-axis, u=0 (PNG left) = LEFT of T_ribbon = -heading (approaching driver),
        # and u=1 (PNG right) = RIGHT of T_ribbon = +heading (junction side).
        # GOST 1.13 triangles point back at approaching drivers: bases at u=1 (x=0.94*sw), tips at u=0 (x=0.06*sw).
        for y0, y1 in ((0.06, 0.44), (0.56, 0.94)):
            ym = 0.5 * (y0 + y1)
            dm.polygon(
                [
                    (int(sw * 0.94), int(sh * y0)),
                    (int(sw * 0.94), int(sh * y1)),
                    (int(sw * 0.06), int(sh * ym)),
                ],
                fill=255,
            )
    elif tex_stem == "t_gost_1_14_zebra_white":
        w, h = 128, 256
        rgb_img, mask_img, _, dm = _new_canvas(w, h)
        sw, sh = w * 2, h * 2
        dm.rectangle([int(sw * 0.04), int(sh * 0.04), int(sw * 0.96), int(sh * 0.48)], fill=255)
    elif tex_stem == "t_gost_1_14_zebra_bicolour":
        w, h = 128, 512
        rgb_img, mask_img, dc, dm = _new_canvas(w, h)
        sw, sh = w * 2, h * 2
        # Alternating white and high-visibility yellow zebra bars
        dm.rectangle([int(sw * 0.04), int(sh * 0.02), int(sw * 0.96), int(sh * 0.24)], fill=255)
        dc.rectangle([0, int(sh * 0.45), sw, int(sh * 0.85)], fill=_GOST_YELLOW_RGB)
        dm.rectangle([int(sw * 0.04), int(sh * 0.52), int(sw * 0.96), int(sh * 0.74)], fill=255)
    elif tex_stem == "t_gost_1_16_hatch":
        w, h = 256, 256
        rgb_img, mask_img, _, dm = _new_canvas(w, h)
        sw, sh = w * 2, h * 2
        # Seamless 45-degree diagonal hatch stripes across periodic tile
        stripe_w = int(sw * 0.14)
        for offset in range(-sh, sw + sh, int(sw * 0.5)):
            dm.polygon(
                [
                    (offset, 0),
                    (offset + stripe_w, 0),
                    (offset + stripe_w - sh, sh),
                    (offset - sh, sh),
                ],
                fill=255,
            )
    elif tex_stem == "t_gost_1_23_1_bus_a":
        w, h = 128, 256
        rgb_img, mask_img, _, dm = _new_canvas(w, h)
        sw, sh = w * 2, h * 2
        # Bold horizontally-symmetric Cyrillic 'А' aligned with live-verified non-mirrored U-axis, upright for approaching driver:
        # BeamNG maps nodes[0] (near driver) -> bottom (y=0.88*sh), nodes[1] (ahead) -> top (y=0.12*sh)
        dm.polygon(
            [
                (int(sw * 0.18), int(sh * 0.88)),
                (int(sw * 0.34), int(sh * 0.88)),
                (int(sw * 0.56), int(sh * 0.12)),
                (int(sw * 0.44), int(sh * 0.12)),
            ],
            fill=255,
        )
        dm.polygon(
            [
                (int(sw * 0.66), int(sh * 0.88)),
                (int(sw * 0.82), int(sh * 0.88)),
                (int(sw * 0.56), int(sh * 0.12)),
                (int(sw * 0.44), int(sh * 0.12)),
            ],
            fill=255,
        )
        dm.rectangle([int(sw * 0.28), int(sh * 0.52), int(sw * 0.72), int(sh * 0.64)], fill=255)
    elif tex_stem.startswith("t_gost_1_18_"):
        w, h = 128, 512
        rgb_img, mask_img, _, dm = _new_canvas(w, h)
        _draw_arrow_polys(dm, w * 2, h * 2, tex_stem.removeprefix("t_gost_1_18_"))
    else:  # pragma: no cover - defensive fallback
        w, h = 64, 64
        rgb_img, mask_img, _, dm = _new_canvas(w, h)
        dm.rectangle([0, 0, w * 2, h * 2], fill=255)

    color_arr, mask_arr = _downsample_canvas(rgb_img, mask_img, w, h)
    return _apply_paint_wear(color_arr, mask_arr, tex_stem)


@lru_cache(maxsize=32)
def _gost_marking_png_bytes(tex_stem: str) -> tuple[bytes, bytes]:
    """Synthesize and cache deterministic ``(base_png, opacity_png)`` bytes."""
    from ivanovo2beam.roads._raster import CompatImage, _encode_png

    rgba_img, opacity_img = _synthesize_gost_texture(tex_stem)
    if isinstance(rgba_img, CompatImage):
        b_bytes = _encode_png(rgba_img._data, rgba_img.mode)
    else:
        buf = io.BytesIO()
        rgba_img.save(buf, format="PNG")
        b_bytes = buf.getvalue()
    if isinstance(opacity_img, CompatImage):
        o_bytes = _encode_png(opacity_img._data, opacity_img.mode)
    else:
        buf = io.BytesIO()
        opacity_img.save(buf, format="PNG")
        o_bytes = buf.getvalue()
    return b_bytes, o_bytes


def write_gost_marking_textures(level_dir: Path) -> list[Path]:
    """Synthesize and write GOST marking PNGs under ``art/road/``.

    Args:
        level_dir: Root directory of the level.

    Returns:
        Sorted list of written texture file paths.
    """
    road_dir = level_dir / "art" / "road"
    road_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    seen_stems: set[str] = set()
    for _, tex_stem, _ in _GOST_MARKING_SPECS:
        if tex_stem in seen_stems:
            continue
        seen_stems.add(tex_stem)
        b_bytes, o_bytes = _gost_marking_png_bytes(tex_stem)
        base_path = road_dir / f"{tex_stem}_b.png"
        op_path = road_dir / f"{tex_stem}_o.png"
        base_path.write_bytes(b_bytes)
        op_path.write_bytes(o_bytes)
        written.extend((base_path, op_path))
    return written


def write_road_materials(level_dir: Path, level_id: str) -> list[Path]:
    """Write road materials to ``art/road/main.materials.json`` and GOST PNGs.

    Args:
        level_dir: Root directory of the level.
        level_id: Level identifier.

    Returns:
        List containing the written ``main.materials.json`` path.
    """
    write_gost_marking_textures(level_dir)
    materials = build_road_materials_json(level_id)
    text = json.dumps(materials, indent=2, ensure_ascii=False) + "\n"

    road_mat_path = level_dir / "art" / "road" / "main.materials.json"
    road_mat_path.parent.mkdir(parents=True, exist_ok=True)
    road_mat_path.write_text(text, encoding="utf-8")
    return [road_mat_path]
