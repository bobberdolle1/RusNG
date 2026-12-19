"""Generate local gitignored CCD asset manifest & config for RusNG hybrid builds.

Scans a local City Car Driving ``export/`` directory for verified ``.n2`` assets
discovered in ``.scratch/ccd_full_inventory.md`` and writes:

- ``assets_external/ccd_ivanovo.yaml`` (gitignored)
- ``configs/local_ccd.yaml`` (gitignored)

NEVER copies proprietary CCD files into tracked repository directories.
Public RusNG builds remain 100% independent of CCD.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CCD_ROOT = Path(r"F:\SteamLibrary\steamapps\common\City Car Driving\export")
DEFAULT_MANIFEST_OUT = Path("assets_external/ccd_ivanovo.yaml")
DEFAULT_CONFIG_OUT = Path("configs/local_ccd.yaml")
DEFAULT_CACHE_DIR = ".cache/external_assets"


@dataclass(frozen=True, slots=True)
class AssetSpec:
    """One candidate CCD asset role mapping."""

    asset_id: str
    rel_paths: tuple[str, ...]
    category: str
    mode: str = "osm_tag_rule"
    osm_selector: dict[str, str] | None = None
    building_role: str = ""
    road_prop_role: str = ""
    yaw_deg: float | str = 0.0
    collision_mode: str = "proxy_hull"
    skip_billboard_helpers: bool = False
    enabled: bool = True
    notes: str = ""


# Verified catalog from .scratch/ccd_full_inventory.md.
# NOTE: sign_1_34_2 and sign_1_34_3 intentionally use _lod1/_small to avoid
# stray 5-12 m outlier vertices in LOD0 .nvx2 meshes.
CCD_ASSET_SPECS: tuple[AssetSpec, ...] = (
    # --- PDD Signs & Overhead Gantries ---
    AssetSpec(
        "ccd_sign_1_34_1",
        ("gfxlib/universal/PDD_objects/sign_1_34_1_(1).n2",),
        category="prop",
        road_prop_role="sign_1_34_1",
        collision_mode="none",
    ),
    AssetSpec(
        "ccd_sign_1_34_2",
        ("gfxlib/universal/PDD_objects/sign_1_34_2_(1)_lod1.n2",),
        category="prop",
        road_prop_role="sign_1_34_2",
        collision_mode="none",
        notes="Uses _lod1 to avoid stray 9.9 m LOD0 outlier vertex",
    ),
    AssetSpec(
        "ccd_sign_1_34_3",
        (
            "gfxlib/universal/PDD_objects/sign_1_34_3_(1)_small.n2",
            "gfxlib/universal/PDD_objects/sign_1_34_3_(1)_lod1.n2",
        ),
        category="prop",
        road_prop_role="sign_1_34_3",
        collision_mode="none",
        notes="Uses _small/_lod1 to avoid stray 11.9 m LOD0 outlier vertex",
    ),
    AssetSpec(
        "ccd_sign_2_1",
        ("gfxlib/universal/PDD_objects/sign_2_1.n2",),
        category="prop",
        road_prop_role="sign_2_1",
        collision_mode="none",
    ),
    AssetSpec(
        "ccd_sign_2_4",
        ("gfxlib/universal/PDD_objects/sign_2_4.n2",),
        category="prop",
        road_prop_role="sign_2_4",
        collision_mode="none",
    ),
    AssetSpec(
        "ccd_sign_2_5",
        ("gfxlib/universal/PDD_objects/sign_2_5.n2",),
        category="prop",
        road_prop_role="sign_2_5",
        collision_mode="none",
    ),
    AssetSpec(
        "ccd_sign_3_24_speed",
        (
            "gfxlib/universal/PDD_objects/sign_3_24_(40).n2",
            "gfxlib/universal/PDD_objects/sign_3_24_(60).n2",
            "gfxlib/universal/PDD_objects/sign_3_24_(80)_small.n2",
            "gfxlib/universal/PDD_objects/sign_3_24_(90).n2",
        ),
        category="prop",
        road_prop_role="sign_speed_limit",
        collision_mode="none",
    ),
    AssetSpec(
        "ccd_sign_5_19_crossing",
        (
            "gfxlib/universal/PDD_objects/sign_5_19_1.n2",
            "gfxlib/universal/PDD_objects/sign_5_19_1_(double).n2",
            "gfxlib/universal/PDD_objects/sign_5_19_2_(double).n2",
        ),
        category="prop",
        road_prop_role="sign_pedestrian_crossing",
        collision_mode="none",
    ),
    AssetSpec(
        "ccd_sign_6_4_parking",
        ("gfxlib/universal/PDD_objects/sign_6_4.n2",),
        category="prop",
        road_prop_role="sign_parking",
        collision_mode="none",
    ),
    AssetSpec(
        "ccd_overhead_gantries",
        (
            "gfxlib/universal/pointers/pointer_stolb_01.n2",
            "gfxlib/universal/pointers/pointer_stolb_02.n2",
            "gfxlib/universal/pointers/pointer_stolb_03.n2",
            "gfxlib/universal/pointers/pointer_stolb_05.n2",
        ),
        category="prop",
        road_prop_role="overhead_gantry",
        collision_mode="proxy_boxes",
    ),
    # --- Traffic Lights ---
    AssetSpec(
        "ccd_traffic_lights",
        (
            "gfxlib/universal/PDD_objects/svetofor_small.n2",
            "gfxlib/universal/PDD_objects/svetofor_left.n2",
            "gfxlib/universal/PDD_objects/svetofor_right.n2",
            "gfxlib/universal/PDD_objects/svetofor_pedestrian.n2",
        ),
        category="prop",
        osm_selector={"highway": "traffic_signals"},
        road_prop_role="traffic_light",
        collision_mode="none",
        skip_billboard_helpers=True,
    ),
    AssetSpec(
        "ccd_traffic_light_masts",
        (
            "gfxlib/universal/PDD_objects/svetofor_stolb_big.n2",
            "gfxlib/universal/PDD_objects/svetofor_stolb_simple.n2",
        ),
        category="prop",
        road_prop_role="traffic_light_mast",
        collision_mode="proxy_boxes",
    ),
    # --- Streetlights & Trolleybus / Tramway / Power Poles ---
    AssetSpec(
        "ccd_streetlights_urban",
        (
            "gfxlib/universal/stolb/stolb_single.n2",
            "gfxlib/universal/stolb/stolb_double.n2",
            "gfxlib/universal/stolb/stolb_quadro.n2",
        ),
        category="prop",
        road_prop_role="streetlight_urban",
        collision_mode="proxy_boxes",
        skip_billboard_helpers=True,
    ),
    AssetSpec(
        "ccd_streetlight_courtyard",
        ("gfxlib/universal/stolb/fonar_stolb_final.n2",),
        category="prop",
        road_prop_role="streetlight_courtyard",
        collision_mode="proxy_boxes",
        skip_billboard_helpers=True,
    ),
    AssetSpec(
        "ccd_streetlight_rural_wood",
        ("gfxlib/universal/stolb/stolb_wooden_single.n2",),
        category="prop",
        road_prop_role="streetlight_rural",
        collision_mode="proxy_boxes",
        skip_billboard_helpers=True,
    ),
    AssetSpec(
        "ccd_trolley_poles",
        (
            "gfxlib/universal/stolb/stolb_tramway_single_1.n2",
            "gfxlib/universal/stolb/stolb_tramway_double_1.n2",
        ),
        category="prop",
        road_prop_role="trolleybus_pole",
        collision_mode="proxy_boxes",
    ),
    AssetSpec(
        "ccd_power_pylon_lep",
        ("gfxlib/universal/industrial/LEP_200_4.n2",),
        category="landmark",
        osm_selector={"power": "tower"},
        road_prop_role="power_pylon",
        collision_mode="proxy_hull",
        enabled=False,
    ),
    # --- Railway Objects ---
    AssetSpec(
        "ccd_railway_barrier",
        ("gfxlib/universal/PDD_objects/shlagbaum_raiway.n2",),
        category="prop",
        osm_selector={"railway": "level_crossing"},
        road_prop_role="railway_barrier",
        collision_mode="proxy_boxes",
    ),
    AssetSpec(
        "ccd_railway_signal",
        ("gfxlib/universal/PDD_objects/svetofor_railway.n2",),
        category="prop",
        road_prop_role="railway_signal",
        collision_mode="proxy_boxes",
    ),
    AssetSpec(
        "ccd_railway_catenary",
        (
            "gfxlib/universal/stolb/railway_stolb_1.n2",
            "gfxlib/universal/stolb/railway_stolb_2.n2",
        ),
        category="prop",
        road_prop_role="railway_catenary",
        collision_mode="proxy_boxes",
    ),
    AssetSpec(
        "ccd_railway_fence",
        ("gfxlib/universal/barrier/railway_fence.n2",),
        category="prop",
        road_prop_role="railway_fence",
        collision_mode="proxy_boxes",
    ),
    AssetSpec(
        "ccd_railway_signs",
        (
            "gfxlib/universal/PDD_objects/sign_1_1.n2",
            "gfxlib/universal/PDD_objects/sign_1_2.n2",
            "gfxlib/universal/PDD_objects/sign_1_3_1.n2",
        ),
        category="prop",
        road_prop_role="railway_sign",
        collision_mode="none",
    ),
    AssetSpec(
        "ccd_railway_flatcar",
        (
            "gfxlib/universal/industrial/platforma.n2",
            "gfxlib/universal/industrial/platforma_1.n2",
        ),
        category="prop",
        road_prop_role="railway_flatcar",
        collision_mode="proxy_hull",
        enabled=False,
    ),
    # --- AZS Gas Stations ---
    AssetSpec(
        "ccd_azs_stations",
        (
            "gfxlib/universal/industrial/AZS_1_blue.n2",
            "gfxlib/universal/industrial/AZS_1_yellow.n2",
            "gfxlib/universal/industrial/AZS_old_1.n2",
            "gfxlib/universal/industrial/AZS_old_2.n2",
        ),
        category="building",
        osm_selector={"amenity": "fuel"},
        building_role="fuel",
        yaw_deg="auto_osm_obb",
        collision_mode="proxy_boxes",
    ),
    # --- Bus Stops ---
    AssetSpec(
        "ccd_bus_stops",
        (
            "gfxlib/universal/produce/bus_station_glas_02_final.n2",
            "gfxlib/universal/produce/bus_station_blue.n2",
        ),
        category="prop",
        osm_selector={"highway": "bus_stop"},
        road_prop_role="bus_stop",
        yaw_deg="road_inward",
        collision_mode="proxy_boxes",
    ),
    # --- Kiosks & Shops ---
    AssetSpec(
        "ccd_kiosks_shops",
        (
            "gfxlib/universal/produce/ProduceFood.n2",
            "gfxlib/universal/produce/Produce_food_02.n2",
            "gfxlib/universal/produce/B_produce_01_final.n2",
            "gfxlib/universal/produce/flower_shop_01_final.n2",
            "gfxlib/universal/produce/shop_1.n2",
            "gfxlib/universal/produce/shop_2.n2",
            "gfxlib/universal/produce/shop_3.n2",
        ),
        category="building",
        osm_selector={"shop": "kiosk"},
        building_role="kiosk",
        yaw_deg="auto_osm_obb",
        collision_mode="proxy_boxes",
    ),
    # --- Garages ---
    AssetSpec(
        "ccd_garages_brick",
        (
            "gfxlib/universal/industrial/garage_brick_6.n2",
            "gfxlib/universal/industrial/garage_brick_10.n2",
        ),
        category="building",
        osm_selector={"building": "garages"},
        building_role="garages",
        yaw_deg="auto_osm_obb",
        collision_mode="proxy_boxes",
    ),
    AssetSpec(
        "ccd_garages_metal",
        (
            "gfxlib/universal/industrial/garrage_green_1.n2",
            "gfxlib/universal/industrial/garrage_green_5.n2",
        ),
        category="building",
        osm_selector={"building": "garage"},
        building_role="garage",
        yaw_deg="auto_osm_obb",
        collision_mode="proxy_boxes",
    ),
    # --- Barriers & Road Hardware ---
    AssetSpec(
        "ccd_barriers",
        (
            "gfxlib/universal/barrier/barrier_black.n2",
            "gfxlib/universal/barrier/barrier_concrete.n2",
            "gfxlib/universal/barrier/barier_cosmos_small_01.n2",
        ),
        category="prop",
        road_prop_role="fence_barrier",
        collision_mode="proxy_boxes",
    ),
    AssetSpec(
        "ccd_speed_bump",
        ("gfxlib/universal/PDD_objects/speed_bump.n2",),
        category="prop",
        osm_selector={"traffic_calming": "bump"},
        road_prop_role="speed_bump",
        collision_mode="proxy_hull",
    ),
    # --- Landmarks & Residential Pools ---
    AssetSpec(
        "ccd_church_orthodox",
        ("gfxlib/locations/_location_UVAO/Church-modify01.n2",),
        category="landmark",
        osm_selector={"building": "church"},
        building_role="church",
        yaw_deg="auto_osm_obb",
        collision_mode="proxy_hull",
        enabled=False,
    ),
    AssetSpec(
        "ccd_residential_5_etazhka",
        ("gfxlib/locations/_location_VAO/5_etazhka_4_Violet.n2",),
        category="building",
        building_role="apartments_5f",
        yaw_deg="auto_osm_obb",
        collision_mode="proxy_boxes",
        enabled=False,
    ),
)


def build_ccd_manifest_dict(
    ccd_root: Path,
    *,
    season: str = "summer",
) -> tuple[dict[str, Any], list[str]]:
    """Build manifest dict containing only verified existing CCD assets.

    Returns ``(manifest_dict, missing_rel_paths)``.
    """
    assets_list: list[dict[str, Any]] = []
    missing_paths: list[str] = []

    for spec in CCD_ASSET_SPECS:
        found_exprs: list[str] = []
        for rel in spec.rel_paths:
            cand = ccd_root / rel
            if cand.is_file():
                found_exprs.append(f"${{ccd}}/{rel}")
            else:
                missing_paths.append(rel)
        if not found_exprs:
            continue

        placement: dict[str, Any] = {
            "mode": spec.mode,
            "yaw_deg": spec.yaw_deg,
            "dedupe_radius_m": 4.0,
        }
        if spec.osm_selector:
            placement["osm_selector"] = dict(spec.osm_selector)
            placement["osm_targets"] = ["node", "way"]
        if spec.building_role:
            placement["building_role"] = spec.building_role
        if spec.road_prop_role:
            placement["road_prop_role"] = spec.road_prop_role

        entry: dict[str, Any] = {
            "id": spec.asset_id,
            "source": found_exprs[0],
            "format": "ccd_n2",
            "license": "proprietary_local_only",
            "allow_redistribute": False,
            "author": "City Car Driving (local install only)",
            "category": spec.category,
            "enabled": spec.enabled,
            "optional": True,
            "placement": placement,
            "lod": {
                "enabled": True,
                "levels": [
                    {"name": "lod0", "detail_px": 90, "decimate_ratio": 1.0},
                    {"name": "lod1", "detail_px": 25, "decimate_ratio": 0.35},
                ],
                "null_detail_px": 3,
                "mesh_culling": True,
            },
            "collision": {"mode": spec.collision_mode, "max_triangles": 128},
            "materials": {
                "cook_bc7_dds": True,
                "season": season,
                "translucent_blend_op": "LerpAlpha",
                "skip_billboard_helpers": spec.skip_billboard_helpers,
            },
        }
        if len(found_exprs) > 1:
            entry["variants"] = found_exprs
        assets_list.append(entry)

    manifest: dict[str, Any] = {
        "version": 1,
        "sources": {
            "ccd": ccd_root.resolve().as_posix(),
        },
        "assets": assets_list,
    }
    return manifest, missing_paths


def build_local_config_dict(
    ccd_root: Path,
    manifest_path: Path,
    *,
    season: str = "summer",
    cache_dir: str = DEFAULT_CACHE_DIR,
) -> dict[str, Any]:
    """Build gitignored ``configs/local_ccd.yaml`` overlay dict."""
    return {
        "profile": "local_ccd_hybrid",
        "external_assets": {
            "enabled": True,
            "manifest": manifest_path.as_posix(),
            "ccd_root": ccd_root.resolve().as_posix(),
            "cache_dir": cache_dir,
            "season": season,
            "allow_redistribute": False,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Scan local CCD export dir and generate gitignored manifest & config."
    )
    parser.add_argument(
        "--ccd-root",
        type=Path,
        default=DEFAULT_CCD_ROOT,
        help="Path to City Car Driving export directory",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=DEFAULT_MANIFEST_OUT,
        help="Output YAML path for external asset manifest (gitignored)",
    )
    parser.add_argument(
        "--config-out",
        type=Path,
        default=DEFAULT_CONFIG_OUT,
        help="Output YAML path for local CCD config overlay (gitignored)",
    )
    parser.add_argument(
        "--season",
        choices=("summer", "autumn", "winter", "spring"),
        default="summer",
        help="Default seasonal DDS override selector",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and report counts without writing files",
    )
    args = parser.parse_args(argv)

    ccd_root: Path = args.ccd_root
    if not ccd_root.is_dir():
        print(f"CCD root not found (public build unaffected): {ccd_root}")
        return 1

    manifest_dict, missing = build_ccd_manifest_dict(ccd_root, season=args.season)
    config_dict = build_local_config_dict(ccd_root, args.manifest_out, season=args.season)

    asset_count = len(manifest_dict["assets"])
    variant_count = sum(len(a.get("variants") or [a["source"]]) for a in manifest_dict["assets"])
    print(
        f"Verified {asset_count} CCD asset groups ({variant_count} .n2 files); "
        f"{len(missing)} candidate paths missing."
    )
    if missing:
        for rel in missing[:20]:
            print(f"  missing: {rel}")

    if args.dry_run:
        return 0

    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.config_out.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# AUTO-GENERATED LOCAL FILE (GITIGNORED) — DO NOT COMMIT\n"
        "# Proprietary City Car Driving assets: allow_redistribute = false\n"
    )
    args.manifest_out.write_text(
        header + yaml.safe_dump(manifest_dict, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    args.config_out.write_text(
        header + yaml.safe_dump(config_dict, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(f"Wrote {args.manifest_out} and {args.config_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
