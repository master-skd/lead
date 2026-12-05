"""Per-ability / per-scenario breakdown of Bench2Drive closed-loop results for several runs.

Reproduces the scoring of 3rd_party/Bench2Drive/tools/ability_benchmark.py without a running
CARLA server: Traffic_Signs needs, per route, the route completion at which the ego passes
the first junction. That only depends on the route, so it is computed once with CARLA and cached.

Step 1 (once, on a machine with CARLA; start a server first, e.g. bash scripts/start_carla.sh 2000):
    PYTHONPATH=$CARLA_ROOT/PythonAPI/carla:$PYTHONPATH python scripts/b2d_ability_breakdown.py \
        --compute-junctions --port 2000

Step 2 (anywhere, no CARLA):
    python scripts/b2d_ability_breakdown.py \
        --run LEAD=outputs/local_evaluation_posttrain \
        --run noQwen=outputs/local_evaluation_p8_noqwen_full_posttrain \
        --run P8=outputs/local_evaluation_p8_hidden_full_posttrain

A run dir may hold <route>/checkpoint_endpoint.json (eval_bench2drive_local.sh output) or
flat <route>.json files (collected b2d_<tag> dirs).
"""

import argparse
import glob
import json
import os
import xml.etree.ElementTree as ET

ROUTES_DIR = "data/benchmark_routes/bench2drive"
JUNCTION_CACHE = "data/benchmark_routes/bench2drive_junction_completion.json"

# Copied verbatim from 3rd_party/Bench2Drive/tools/ability_benchmark.py.
ABILITY = {
    "Overtaking": ['Accident', 'AccidentTwoWays', 'ConstructionObstacle', 'ConstructionObstacleTwoWays', 'HazardAtSideLaneTwoWays', 'HazardAtSideLane', 'ParkedObstacleTwoWays', 'ParkedObstacle', 'VehicleOpensDoorTwoWays'],
    "Merging": ['CrossingBicycleFlow', 'EnterActorFlow', 'HighwayExit', 'InterurbanActorFlow', 'HighwayCutIn', 'InterurbanAdvancedActorFlow', 'MergerIntoSlowTrafficV2', 'MergerIntoSlowTraffic', 'NonSignalizedJunctionLeftTurn', 'NonSignalizedJunctionRightTurn', 'NonSignalizedJunctionLeftTurnEnterFlow', 'ParkingExit', 'SequentialLaneChange', 'SignalizedJunctionLeftTurn', 'SignalizedJunctionRightTurn', 'SignalizedJunctionLeftTurnEnterFlow'],
    "Emergency_Brake": ['BlockedIntersection', 'DynamicObjectCrossing', 'HardBreakRoute', 'OppositeVehicleTakingPriority', 'OppositeVehicleRunningRedLight', 'ParkingCutIn', 'PedestrianCrossing', 'ParkingCrossingPedestrian', 'StaticCutIn', 'VehicleTurningRoute', 'VehicleTurningRoutePedestrian', 'ControlLoss'],
    "Give_Way": ['InvadingTurn', 'YieldToEmergencyVehicle'],
    "Traffic_Signs": ['BlockedIntersection', 'OppositeVehicleTakingPriority', 'OppositeVehicleRunningRedLight', 'PedestrianCrossing', 'VehicleTurningRoute', 'VehicleTurningRoutePedestrian', 'EnterActorFlow', 'CrossingBicycleFlow', 'NonSignalizedJunctionLeftTurn', 'NonSignalizedJunctionRightTurn', 'NonSignalizedJunctionLeftTurnEnterFlow', 'OppositeVehicleTakingPriority', 'OppositeVehicleRunningRedLight', 'PedestrianCrossing', 'SignalizedJunctionLeftTurn', 'SignalizedJunctionRightTurn', 'SignalizedJunctionLeftTurnEnterFlow', 'T_Junction', 'VanillaNonSignalizedTurn', 'VanillaSignalizedTurnEncounterGreenLight', 'VanillaSignalizedTurnEncounterRedLight', 'VanillaNonSignalizedTurnEncounterStopsign', 'VehicleTurningRoute', 'VehicleTurningRoutePedestrian'],
}


def load_routes() -> dict[str, ET.Element]:
    """Returns route id -> <route> element for the 220 Bench2Drive routes."""
    routes = {}
    for path in sorted(glob.glob(f"{ROUTES_DIR}/*.xml")):
        route = ET.parse(path).getroot().find("route")
        routes[route.get("id")] = route
    return routes


def compute_junctions(routes: dict[str, ET.Element], host: str, port: int) -> None:
    """Writes, for every Traffic_Signs route, the completion fraction at which the ego passes the first junction (+8 wp)."""
    import carla
    from agents.navigation.global_route_planner import GlobalRoutePlanner

    client = carla.Client(host, port)
    client.set_timeout(300)
    town, grp, result = None, None, {}
    for route_id, route in sorted(routes.items(), key=lambda kv: kv[1].get("town")):
        if route.find("scenarios").find("scenario").get("type") not in ABILITY["Traffic_Signs"]:
            continue
        if route.get("town") != town:
            town = route.get("town")
            print("loading", town, flush=True)
            grp = GlobalRoutePlanner(client.load_world(town).get_map(), 1.0)
        locs = [carla.Location(float(p.get("x")), float(p.get("y")), float(p.get("z"))) for p in route.find("waypoints").findall("position")]
        wps = [wp for a, b in zip(locs[:-1], locs[1:], strict=True) for wp, _ in grp.trace_route(a, b)]
        count = next(i + 1 for i, wp in enumerate(wps) if wp.is_junction)
        result[route_id] = (count + 8) / len(wps)
    with open(JUNCTION_CACHE, "w") as f:
        json.dump(result, f, indent=1, sort_keys=True)
    print(f"wrote {len(result)} routes to {JUNCTION_CACHE}")


def load_records(run_dir: str) -> dict[str, dict]:
    """Returns route id -> leaderboard record for one run."""
    files = glob.glob(f"{run_dir}/*/checkpoint_endpoint.json") + [p for p in glob.glob(f"{run_dir}/*.json") if not p.endswith("merged.json")]
    records = {}
    for path in files:
        for rec in json.load(open(path))["_checkpoint"]["records"]:
            records[rec["route_id"].split("_")[1]] = rec
    return records


def is_success(rec: dict) -> bool:
    """Bench2Drive success: completed and no infraction other than min speed."""
    return rec["status"] in ("Completed", "Perfect") and not any(len(v) > 0 for k, v in rec["infractions"].items() if k != "min_speed_infractions")


def ability_scores(routes: dict[str, ET.Element], records: dict[str, dict], junctions: dict[str, float]) -> dict[str, tuple[float, float, int]]:
    """Returns ability -> (official success rate, mean DS over its routes, #routes); missing routes count as DS 0."""
    out = {}
    for ability, scenarios in ABILITY.items():
        hits, total, ds = 0, 0, []
        for route_id, route in routes.items():
            if route.find("scenarios").find("scenario").get("type") not in scenarios:
                continue
            rec = records.get(route_id)
            ds.append(rec["scores"]["score_composed"] if rec else 0.0)
            if rec is None:  # official script skips crashed routes entirely
                continue
            hits += is_success(rec)
            total += 1
            if ability == "Traffic_Signs":  # official script adds a second, junction-based entry for these routes
                passed = rec["scores"]["score_route"] / 100.0 > junctions[route_id]
                hits += passed and not rec["infractions"]["stop_infraction"] and not rec["infractions"]["red_light"]
                total += 1
        out[ability] = (hits / total, sum(ds) / len(ds), len(ds))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", default=[], help="NAME=DIR, repeatable; first run is the reference for deltas")
    parser.add_argument("--compute-junctions", action="store_true")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--out", default="outputs/b2d_ability_breakdown.json")
    args = parser.parse_args()

    routes = load_routes()
    if args.compute_junctions:
        compute_junctions(routes, args.host, args.port)
        return

    junctions = json.load(open(JUNCTION_CACHE))
    runs = dict(r.split("=", 1) for r in args.run)
    records = {name: load_records(d) for name, d in runs.items()}
    names = list(runs)
    scenario_of = {rid: r.find("scenarios").find("scenario").get("type") for rid, r in routes.items()}

    print("== overall")
    for name in names:
        recs = records[name]
        missing = sorted(set(routes) - set(recs))
        ds = sum(r["scores"]["score_composed"] for r in recs.values()) / len(routes)
        sr = sum(is_success(r) for r in recs.values()) / len(routes)
        print(f"{name:>10}: DS {ds:6.2f}  SR {sr:6.2%}  routes {len(recs)}/220  missing {missing}")

    abilities = {name: ability_scores(routes, records[name], junctions) for name in names}
    print("\n== ability success rate (official B2D) / mean DS")
    print(f"{'ability':<16}{'n':>4}" + "".join(f"{n:>20}" for n in names))
    for ability in [*ABILITY, "mean"]:
        if ability == "mean":
            row = {n: (sum(v[0] for v in abilities[n].values()) / 5, sum(v[1] for v in abilities[n].values()) / 5) for n in names}
            count = ""
        else:
            row = {n: abilities[n][ability][:2] for n in names}
            count = abilities[names[0]][ability][2]
        print(f"{ability:<16}{count:>4}" + "".join(f"{row[n][0]:>11.2%} /{row[n][1]:6.1f}" for n in names))

    print("\n== per scenario mean DS (5 routes each), sorted by last-run minus first-run delta")
    per_scn = {}
    for scn in sorted(set(scenario_of.values())):
        ids = [rid for rid, s in scenario_of.items() if s == scn]
        per_scn[scn] = {n: sum(records[n][i]["scores"]["score_composed"] if i in records[n] else 0.0 for i in ids) / len(ids) for n in names}
    ordered = sorted(per_scn, key=lambda s: per_scn[s][names[-1]] - per_scn[s][names[0]])
    print(f"{'scenario':<44}" + "".join(f"{n:>10}" for n in names) + f"{'delta':>9}")
    for scn in ordered:
        v = per_scn[scn]
        print(f"{scn:<44}" + "".join(f"{v[n]:>10.1f}" for n in names) + f"{v[names[-1]] - v[names[0]]:>+9.1f}")

    print("\n== infraction counts (summed over routes)")
    kinds = sorted({k for n in names for r in records[n].values() for k in r["infractions"]})
    print(f"{'infraction':<38}" + "".join(f"{n:>10}" for n in names))
    for k in kinds:
        print(f"{k:<38}" + "".join(f"{sum(len(r['infractions'][k]) for r in records[n].values()):>10}" for n in names))

    with open(args.out, "w") as f:
        json.dump({"runs": runs, "abilities": abilities, "per_scenario": per_scn}, f, indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
