"""Portable pressure rollout and the published specialist routing rule."""
from collections import defaultdict
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import torch

from .full_dt_model import DENSE_TIMES_S, VariableTimeJuGNN


TIMES = np.asarray(DENSE_TIMES_S)
MODEL_KEYS = (
    "x", "edge_index", "edge_attr", "boundary_mask", "boundary_value", "cluster",
    "coarse_edge_index", "coarse_edge_attr", "coarse_descriptor", "coarse_valid",
    "prolong_index", "prolong_weight", "free_matrix", "fracture",
)
GRAPH_KEYS = (*MODEL_KEYS, "pos", "time_s")


def require(test, message):
    if not test:
        raise ValueError(message)


def read_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def relative_path(root, value):
    name = Path(value)
    path = (root / name).resolve()
    require(not name.is_absolute() and path.is_relative_to(root.resolve()), f"Invalid relative path: {value}")
    return path


def checked_bytes(path, digest):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == digest, f"SHA-256 mismatch: {path}")
    return raw


def load_archive(case_path, case, key, fields):
    name = case[key]
    path = relative_path(case_path.parent, name)
    raw = checked_bytes(path, case["sha256"][name])
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        if key == "graph_inputs":
            require("target" not in data.files, "Graph inputs and scoring labels must use separate files")
        return {field: data[field] for field in fields}


def pressure_conditions(case):
    values = case["pressures_absolute_pa"]
    high = float(values["injectionPressure"])
    low = float(values["producerPressure"])
    initial = float(values["initialPressure"])
    require(np.isfinite([high, low, initial]).all() and high > initial > low
            and initial == float(values["fractureInitialPressure"]), "Invalid fixed pressure conditions")
    return high, low, initial


def load_graph(case_path, case, config):
    graph = load_archive(case_path, case, "graph_inputs", GRAPH_KEYS)
    nodes = len(graph["x"])
    edge_index = graph["edge_index"]
    require(graph["x"].shape == (nodes, config["node_features"])
            and edge_index.ndim == 2 and edge_index.shape[0] == 2
            and graph["edge_attr"].shape == (edge_index.shape[1], config["edge_features"])
            and graph["pos"].shape == (nodes, 3), "Unexpected graph sizes")
    require(all(np.isfinite(value).all() for value in graph.values()), "Nonfinite graph inputs")
    require(np.array_equal(graph["time_s"], TIMES), "Expected the published 46-frame pressure timeline")

    free, fracture, boundary = (graph[key] for key in ("free_matrix", "fracture", "boundary_mask"))
    require(all(mask.dtype == np.bool_ and mask.shape == (nodes,) and mask.any()
                for mask in (free, fracture, boundary))
            and np.all(free.astype(np.int8) + fracture + boundary == 1), "Invalid pressure node masks")
    require(np.count_nonzero(free | boundary) == case["grid_side"] ** 2,
            "Grid size differs from the pressure graph")
    scale = config["model_pressure_scale_pa"]
    high, low, initial = pressure_conditions(case)
    values = np.unique(graph["boundary_value"][boundary])
    require(values.shape == (2,) and np.allclose(values, [(low-initial)/scale, (high-initial)/scale],
                                                  rtol=0, atol=2e-7),
            "Pressure controls differ from the boundary features")
    return graph


def specialist_route(case_path, case, graph, rules):
    """Match the original 1 m grid, controls, permeability and positive connectivity gate."""
    free = graph["free_matrix"]
    fracture = graph["fracture"]
    boundary = graph["boundary_mask"]
    values = graph["boundary_value"]
    if (case["domain_m"] != rules["domain_m"] or case["grid_side"] != rules["grid_side"]
            or case["matrix_permeability_m2"] not in rules["matrix_permeability_m2"]
            or case["pressures_absolute_pa"] != rules["specialist_pressures_pa"]
            or not np.array_equal(np.unique(values[boundary]), [-.625, .625])):
        return "general", None

    operator = load_archive(case_path, case, "exact_operator",
                            ("edge_index", "transmissibility_m3", "node_position_m", "metadata_json"))
    require(operator["node_position_m"].shape == graph["pos"].shape
            and np.allclose(graph["pos"], operator["node_position_m"], rtol=0, atol=2e-7),
            "Graph and exact operator node order differ")
    storage = json.loads(str(operator["metadata_json"]))["reference_storage"]
    if float(storage["initial_pressure_pa"]) != rules["specialist_pressures_pa"]["initialPressure"]:
        return "general", None
    src, dst = operator["edge_index"]
    transmissibility = operator["transmissibility_m3"]
    positive = transmissibility > 0
    n = len(free)
    ff = positive & fracture[src] & fracture[dst]
    adjacency = csr_matrix((np.ones(np.count_nonzero(ff), dtype=np.int8), (src[ff], dst[ff])), shape=(n, n))
    _, topology = connected_components(adjacency, directed=False)
    sizes = np.bincount(topology[fracture], minlength=int(topology.max()) + 1)
    reach = {}
    for name, side in (("injection", values > 0), ("production", values < 0)):
        well = boundary & side
        mf = positive & well[src] & fracture[dst]
        mm = positive & well[src] & free[dst]
        require(transmissibility[mm].sum(dtype=np.float64) > 0, f"{name} well has no free matrix transmissibility")
        reach[name] = int(sizes[np.unique(topology[dst[mf]])].sum())
    eligible = (max(reach.values()) >= rules["maximum_side_min_reach"]
                and min(reach.values()) <= rules["minimum_side_max_reach"])
    return ("specialist" if eligible else "general"), reach


def load_model(config, weights_dir, role, device):
    record = config["weights"][role]
    path = relative_path(weights_dir, record["filename"])
    raw = checked_bytes(path, record["sha256"])
    packed = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    require(packed["epoch"] == record["epoch"], f"Unexpected checkpoint epoch: {role}")
    model = VariableTimeJuGNN(**config["architecture"])
    model.load_state_dict(packed["model_state"], strict=True)
    return model.to(device).eval()


def validate_trajectory(values, graph):
    expected = (len(TIMES), len(graph["x"]))
    require(values.shape == expected and np.isfinite(values).all() and not values[0].any(),
            "Invalid pressure trajectory or initial state")
    boundary = graph["boundary_mask"]
    require(np.allclose(values[1:, boundary], graph["boundary_value"][boundary], atol=2e-7, rtol=0),
            "Trajectory does not honor the prescribed well controls")


def forecast(case_path, config, weights_dir, device, predictor, models):
    case = read_json(case_path)
    graph = load_graph(case_path, case, config)
    role, reach = (specialist_route(case_path, case, graph, config["routing"])
                   if predictor == "routed" else (predictor, None))
    if role not in models:
        models[role] = load_model(config, weights_dir, role, device)
    inputs = {key: torch.from_numpy(graph[key]).to(device) for key in MODEL_KEYS}
    with torch.inference_mode():
        prediction = models[role](**inputs, times_s=TIMES).cpu().numpy()
    validate_trajectory(prediction, graph)
    return case, graph, prediction, role, reach


def pressure_mpa(normalized, case, config):
    _, _, initial = pressure_conditions(case)
    return (normalized.astype(np.float64) * config["model_pressure_scale_pa"] + initial) / 1e6


def metrics(case_path, case, graph, prediction, config):
    reference = load_archive(case_path, case, "reference_pressure", ("target", "time_s"))
    require(np.array_equal(reference["time_s"], graph["time_s"]), "Reference and forecast time grids differ")
    validate_trajectory(reference["target"], graph)
    high, low, _ = pressure_conditions(case)
    gap = (high - low) / 1e6
    error = pressure_mpa(prediction, case, config) - pressure_mpa(reference["target"], case, config)
    matrix = error[:, graph["free_matrix"]]
    timeline = np.sqrt(np.square(matrix).mean(axis=1))
    rmse = float(np.sqrt(np.square(matrix[1:]).mean()))
    early_rmse = float(np.sqrt(np.square(matrix[(TIMES > 0) & (TIMES <= 1)]).mean()))
    return {
        "rmse_mpa": rmse,
        "nrmse_percent": 100 * rmse / gap,
        "early_nrmse_percent": 100 * early_rmse / gap,
        "rmse_20s_mpa": float(timeline[-1]),
        "nrmse_20s_percent": 100 * float(timeline[-1]) / gap,
        "nrmse_by_time_percent": (100 * timeline / gap).tolist(),
    }


def aggregate(rows):
    values = np.array([row["metrics"]["nrmse_percent"] for row in rows])
    by_family = defaultdict(list)
    for row, value in zip(rows, values, strict=True):
        by_family[row["family_id"]].append(value ** 2)
    return {
        "cases": len(rows),
        "families": len(by_family),
        "below_10": int((values < 10).sum()),
        "below_5": int((values < 5).sum()),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "best_case": float(values.min()),
        "p90": float(np.quantile(values, .9)),
        "family_equal_rms": float(np.sqrt(np.mean([np.mean(v) for v in by_family.values()]))),
    }
