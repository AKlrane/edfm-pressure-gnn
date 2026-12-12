"""Predict pressure on a prepared graph or evaluate it against archived EDFM labels."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .runtime import aggregate, forecast, metrics, pressure_mpa, read_json, relative_path, require


def add_options(parser):
    parser.add_argument("--config", type=Path, default=Path("configs/model.json"))
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--model", choices=("routed", "general", "specialist"), default="routed")
    parser.add_argument("--output", type=Path, required=True)


def arguments(argv):
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    predict = sub.add_parser("predict", help="Write the pressure trajectory without reading EDFM labels")
    predict.add_argument("--case", type=Path, required=True, help="Path to a case.json descriptor")
    add_options(predict)
    evaluate = sub.add_parser("evaluate", help="Score the chosen predictor against the EDFM reference")
    source = evaluate.add_mutually_exclusive_group(required=True)
    source.add_argument("--case", type=Path)
    source.add_argument("--manifest", type=Path, help="JSON with a 'cases' list of relative case paths")
    add_options(evaluate)
    return root, root.parse_args(argv)


def write_prediction(path, case, graph, predicted, role, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, case_id=case["case_id"], model_role=role,
                            time_s=graph["time_s"], pos=graph["pos"],
                            pressure_mpa=pressure_mpa(predicted, case, config),
                            pressure_normalized=predicted, free_matrix=graph["free_matrix"],
                            fracture=graph["fracture"], boundary_mask=graph["boundary_mask"])


def run(args):
    require(not args.output.exists(), f"Output already exists: {args.output}")
    require(args.device != "cuda" or torch.cuda.is_available(), "CUDA was requested but is unavailable")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    config = read_json(args.config)
    require(config["schema_version"] == 1, "Unsupported model configuration")
    models = {}
    if args.command == "predict":
        require(args.output.suffix == ".npz", "Prediction output must use the .npz extension")
        case, graph, predicted, role, _ = forecast(args.case, config, args.weights_dir, device, args.model, models)
        write_prediction(args.output, case, graph, predicted, role, config)
        print(f"{case['case_id']}: {role} -> {args.output}")
        return

    require(args.output.suffix == ".json", "Evaluation output must use the .json extension")
    if args.case is not None:
        sources = [args.case]
    else:
        manifest = read_json(args.manifest)
        require(bool(manifest["cases"]), "The evaluation manifest must contain at least one case")
        sources = [relative_path(args.manifest.parent, item) for item in manifest["cases"]]
        require(len(set(sources)) == len(sources), "The evaluation manifest repeats case paths")
    rows = []
    seen = set()
    for source in sources:
        case, graph, predicted, role, reach = forecast(source, config, args.weights_dir, device, args.model, models)
        require(case["case_id"] not in seen, f"Duplicate case identifier: {case['case_id']}")
        seen.add(case["case_id"])
        score = metrics(source, case, graph, predicted, config)
        rows.append({"case_id": case["case_id"], "family_id": case["family_id"],
                     "model_role": role, "well_reach_fracture_cells": reach, "metrics": score})
        print(f"{case['case_id']}: {role}, NRMSE {score['nrmse_percent']:.4f}%", flush=True)
    result = {"predictor": args.model, "time_s": graph["time_s"].tolist(), "cases": rows,
              "aggregate": aggregate(rows)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main(argv=None):
    parser, args = arguments(argv)
    try:
        run(args)
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.exit(2, f"edfm_gnn: {error}\n")


if __name__ == "__main__":
    main()
