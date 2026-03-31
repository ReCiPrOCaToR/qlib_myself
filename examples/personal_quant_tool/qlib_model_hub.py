import argparse
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict, List


PROJECT_ROOT = Path("d:/My_Cursor_Project/qlib")
BENCHMARK_ROOT = PROJECT_ROOT / "examples" / "benchmarks"


def discover_models() -> List[Dict]:
    models: List[Dict] = []
    for cfg in sorted(BENCHMARK_ROOT.glob("**/workflow_config*.yaml")):
        model_name = cfg.parent.name
        model_id = f"{model_name}:{cfg.stem}"
        models.append(
            {
                "model_id": model_id,
                "model_name": model_name,
                "config_name": cfg.stem,
                "config_path": str(cfg.resolve()),
            }
        )
    return models


def parse_metrics(log_text: str) -> Dict:
    metrics = {}
    patterns = {
        "annualized_return": r"annualized_return\s+([-\d\.]+)",
        "information_ratio": r"information_ratio\s+([-\d\.]+)",
        "max_drawdown": r"max_drawdown\s+([-\d\.]+)",
    }
    for key, pattern in patterns.items():
        matches = re.findall(pattern, log_text)
        if matches:
            metrics[key] = float(matches[-1])
    return metrics


def run_single_model(conda_env: str, config_path: str, timeout_sec: int) -> Dict:
    cmd = (
        f'conda run -n {conda_env} python -m qlib.cli.run "{config_path}"'
    )
    proc = subprocess.run(
        cmd,
        shell=True,
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
        timeout=timeout_sec,
    )
    full_log = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    return {
        "return_code": proc.returncode,
        "metrics": parse_metrics(full_log),
        "log_tail": "\n".join(full_log.splitlines()[-120:]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Qlib 模型统一接入与批量运行")
    parser.add_argument("--action", required=True, choices=["discover", "run"])
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--conda_env", default="Qlib")
    parser.add_argument("--models", default="all", help="all 或逗号分隔 model_id")
    parser.add_argument("--timeout_sec", type=int, default=1800)
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    registry_path = output_dir / "qlib_model_registry.json"
    run_result_path = output_dir / "qlib_model_runs.json"

    registry = discover_models()
    registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"discovered_models={len(registry)}")
    print(f"registry={registry_path}")

    if args.action == "discover":
        return

    selected = registry
    if args.models != "all":
        wanted = {x.strip() for x in args.models.split(",") if x.strip()}
        selected = [m for m in registry if m["model_id"] in wanted]

    run_records = []
    for i, m in enumerate(selected, start=1):
        print(f"[{i}/{len(selected)}] running {m['model_id']}")
        started = datetime.now().isoformat(timespec="seconds")
        try:
            res = run_single_model(
                conda_env=args.conda_env,
                config_path=m["config_path"],
                timeout_sec=args.timeout_sec,
            )
            status = "success" if res["return_code"] == 0 else "failed"
            run_records.append(
                {
                    "model_id": m["model_id"],
                    "model_name": m["model_name"],
                    "config_name": m["config_name"],
                    "config_path": m["config_path"],
                    "status": status,
                    "started_at": started,
                    "finished_at": datetime.now().isoformat(timespec="seconds"),
                    "return_code": res["return_code"],
                    "metrics": res["metrics"],
                    "log_tail": res["log_tail"],
                }
            )
        except subprocess.TimeoutExpired:
            run_records.append(
                {
                    "model_id": m["model_id"],
                    "model_name": m["model_name"],
                    "config_name": m["config_name"],
                    "config_path": m["config_path"],
                    "status": "timeout",
                    "started_at": started,
                    "finished_at": datetime.now().isoformat(timespec="seconds"),
                    "return_code": -1,
                    "metrics": {},
                    "log_tail": f"timeout after {args.timeout_sec} sec",
                }
            )

        run_result_path.write_text(json.dumps(run_records, ensure_ascii=False, indent=2), encoding="utf-8")
        success = sum(1 for r in run_records if r["status"] == "success")
        print(f"progress={len(run_records)}/{len(selected)} success={success}")

    print(f"runs={run_result_path}")


if __name__ == "__main__":
    main()
