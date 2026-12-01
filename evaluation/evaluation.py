import sys, os
sys.path.insert(0, os.path.join(os.getcwd(), "launch"))
from launch.core.runtime import SetupRuntime
from launch.scripts.parser import run_parser
import json
import argparse
import traceback
import re
from typing import Literal, TypedDict
from datasets import load_dataset
import docker
from concurrent.futures import ThreadPoolExecutor, as_completed
from enum import Enum
import hashlib
from pathlib import Path

TIMEOUT = 150*60


class EvaluationInfrastructureError(RuntimeError):
    """The evaluator could not obtain a trustworthy test result."""


def _command_observation(result) -> dict:
    output = result.output or ""
    return {
        "exit_code": int(result.metadata.exit_code),
        "output_chars": len(output),
        "output_sha256": hashlib.sha256(output.encode("utf-8", errors="replace")).hexdigest(),
    }


def _write_json(path: str, value: dict) -> None:
    Path(path).write_text(json.dumps(value, indent=2), encoding="utf-8")


def _normalize_windows_command(container, command: str, phase: str, command_status: dict) -> str:
    """Repair stale absolute repo paths from older Windows task metadata.

    Older Windows records can contain a Set-Location into the historical
    C:\\go\\src\\... checkout.  Current launch images use C:\\testbed.  Only
    rewrite a location after probing that it is absent; valid task-specific
    paths are left untouched and the effective command is recorded.
    """
    if not command.strip():
        return command
    location_re = re.compile(
        r"(?i)(Set-Location(?:\s+-LiteralPath)?\s+['\"]?)([A-Za-z]:\\[^;'\"]+)(['\"]?)"
    )
    effective = command
    rewrites = []
    for match in location_re.finditer(command):
        location = match.group(2).rstrip()
        probe = container.send_command(
            "Test-Path -LiteralPath '" + location.replace("'", "''") + "'"
        )
        if int(probe.metadata.exit_code) != 0:
            raise EvaluationInfrastructureError(
                f"{phase}: cannot probe command working directory {location!r}"
            )
        if probe.output.strip().lower() == "false":
            fallback = r"C:\testbed"
            effective = effective.replace(location, fallback)
            rewrites.append({"from": location, "to": fallback})
    command_status.setdefault("command_rewrites", {})[phase] = rewrites
    return effective


def normalize_month(month: str) -> str:
    if not re.fullmatch(r"\d{4}-\d{2}", month):
        raise ValueError(f"Invalid month format: {month}. Expected YYYY-MM.")
    return month


def get_instance_month(instance: dict) -> str | None:
    created_at = instance.get("created_at")
    if created_at is None:
        return None
    created_at_str = str(created_at).strip()
    if not created_at_str:
        return None
    match = re.match(r"^(\d{4}-\d{2})", created_at_str)
    if match is None:
        return None
    return match.group(1)


def parse_log_pytest(log: str, test_spec: "TestSpec") -> dict[str, str]:
    """
    Copied from SWE-bench/swebench/harness/constants/__init__.py
    """
    class TestStatus(Enum):
        FAILED = "FAILED"
        PASSED = "PASSED"
        SKIPPED = "SKIPPED"
        ERROR = "ERROR"
        XFAIL = "XFAIL"
        XPASS = "XPASS"
    test_status_map = {}
    for line in log.split("\n"):
        if any([line.startswith(x.value) for x in TestStatus]):
            status, _, rest = line.partition(" ")
            # Parametrized pytest ids may contain spaces (SWE-bench #279), so take the
            # whole node id instead of the first whitespace-separated token.
            test_id = _pytest_node_id(rest)
            if not test_id:
                continue
            # "SKIPPED [N] path:line: reason" is a summary line; [N] is not a test
            if status == TestStatus.SKIPPED.value and re.fullmatch(r"\[\d+\]", test_id):
                continue
            test_status_map[test_id] = status
    return test_status_map


def _pytest_node_id(rest: str) -> str:
    """
    The pytest node id at the start of a short-summary line, after the status word.

    The id ends at the first whitespace outside its [...] parameters, which keeps
    spaces and " - " inside parameters (e.g. "test_unparse[a - b-a - b]") and drops
    whatever follows the id: " - <message>" on FAILED/ERROR/XFAIL lines and the bare
    reason on XPASS lines. If the brackets never balance, fall back to the first
    whitespace-separated token, as before.
    """
    rest = rest.strip()
    depth = 0
    for i, ch in enumerate(rest):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth = max(depth - 1, 0)
        elif ch.isspace() and depth == 0:
            return rest[:i]
    if depth == 0:
        return rest
    tokens = rest.split()
    return tokens[0] if tokens else ""


def resolve_test_case(case: str, statuses: dict[str, str]) -> str | None:
    """
    The key in `statuses` for the expected test id `case`, or None if it has no result.
    """
    if case in statuses:
        return case
    if case.count("[") > case.count("]"):
        matches = [k for k in statuses if k.split(maxsplit=1)[0] == case]
        if matches and len({statuses[k] for k in matches}) == 1:
            return matches[0]
    return None


def default_pytest_parser(log: str) -> dict[str, str]:
    mapping = parse_log_pytest(log, None)
    for test in mapping.keys():
        # Pytest XFAIL means an expected failure remained expected. SWE-bench
        # grading treats XFAIL identically to PASSED for FAIL_TO_PASS and as
        # maintained for PASS_TO_PASS, so do not collapse it into fail here.
        if mapping[test].upper() == 'XFAIL':
            mapping[test] = 'pass'
        elif 'pass' in mapping[test].lower():
            mapping[test] = 'pass'
        elif 'skip' in mapping[test].lower():
            mapping[test] = 'skip'
        else:
            mapping[test] = 'fail'
    return mapping

def get_default_image_name(instance_id: str, platform: Literal["windows", "linux"]) -> str:
    if platform == "linux":
        med = "x86_64"
    else:
        med = "win"
    name = instance_id.replace("__", "_1776_").lower()
    image = f"starryzhang/sweb.eval.{med}.{name}"
    return image

def remove_docker_image(image: str) -> None:
    try:
        docker.from_env(timeout=600).images.remove(image, force=True)
        print("Removed image", image, flush=True)
    except docker.errors.ImageNotFound:
        pass
    except Exception as e:
        print(f"Failed to remove image {image}: {e}", flush=True)

def apply_solution_patch_best_effort(solution_patch: str, 
                                    container: SetupRuntime,
                                    platform: Literal["windows", "linux"]) -> None:
    '''
    For some 1% corner cases where /testbed/repo_name is the actual project
    '''
    if platform == "linux":
        container.send_command("cd /testbed")
        container.send_command("""[ -d .git ] || { g=$(find . -maxdepth 2 -mindepth 2 -type d -name .git -print -quit); [ -n "$g" ] && cd "${g%/.git}"; } ;""")
        container.apply_patch(solution_patch, verbose=True)
        container.send_command("cd /testbed")
    else:
        container.send_command(r"cd C:\testbed")
        container.send_command(r"""if (-not (Test-Path .git)) { $g = Get-ChildItem -Directory -Recurse -Depth 2 -Force -ErrorAction SilentlyContinue | Where-Object { $_.Name -eq '.git' } | Select-Object -First 1; if ($g) { Set-Location $g.Parent.FullName } };""")
        container.apply_patch(solution_patch, verbose=True)
        container.send_command(r"cd C:\testbed")
    return

def evaluate_instance(  
                    instance_id: str,
                    image: str, 
                    rebuild_cmd: str, 
                    test_cmd: str, 
                    print_cmd: str,
                    test_patch: str, 
                    solution_patch: str,
                    parser: str,
                    platform: Literal["windows", "linux"],
                    output_dir: str,
                    ) -> dict[str, Literal['pass', 'fail', 'skip']]:
    os.makedirs(output_dir, exist_ok=True)
    container: SetupRuntime | None = None
    command_status: dict = {
        "instance_id": instance_id,
        "platform": platform,
        "image": image,
        "commands": {},
        "patches": {},
    }

    def fail_infrastructure(phase: str, message: str) -> None:
        command_status["error"] = {"phase": phase, "message": message}
        _write_json(os.path.join(output_dir, "evaluator_error.json"), command_status)
        raise EvaluationInfrastructureError(f"{instance_id} {phase}: {message}")

    try:
        container = SetupRuntime.from_launch_image(
            image, instance_id, platform, command_timeout=TIMEOUT
        )

        test_applied = bool(container.apply_patch(test_patch, verbose=True))
        command_status["patches"]["test_patch"] = {"applied": test_applied}
        if not test_applied:
            fail_infrastructure("test_patch", "test patch did not apply")

        solution_applied = bool(container.apply_patch(solution_patch, verbose=True))
        command_status["patches"]["solution_patch"] = {"applied": solution_applied}
        if not solution_applied:
            fail_infrastructure("solution_patch", "solution patch did not apply")

        if platform == "windows":
            rebuild_cmd = _normalize_windows_command(
                container, rebuild_cmd, "rebuild", command_status
            )
            test_cmd = _normalize_windows_command(
                container, test_cmd, "test", command_status
            )

        # Remember to rebuild after modifications to source codes.  A non-zero
        # rebuild is retained as evidence; it may be a genuine candidate build
        # failure, so it must not be relabeled as an infrastructure error here.
        if rebuild_cmd.strip():
            rebuild_result = container.send_command(rebuild_cmd)
            command_status["commands"]["rebuild"] = _command_observation(rebuild_result)

        if not print_cmd.strip():
            # for backward compatibility with SWE-bench-Live/SWE-bench-Live (Python)
            setup_result = container.send_command(
                f"cat > run_test.sh <<'CC_PROMPT'\n{test_cmd}\nCC_PROMPT\n"
            )
            command_status["commands"]["test_script_setup"] = _command_observation(setup_result)
            test_cmd = "bash run_test.sh > testlog.out 2>&1"
            print_cmd = "cat testlog.out"

        test_result = container.send_command(test_cmd)
        command_status["commands"]["test"] = _command_observation(test_result)
        if int(test_result.metadata.exit_code) != 0:
            command_status["test_command_failed"] = True
        print_result = container.send_command(print_cmd)
        command_status["commands"]["print"] = _command_observation(print_result)
        post_patch_log: str = print_result.output or ""
        with open(os.path.join(output_dir, "post_patch_log.txt"), "w", encoding="utf-8") as f:
            f.write(post_patch_log)

        # A successful print command with no captured report is not a test
        # result.  Keep it out of the benchmark failure bucket so capture or
        # runtime problems can be fixed and rerun independently.
        if int(print_result.metadata.exit_code) != 0:
            fail_infrastructure("print", "report-print command failed")
        if not post_patch_log.strip():
            fail_infrastructure("capture", "report capture is empty")

        _write_json(os.path.join(output_dir, "command_status.json"), command_status)
        if parser.lower().strip() == "pytest":
            # for backward compatibility with SWE-bench-Live/SWE-bench-Live (Python)
            post_patch_status: dict[str, Literal['pass', 'fail', 'skip']] = default_pytest_parser(post_patch_log)
        else:
            post_patch_status = run_parser(parser, post_patch_log)

        # A failed test command can have partial JSON output.  Preserve explicit
        # skips, but never allow partial passes to resolve the instance.
        if int(test_result.metadata.exit_code) != 0:
            post_patch_status = {
                name: ("skip" if status == "skip" else "fail")
                for name, status in post_patch_status.items()
            }
        with open(os.path.join(output_dir, "status.json"), "w", encoding="utf-8") as f:
            json.dump(post_patch_status, f, indent=2)
        return post_patch_status
    except EvaluationInfrastructureError:
        raise
    finally:
        if container is not None:
            container.cleanup()

def run_instance(
                    instance: dict,
                    platform: Literal["windows","linux"],
                    output_dir: str,
                    overwrite: bool,
                    collect_only: bool = False,
                    remove_image: bool = False,
                ):
    instance_output_dir = os.path.join(output_dir, instance["instance_id"])
    report_dir = os.path.join(instance_output_dir, "report.json")
    if (collect_only or not overwrite) and os.path.exists(report_dir):
        try:
            with open(report_dir, encoding="utf-8") as f:
                report = json.load(f)
                if report.get("resolved", None) is not None:
                    suc = "Success!" if report["resolved"] else "Failed..."
                    print(suc, "(Skipped)", instance["instance_id"], flush=True)
                    return report
        except:
            pass
    if collect_only:
        print("Incomplete...", instance["instance_id"], flush=True)
        return {"instance_id": instance["instance_id"], "resolved": None}
    os.makedirs(instance_output_dir, exist_ok=True)
    image = instance.get("docker_image", get_default_image_name(instance["instance_id"], platform))
    try:
        res: dict[str, Literal['pass', 'fail', 'skip']] = evaluate_instance(
                instance["instance_id"],
                image,
                " ; ".join(instance.get("rebuild_cmds", [])),
                " ; ".join(instance.get("test_cmds", [])),
                " ; ".join(instance.get("print_cmds", [])),
                instance["test_patch"],
                instance["pred_patch"],
                instance.get("log_parser", instance.get("parser", "")),
                platform,
                instance_output_dir
        )
    finally:
        if remove_image:
            remove_docker_image(image)
    # Resolve each expected id to its result key (exact, or a truncated legacy id).
    keys = {test: resolve_test_case(test, res)
            for test in set(instance["FAIL_TO_PASS"]) | set(instance["PASS_TO_PASS"])}
    def with_status(tests, word):
        return [t for t in set(tests) if keys[t] is not None and word in res[keys[t]].lower()]
    report = {
        "instance_id": instance["instance_id"],
        "resolved": False,
        "PASS_TO_PASS": {
            "success": with_status(instance["PASS_TO_PASS"], "pass"),
            "failure": with_status(instance["PASS_TO_PASS"], "fail"),
        },
        "FAIL_TO_PASS": {
            "success": with_status(instance["FAIL_TO_PASS"], "pass"),
            "failure": with_status(instance["FAIL_TO_PASS"], "fail"),
        },
    }
    f2p = set(instance["FAIL_TO_PASS"]).issubset(set(report["FAIL_TO_PASS"]["success"])) \
        or (len(report["FAIL_TO_PASS"]["success"]) == len(instance["FAIL_TO_PASS"]))
    p2p = all(keys[t] is not None for t in instance["PASS_TO_PASS"])
    if p2p and (len(report["PASS_TO_PASS"]["failure"]) == 0) \
        and (len(report["FAIL_TO_PASS"]["failure"]) == 0) \
        and f2p:
        report["resolved"] = True
        print("Success!", instance["instance_id"], flush=True)
    else:
        print("Failed...", instance["instance_id"], flush=True)

    with open(report_dir, "w", encoding="utf-8") as f:
        json.dump(report, f, indent = True)
    return report

def run_instances(instances: list[dict[str, str]],
                    platform: Literal["windows", "linux"],
                    workers: int,
                    output_dir: str,
                    overwrite: bool,
                    collect_only: bool = False,
                    remove_image: bool = False):
    todos = []
    empty_instance_ids = []
    for i in instances:
        if i["pred_patch"].strip():
            todos.append(i)
        else:
            empty_instance_ids.append(i["instance_id"])
            print("Empty patch...", i["instance_id"], flush=True)
    results = {
        "submitted": len(instances),
        "submitted_ids": [i["instance_id"] for i in instances],
        "empty_patch": len(empty_instance_ids),
        "empty_patch_ids": empty_instance_ids,
        "success_ids": [],
        "failure_ids": [],
        "error_ids": [],
        "incomplete_ids": [],
    }
    with ThreadPoolExecutor(max_workers=workers) as executor:
        # Submit tasks to the executor
        future_to_instance = {
            executor.submit(run_instance, instance, platform, output_dir, overwrite, collect_only, remove_image): instance
            for instance in todos
        }

        # Collect results as they complete
        for future in as_completed(future_to_instance):
            instance = future_to_instance[future]
            try:
                result = future.result()
                if result["resolved"] is None:
                    results["incomplete_ids"].append(instance["instance_id"])
                elif result["resolved"]:
                    results["success_ids"].append(instance["instance_id"])
                else:
                    results["failure_ids"].append(instance["instance_id"])
            except Exception as e:
                print(f"Error processing instance {instance['instance_id']}: {e} \n{traceback.format_exc()}")
                results["error_ids"].append(instance["instance_id"])
    results["success"] = len(results["success_ids"])
    results["failure"] = len(results["failure_ids"])
    results["error"] = len(results["error_ids"])
    results["incomplete"] = len(results["incomplete_ids"])
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent = True)
    return results

def main(
            dataset: str,
            patch_dir: str, 
            platform: Literal["windows", "linux"], 
            workers: int, 
            output_dir: str, 
            overwrite: int,
            split: str|None = None,
            instance_ids: list[str] | None = None,
            start_month: str | None = None,
            end_month: str | None = None,
            collect_only: bool = False,
            remove_image: bool = False,
        ):
    if patch_dir.strip() != "gold":
        with open(patch_dir, encoding="utf-8") as f:
            preds = json.load(f)
        print(f"Loaded {len(preds)} predictions.")
    else:
        print("Running Ground Truth Patches...")
    if os.path.exists(dataset) and dataset.endswith(".jsonl"):
        with open(dataset, encoding="utf-8") as f:
            instances = [json.loads(i) for i in f]
    elif split is not None:
        instances = load_dataset(dataset, split=split)
    else:
        instances = []
        ds = load_dataset(dataset)
        if hasattr(ds, "keys"):
            for key in ds.keys():
                instances.extend(ds[key])
        else:
            instances = ds
    all_months = []
    for instance in instances:
        month = get_instance_month(instance)
        if month is not None:
            all_months.append(month)
    if all_months:
        oldest_month = min(all_months)
        newest_month = max(all_months)
        start_month = normalize_month(start_month) if start_month is not None else oldest_month
        end_month = normalize_month(end_month) if end_month is not None else newest_month
        if start_month > end_month:
            raise ValueError(f"Invalid month range: start-month ({start_month}) is after end-month ({end_month}).")
        print(f"Month filter: {start_month} to {end_month} (dataset range: {oldest_month} to {newest_month})")
    elif start_month is not None or end_month is not None:
        raise ValueError("Month filtering requires 'created_at' field, but no parseable 'created_at' values were found.")
    if instance_ids is not None:
        print(f"Evaluating {instance_ids} ......")
    todos = []
    for idx in range(len(instances)):
        if instance_ids is not None and instances[idx]["instance_id"] not in instance_ids:
            continue
        # Create a proper dict copy since HuggingFace Dataset rows don't support in-place modification
        instance = dict(instances[idx])
        month = get_instance_month(instance)
        if all_months and month is not None and (month < start_month or month > end_month):
            continue
        if patch_dir.strip() != "gold" and instance["instance_id"] in preds.keys():
            instance["pred_patch"] = preds[instance["instance_id"]]["model_patch"]
            todos.append(instance)
        elif patch_dir.strip() == "gold":
            instance["pred_patch"] = instance["patch"]
            todos.append(instance)
    results = run_instances(todos, platform, workers, output_dir, overwrite != 0, collect_only, remove_image)
    print("Submitted:", results["submitted"])
    print("Success:", results["success"])
    print("Failure:", results["failure"])
    print("Empty:", results["empty_patch"])
    print("Error:", results["error"])
    print("Incomplete:", results["incomplete"])
    if results["incomplete_ids"]:
        print("Incomplete IDs:", ", ".join(results["incomplete_ids"]))
    print("Evaluation ended successfully.")
    if patch_dir.strip().lower() == "gold":
        with open(os.path.join(output_dir, "gold_patch_evaluated_instances.jsonl"), "w", encoding="utf-8") as f:
            for instance in instances:
                if instance["instance_id"] in results["success_ids"]:
                    f.write(json.dumps(instance)+"\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate SWE-bench instances")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name or path")
    parser.add_argument("--patch_dir", type=str, required=True, help="Path to patch file or 'gold' for ground truth")
    parser.add_argument("--platform", type=str, choices=["windows", "linux"], required=True, help="Platform to run on")
    parser.add_argument("--workers", type=int, required=True, help="Number of worker threads")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for results")
    parser.add_argument("--overwrite", type=int, required=True, help="Overwrite existing results (0 or 1)")
    parser.add_argument("--split", type=str, default=None, help="Dataset split to use")
    parser.add_argument("--instance_ids", type=str, nargs="+", default=None, help="Specific instance IDs to evaluate")
    parser.add_argument("--start-month", type=str, default=None, help="Start month (inclusive) in YYYY-MM format")
    parser.add_argument("--end-month", type=str, default=None, help="End month (inclusive) in YYYY-MM format")
    parser.add_argument("--collect-only", action="store_true", help="Only collect existing results without running unfinished instances")
    parser.add_argument("--remove-image", action="store_true", help="Remove each instance's docker image after evaluating it to save disk space")

    args = parser.parse_args()
    
    main(
        dataset=args.dataset,
        patch_dir=args.patch_dir,
        platform=args.platform,
        workers=args.workers,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
        split=args.split,
        instance_ids=args.instance_ids,
        start_month=args.start_month,
        end_month=args.end_month,
        collect_only=args.collect_only,
        remove_image=args.remove_image,
    )
