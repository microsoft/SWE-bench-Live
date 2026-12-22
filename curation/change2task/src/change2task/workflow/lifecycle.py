"""Strict repeated H/C/R lifecycle validation."""

from __future__ import annotations

import re
import shlex
import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from change2task.workflow.git_utils import (
    IsolatedWorktree,
    ensure_within,
    run_process,
    sha256_bytes,
)
from change2task.workflow.models import (
    CheckKind,
    CheckResult,
    CheckSpec,
    CommandObservation,
    FailureCategory,
    LifecycleReport,
    LifecycleState,
    StateValidation,
    TaskCase,
)


def _tail(value: bytes, limit: int = 4000) -> str:
    text = value.decode("utf-8", errors="replace")
    return text[-limit:]


@dataclass(frozen=True)
class CheckPlan:
    """Published pairs carry executable checks but no construction history."""

    case_id: str
    target_checks: list[CheckSpec]
    regression_checks: list[CheckSpec]


def _unexpected_missing_file(text: str, expected_outputs: dict[str, str]) -> bool:
    """Match pytest's failure heading and the exact output path for that test."""
    section = None
    for line in text.splitlines():
        if match := re.fullmatch(r"_+ (.+?) _+", line):
            section = match[1]
        if re.match(r"^(?:E\s+)?FileNotFoundError:", line):
            paths = [
                path for node, path in expected_outputs.items()
                if ".".join(node.split("::")[1:]) == section
            ]
            if len(paths) != 1 or not line.endswith(f"No such file or directory: {paths[0]!r}"):
                return True
    return False


def _pytest_infrastructure_failure(text: str, missing_outputs: dict[str, str]) -> bool:
    return bool(
        re.search(
            r"(?m)^(?:E\s+)?(?:ModuleNotFoundError|ImportError|SyntaxError|IndentationError|"
            r"PermissionError|TimeoutError):", text
        )
    ) or _unexpected_missing_file(text, missing_outputs)


def classify_result(
    command: list[str] | str,
    code: int | None,
    output: str,
    *,
    expected_missing_outputs: dict[str, str] | None = None,
) -> tuple[CheckResult, int | None]:
    """Require an actual test summary for supported runners, including grouped targets."""
    error = (CheckResult.ERROR, None)
    if code not in (0, 1):
        return error
    argv = shlex.split(command) if isinstance(command, str) else command
    text = re.sub(r"\x1b\[[0-9;]*m", "", output)
    if not argv:
        return error
    if any(Path(arg).name in {"pytest", "py.test"} for arg in argv):
        matches = re.findall(r"(?m)^=*\s*((?:\d+ [a-z]+(?:, )?)+) in [\d.]+s", text)
        if not matches:
            return error
        counts = {k: int(v) for v, k in re.findall(r"(\d+) ([a-z]+)", matches[-1])}
        if set(counts) - {"passed", "failed", "warning", "warnings", "deselected"}:
            return error
        passed, failed = counts.get("passed", 0), counts.get("failed", 0)
        if code == 0 and passed and not failed:
            return CheckResult.PASS, passed
        if (
            code == 1
            and failed
            and not passed
            and not _pytest_infrastructure_failure(text, expected_missing_outputs or {})
        ):
            return CheckResult.FAILURE, failed
        return error
    ran = re.search(r"(?m)^Ran (\d+) tests? in ", text)
    if ran or "unittest" in argv or any(a.endswith("/runtests.py") for a in argv):
        if not ran or not (count := int(ran[1])):
            return error
        if code == 0 and re.search(r"(?m)^OK\s*$", text):
            return CheckResult.PASS, count
        if code == 1 and re.search(rf"(?m)^FAILED \(failures={count}\)\s*$", text):
            return CheckResult.FAILURE, count
        return error
    # Custom probes must deliberately return 1 on a behavioral mismatch.
    if argv[:2] == ["go", "test"]:
        if re.search(r"(?i)build failed|no tests to run|no test files|setup failed", text):
            return error
        if code == 1 and re.search(r"(?m)^--- FAIL: ", text):
            return CheckResult.FAILURE, None
        if code == 0 and re.search(r"(?m)^ok\s+", text):
            return CheckResult.PASS, None
        return error
    if re.search(
        r"(?m)^# (?:FAIL|ERROR)|\[build failed\]|could not compile|^npm (?:error|ERR!)", text
    ):
        return error
    if code == 0:
        return CheckResult.PASS, None
    if re.search(
        r"Traceback \(most recent call last\)|(?:Import|ModuleNotFound|Syntax)Error:"
        r"|command not found|no such file or directory|permission denied|^usage:|^error:",
        text,
        re.I | re.M,
    ):
        return error
    return CheckResult.FAILURE, None


def generated_test_results(code: int | None, text: str, filename: str) -> dict[str, str]:
    """Allow mixed passes and failures only for a submitted test suite."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    entries = re.findall(r"(?m)^(\S+::.+?) +(PASSED|FAILED|ERROR|SKIPPED)\b", text)
    summary = re.findall(r"(?m)^=*\s*((?:\d+ [a-z]+(?:, )?)+) in [\d.]+s", text)
    if not entries or not summary or _pytest_infrastructure_failure(text, {}):
        return {}
    tests = dict(entries)
    counts = {k: int(v) for v, k in re.findall(r"(\d+) ([a-z]+)", summary[-1])}
    if (
        len(tests) != len(entries)
        or any(not key.startswith(filename + "::") for key in tests)
        or set(counts) - {"passed", "failed", "warning", "warnings"}
        or set(tests.values()) - {"PASSED", "FAILED"}
        or code != int("FAILED" in tests.values())
        or any(
            counts.get(status.lower(), 0) != list(tests.values()).count(status)
            for status in ("PASSED", "FAILED")
        )
    ):
        return {}
    return tests


def _expected_failure(row: CommandObservation) -> bool:
    return (
        not row.passed
        and not row.timed_out
        and row.return_code == 1
        and row.result_kind in (None, CheckResult.FAILURE)
    )


class LifecycleValidator:
    """Validate target pass/fail/pass and regression pass/pass/pass."""

    def __init__(
        self,
        *,
        repeat_count: int = 2,
        capture_command_output: bool = False,
        unset_environment: tuple[str, ...] = (),
    ) -> None:
        if repeat_count < 2:
            raise ValueError("lifecycle validation requires at least two repeated runs")
        self.unset_environment = unset_environment
        self.repeat_count = repeat_count
        self.capture_command_output = capture_command_output

    async def _run_check(
        self,
        root: Path,
        case: TaskCase | CheckPlan,
        state: LifecycleState,
        check: CheckSpec,
        repeat_index: int,
    ) -> CommandObservation:
        cwd = ensure_within(root, root / check.cwd)
        started = datetime.now(tz=UTC)
        result = await run_process(
            check.command,
            cwd=cwd,
            timeout_seconds=check.timeout_seconds,
            environment={"PYTHONDONTWRITEBYTECODE": "1", **check.environment},
            unset_environment=self.unset_environment,
            shell=check.shell,
        )
        finished = datetime.now(tz=UTC)
        text = (result.stdout + b"\n" + result.stderr).decode(errors="replace")
        kind, count = classify_result(
            check.command,
            None if result.timed_out else result.return_code,
            text,
            expected_missing_outputs=(
                check.expected_missing_outputs if state == LifecycleState.CHALLENGE else None
            ),
        )
        test_results = {}
        if check.expected_tests:
            text = re.sub(r"\x1b\[[0-9;]*m", "", text)
            entries = re.findall(r"(?m)^(\S+::\S+) +(PASSED|FAILED|ERROR|SKIPPED)\b", text)
            entries += re.findall(r"(?m)^\S+ \(([^)]+)\) \.\.\. (ok|FAIL|ERROR)\b", text)
            test_results = {
                key: (
                    "pass"
                    if value in {"ok", "PASSED"}
                    else "fail"
                    if value in {"FAIL", "FAILED"}
                    else "error"
                )
                for key, value in entries
            }
            if (
                sorted(key for key, _ in entries) != sorted(check.expected_tests)
                or count != len(entries)
                or set(test_results.values())
                != ({"pass"} if kind == CheckResult.PASS else {"fail"})
            ):
                kind = CheckResult.ERROR
        return CommandObservation(
            run_id=str(uuid.uuid4()),
            case_id=case.case_id,
            state=state,
            check_id=check.check_id,
            check_kind=check.kind,
            repeat_index=repeat_index,
            command=check.command,
            cwd=str(cwd.relative_to(root)),
            return_code=result.return_code,
            timed_out=result.timed_out,
            passed=kind == CheckResult.PASS,
            result_kind=kind,
            tests_run=count,
            test_results=test_results,
            duration_seconds=result.duration_seconds,
            stdout_sha256=sha256_bytes(result.stdout),
            stderr_sha256=sha256_bytes(result.stderr),
            stdout_tail=(_tail(result.stdout) if self.capture_command_output else ""),
            stderr_tail=(_tail(result.stderr) if self.capture_command_output else ""),
            started_at=started,
            finished_at=finished,
        )

    async def _validate_state(
        self,
        root: Path,
        case: TaskCase | CheckPlan,
        state: LifecycleState,
        *,
        expected_target_pass: bool,
    ) -> StateValidation:
        observations: list[CommandObservation] = []
        checks = [*case.target_checks, *case.regression_checks]
        tree = IsolatedWorktree(root)
        head = await tree.head()
        initial = await tree.diff()
        unchanged = True
        for repeat_index in range(1, self.repeat_count + 1):
            for check in checks:
                observations.append(await self._run_check(root, case, state, check, repeat_index))
            if await tree.head() != head or await tree.diff() != initial:
                unchanged = False
                break

        by_check: dict[str, list[CommandObservation]] = defaultdict(list)
        for observation in observations:
            by_check[observation.check_id].append(observation)
        stable = all(
            len(values) == self.repeat_count
            and len(
                {
                    (item.result_kind, item.tests_run, item.return_code, item.timed_out)
                    for item in values
                }
            )
            == 1
            for values in by_check.values()
        )

        target_rows = [item for item in observations if item.check_kind == CheckKind.TARGET]
        regression_rows = [item for item in observations if item.check_kind == CheckKind.REGRESSION]
        target_passed = bool(target_rows) and all(item.passed for item in target_rows)
        target_failed_as_expected = bool(target_rows) and all(map(_expected_failure, target_rows))
        regression_passed = bool(regression_rows) and all(item.passed for item in regression_rows)
        return StateValidation(
            state=state,
            expected_target_pass=expected_target_pass,
            workspace_unchanged=unchanged,
            target_passed=target_passed,
            target_expectation_satisfied=(
                target_passed if expected_target_pass else target_failed_as_expected
            ),
            regression_passed=regression_passed,
            stable=stable,
            observations=observations,
        )

    async def preflight(self, root: Path, case: TaskCase) -> StateValidation:
        """Check the clean, pinned base before spending any construction attempts."""
        return await self._validate_state(
            root, case, LifecycleState.HEALTHY, expected_target_pass=True
        )

    async def validate(
        self,
        worktree_path: Path,
        case: TaskCase | CheckPlan,
        *,
        task_patch: str,
        restoration_patch: str,
        task_reverse: bool = False,
        restoration_reverse: bool = False,
    ) -> LifecycleReport:
        """Run a clean H/C/R validation in an isolated worktree."""

        worktree = IsolatedWorktree(worktree_path)
        await worktree.clean_to_head()
        base = await worktree.head()
        healthy = await self._validate_state(
            worktree.path,
            case,
            LifecycleState.HEALTHY,
            expected_target_pass=True,
        )

        task_applied = False
        if healthy.workspace_unchanged:
            task_applied, _ = await worktree.apply_patch(task_patch, reverse=task_reverse)
        if not task_applied:
            empty = StateValidation(
                state=LifecycleState.CHALLENGE,
                expected_target_pass=False,
                target_passed=True,
                target_expectation_satisfied=False,
                regression_passed=False,
                stable=False,
                observations=[],
            )
            restored = StateValidation(
                state=LifecycleState.RESTORED,
                expected_target_pass=True,
                target_passed=False,
                target_expectation_satisfied=False,
                regression_passed=False,
                stable=False,
                observations=[],
            )
            return LifecycleReport(
                healthy=healthy,
                challenge=empty,
                restored=restored,
                restoration_applied=False,
                repeat_count=self.repeat_count,
                passed=False,
                failure_categories=[
                    FailureCategory.APPLY if healthy.workspace_unchanged
                    else FailureCategory.INFRASTRUCTURE
                ],
            )

        challenge = await self._validate_state(
            worktree.path,
            case,
            LifecycleState.CHALLENGE,
            expected_target_pass=False,
        )
        restoration_applied = False
        if challenge.workspace_unchanged:
            restoration_applied, _ = await worktree.apply_patch(
                restoration_patch, reverse=restoration_reverse
            )
        if restoration_applied and (
            await worktree.head() != base or await worktree.changed_files()
        ):
            restoration_applied = False
        if restoration_applied:
            restored = await self._validate_state(
                worktree.path,
                case,
                LifecycleState.RESTORED,
                expected_target_pass=True,
            )
        else:
            restored = StateValidation(
                state=LifecycleState.RESTORED,
                expected_target_pass=True,
                target_passed=False,
                target_expectation_satisfied=False,
                regression_passed=False,
                stable=False,
                observations=[],
            )

        failures: list[FailureCategory] = []
        rows = [row for state in (healthy, challenge, restored) for row in state.observations]
        if any(row.result_kind == CheckResult.ERROR for row in rows) or not all(
            state.workspace_unchanged for state in (healthy, challenge, restored)
        ):
            failures.append(FailureCategory.INFRASTRUCTURE)
        baseline = {row.check_id: row.tests_run for row in healthy.observations}
        if any(
            row.result_kind != CheckResult.ERROR
            and row.tests_run != baseline[row.check_id]
            for row in rows
        ):
            failures.append(FailureCategory.UNSTABLE)
        if not healthy.target_expectation_satisfied:
            failures.append(FailureCategory.HEALTHY_TARGET)
        if not healthy.regression_passed:
            failures.append(FailureCategory.HEALTHY_REGRESSION)
        if not challenge.target_expectation_satisfied:
            failures.append(FailureCategory.CHALLENGE_TARGET)
        if not challenge.regression_passed:
            failures.append(FailureCategory.CHALLENGE_REGRESSION)
        if (
            not restoration_applied
            or not restored.target_expectation_satisfied
            or not restored.regression_passed
        ):
            failures.append(FailureCategory.RESTORATION)
        if FailureCategory.UNSTABLE not in failures and not all(
            (healthy.stable, challenge.stable, restored.stable)
        ):
            failures.append(FailureCategory.UNSTABLE)
        if (
            restoration_applied
            and (await worktree.head() != base or await worktree.changed_files())
            and FailureCategory.RESTORATION not in failures
        ):
            failures.append(FailureCategory.RESTORATION)
        return LifecycleReport(
            healthy=healthy,
            challenge=challenge,
            restored=restored,
            restoration_applied=restoration_applied,
            repeat_count=self.repeat_count,
            passed=not failures,
            failure_categories=failures,
        )
