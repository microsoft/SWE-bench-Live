import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from evaluation import evaluation


class ReportCacheTests(TestCase):
    def setUp(self):
        temp_dir = TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.output_dir = temp_dir.name
        self.instance = {
            "instance_id": "synthetic-instance",
            "test_patch": "",
            "FAIL_TO_PASS": ["test_changed"],
            "PASS_TO_PASS": [],
        }
        self.report_path = Path(self.output_dir) / self.instance["instance_id"] / "report.json"

    def run_patch(self, prediction, *, overwrite=False, collect_only=False):
        return evaluation.run_instance(
            dict(self.instance, pred_patch=prediction),
            "linux",
            self.output_dir,
            overwrite=overwrite,
            collect_only=collect_only,
        )

    @patch.object(evaluation, "evaluate_instance")
    def test_matching_patch_hits_cache_and_changed_patch_regrades(self, evaluate):
        evaluate.side_effect = [{"test_changed": "pass"}, {"test_changed": "fail"}]
        first = self.run_patch("patch A")
        self.assertTrue(first["resolved"])
        self.assertEqual(self.run_patch("patch A"), first)
        second = self.run_patch("patch B")
        self.assertFalse(second["resolved"])
        self.assertEqual(self.run_patch("patch B"), second)
        self.assertEqual([args.args[6] for args in evaluate.call_args_list], ["patch A", "patch B"])
        saved = json.loads(self.report_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["prediction_sha256"], hashlib.sha256(b"patch B").hexdigest())

    @patch.object(evaluation, "evaluate_instance", return_value={"test_changed": "pass"})
    def test_collect_only_rejects_a_mismatched_report_without_writing(self, evaluate):
        first = self.run_patch("patch A")
        report_text = self.report_path.read_text(encoding="utf-8")
        self.assertEqual(self.run_patch("patch A", collect_only=True), first)
        self.assertIsNone(self.run_patch("patch B", overwrite=True, collect_only=True)["resolved"])
        self.assertEqual(self.report_path.read_text(encoding="utf-8"), report_text)
        evaluate.assert_called_once()

    @patch.object(evaluation, "evaluate_instance", return_value={"test_changed": "fail"})
    def test_legacy_report_is_incomplete_then_regraded(self, evaluate):
        self.report_path.parent.mkdir()
        self.report_path.write_text(json.dumps({"resolved": True}), encoding="utf-8")
        self.assertIsNone(self.run_patch("patch", collect_only=True)["resolved"])
        evaluate.assert_not_called()
        self.assertFalse(self.run_patch("patch")["resolved"])
        self.assertFalse(self.run_patch("patch", collect_only=True)["resolved"])
        evaluate.assert_called_once()

    @patch.object(evaluation, "evaluate_instance", return_value={"test_changed": "pass"})
    def test_overwrite_regrades_a_matching_report(self, evaluate):
        self.run_patch("patch")
        self.run_patch("patch", overwrite=True)
        self.assertEqual(evaluate.call_count, 2)
