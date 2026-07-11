import hashlib
import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path

from config import settings

logger = logging.getLogger(__name__)

GENESIS_HASH = "0" * 64


def _compute_hash(prev_hash: str, payload: dict) -> str:
    line = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256((prev_hash + line).encode()).hexdigest()


class AuditLogger:
    def __init__(self, run_label: str, run_id: str | None = None):
        self.run_label = run_label
        self.run_id = run_id or str(uuid.uuid4())
        self.start_time = datetime.now(timezone.utc)
        self.log_path = settings.AUDIT_LOG_PATH
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _get_last_hash(self) -> str:
        if not self.log_path.exists():
            return GENESIS_HASH
        lines = self.log_path.read_text(encoding="utf-8").splitlines()
        for line in reversed(lines):
            try:
                entry = json.loads(line)
                return entry.get("entry_hash", GENESIS_HASH)
            except json.JSONDecodeError:
                continue
        return GENESIS_HASH

    def log_step(self, step: str, status: str, details: dict):
        prev_hash = self._get_last_hash()
        payload = {
            "run_id": self.run_id,
            "run_label": self.run_label,
            "step": step,
            "status": status,
            "details": details,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "prev_hash": prev_hash,
        }
        entry_hash = _compute_hash(prev_hash, payload)
        payload["entry_hash"] = entry_hash
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True, default=str) + "\n")
        self._trim_log()

    def log_training_result(self, drug_name: str, metrics: dict):
        self.log_step(
            "training_complete",
            "success",
            {
                "drug_name": drug_name,
                "auc_roc": metrics.get("auc_roc"),
                "f1": metrics.get("f1"),
                "n_samples": metrics.get("n_samples"),
                "positive_rate": metrics.get("positive_rate"),
            },
        )

    def log_prediction(self, drug_name: str, n_cases: int, n_predicted_sae: int):
        self.log_step(
            "prediction_complete",
            "success",
            {
                "drug_name": drug_name,
                "n_cases": n_cases,
                "n_predicted_sae": n_predicted_sae,
            },
        )

    def get_run_summary(self) -> dict:
        return {
            "run_id": self.run_id,
            "run_label": self.run_label,
            "start_time": self.start_time.isoformat(),
            "log_path": str(self.log_path),
        }

    def tail(self, n_lines: int = 50) -> list[dict]:
        if not self.log_path.exists():
            return []
        lines = self.log_path.read_text(encoding="utf-8").splitlines()[-n_lines:]
        rows = []
        for line in lines:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning("Skipping malformed audit line")
        return rows

    def _trim_log(self):
        if not self.log_path.exists():
            return
        lines = self.log_path.read_text(encoding="utf-8").splitlines()
        if len(lines) <= settings.AUDIT_MAX_LINES:
            return
        kept = lines[-settings.AUDIT_MAX_LINES:]
        if kept:
            first = json.loads(kept[0])
            first["prev_hash"] = GENESIS_HASH
            first_line = json.dumps(first, sort_keys=True, default=str)
            kept[0] = first_line
        self.log_path.write_text("\n".join(kept) + "\n", encoding="utf-8")

    @staticmethod
    def verify(log_path: Path | None = None) -> list[dict]:
        path = log_path or settings.AUDIT_LOG_PATH
        if not path.exists():
            return []
        issues = []
        lines = path.read_text(encoding="utf-8").splitlines()
        expected_prev = GENESIS_HASH
        for i, line in enumerate(lines):
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                issues.append({"line": i + 1, "issue": "malformed JSON"})
                continue
            stored_hash = entry.pop("entry_hash", None)
            stored_prev = entry.pop("prev_hash", None)
            if stored_prev != expected_prev:
                issues.append({
                    "line": i + 1,
                    "issue": f"prev_hash mismatch: expected {expected_prev[:16]}... got {stored_prev[:16] if stored_prev else 'None'}...",
                })
            recomputed = _compute_hash(stored_prev or GENESIS_HASH, entry)
            if stored_hash and recomputed != stored_hash:
                issues.append({
                    "line": i + 1,
                    "issue": f"entry_hash mismatch: expected {stored_hash[:16]}... got {recomputed[:16]}...",
                })
            expected_prev = stored_hash or recomputed
        return issues
