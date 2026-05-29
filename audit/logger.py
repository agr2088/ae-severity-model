import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path

from config import settings

logger = logging.getLogger(__name__)


class AuditLogger:
    def __init__(self, run_label: str, run_id: str | None = None):
        self.run_label = run_label
        self.run_id = run_id or str(uuid.uuid4())
        self.start_time = datetime.now(timezone.utc)
        self.log_path = settings.AUDIT_LOG_PATH
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log_step(self, step: str, status: str, details: dict):
        entry = {
            "run_id": self.run_id,
            "run_label": self.run_label,
            "step": step,
            "status": status,
            "details": details,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, default=str) + "\n")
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
        self.log_path.write_text("\n".join(lines[-settings.AUDIT_MAX_LINES:]) + "\n", encoding="utf-8")
