import json
from pathlib import Path
from typing import Any, Dict, List

from ..core.settings import settings


class JSONDatabase:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("[]", encoding="utf-8")

    def read_all(self) -> List[Dict[str, Any]]:
        return json.loads(self.path.read_text(encoding="utf-8"))

    def write_all(self, records: List[Dict[str, Any]]) -> None:
        self.path.write_text(json.dumps(records, indent=2), encoding="utf-8")


dataset_store = JSONDatabase(settings.metadata_dir / "datasets.json")
