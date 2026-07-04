from typing import Any, Dict, List, Optional

from .db import dataset_store
from .models import DatasetRecord


def create_dataset_record(record: DatasetRecord) -> DatasetRecord:
    records = dataset_store.read_all()
    records.append(record.to_dict())
    dataset_store.write_all(records)
    return record


def list_dataset_records() -> List[Dict[str, Any]]:
    return dataset_store.read_all()


def get_dataset_record(dataset_id: str) -> Optional[Dict[str, Any]]:
    return next(
        (record for record in dataset_store.read_all() if record["dataset_id"] == dataset_id),
        None,
    )
