"""
Dataset Validators

Validates generated datasets for quality and correctness.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger


@dataclass
class ValidationResult:
    """Result of dataset validation."""

    is_valid: bool
    total_samples: int = 0
    valid_samples: int = 0
    invalid_samples: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "is_valid": self.is_valid,
            "total_samples": self.total_samples,
            "valid_samples": self.valid_samples,
            "invalid_samples": self.invalid_samples,
            "errors": self.errors,
            "warnings": self.warnings,
        }


class DatasetValidator:
    """
    Validates generated datasets for quality and correctness.

    Checks for:
    - Valid JSON structure
    - Required fields
    - Data type consistency
    - Query format validity
    """

    # Default required fields for training data
    DEFAULT_REQUIRED_FIELDS = ["query", "operation_id"]

    def __init__(
        self,
        required_fields: list[str] | None = None,
        min_query_length: int = 1,
        max_query_length: int = 1000,
    ):
        """
        Initialize the validator.

        Args:
            required_fields: List of required field names
            min_query_length: Minimum query length
            max_query_length: Maximum query length
        """
        self.required_fields = required_fields or self.DEFAULT_REQUIRED_FIELDS
        self.min_query_length = min_query_length
        self.max_query_length = max_query_length

    def validate_dataset(
        self,
        dataset_path: Path | str,
        strict: bool = False,
    ) -> ValidationResult:
        """
        Validate a dataset file.

        Args:
            dataset_path: Path to JSONL dataset file
            strict: If True, stop on first error

        Returns:
            ValidationResult with validation details
        """
        dataset_path = Path(dataset_path)

        if not dataset_path.exists():
            return ValidationResult(
                is_valid=False,
                errors=[f"Dataset file not found: {dataset_path}"],
            )

        result = ValidationResult(is_valid=True, total_samples=0)

        try:
            with open(dataset_path) as f:
                for line_num, line in enumerate(f, 1):
                    result.total_samples += 1

                    # Skip empty lines
                    if not line.strip():
                        result.warnings.append(f"Line {line_num}: Empty line")
                        continue

                    # Parse JSON
                    try:
                        sample = json.loads(line)
                    except json.JSONDecodeError as e:
                        result.is_valid = False
                        result.invalid_samples += 1
                        result.errors.append(f"Line {line_num}: Invalid JSON - {e}")
                        if strict:
                            return result
                        continue

                    # Validate required fields
                    missing_fields = [
                        field for field in self.required_fields
                        if field not in sample
                    ]

                    if missing_fields:
                        result.is_valid = False
                        result.invalid_samples += 1
                        result.errors.append(
                            f"Line {line_num}: Missing fields: {missing_fields}"
                        )
                        if strict:
                            return result
                        continue

                    # Validate query field
                    if "query" in sample:
                        query = sample["query"]
                        if not isinstance(query, str):
                            result.is_valid = False
                            result.invalid_samples += 1
                            result.errors.append(
                                f"Line {line_num}: 'query' must be a string"
                            )
                        else:
                            query_len = len(query)
                            if query_len < self.min_query_length:
                                result.warnings.append(
                                    f"Line {line_num}: Query too short ({query_len} chars)"
                                )
                            elif query_len > self.max_query_length:
                                result.warnings.append(
                                    f"Line {line_num}: Query too long ({query_len} chars)"
                                )

                    result.valid_samples += 1

        except Exception as e:
            result.is_valid = False
            result.errors.append(f"Validation error: {e}")

        logger.info(
            f"Validation complete: {result.valid_samples}/{result.total_samples} valid"
        )

        return result

    def validate_sample(self, sample: dict) -> ValidationResult:
        """
        Validate a single sample.

        Args:
            sample: Sample dictionary

        Returns:
            ValidationResult for the sample
        """
        result = ValidationResult(is_valid=True, total_samples=1)

        # Check required fields
        missing_fields = [
            field for field in self.required_fields
            if field not in sample
        ]

        if missing_fields:
            result.is_valid = False
            result.errors.append(f"Missing fields: {missing_fields}")
            return result

        # Validate query
        if "query" in sample:
            query = sample["query"]
            if not isinstance(query, str):
                result.is_valid = False
                result.errors.append("'query' must be a string")
            else:
                query_len = len(query)
                if query_len < self.min_query_length or query_len > self.max_query_length:
                    result.warnings.append(
                        f"Query length {query_len} outside recommended range"
                    )

        if result.is_valid:
            result.valid_samples = 1
        else:
            result.invalid_samples = 1

        return result

    def repair_dataset(
        self,
        input_path: Path | str,
        output_path: Path | str,
    ) -> ValidationResult:
        """
        Attempt to repair a dataset by removing invalid samples.

        Args:
            input_path: Path to input dataset
            output_path: Path to write repaired dataset

        Returns:
            ValidationResult with repair statistics
        """
        input_path = Path(input_path)
        output_path = Path(output_path)

        result = ValidationResult(is_valid=True, total_samples=0)

        try:
            with open(input_path) as f_in, open(output_path, "w") as f_out:
                for line_num, line in enumerate(f_in, 1):
                    if not line.strip():
                        continue

                    result.total_samples += 1

                    try:
                        sample = json.loads(line)
                        validation = self.validate_sample(sample)

                        if validation.is_valid:
                            f_out.write(line)
                            result.valid_samples += 1
                        else:
                            result.invalid_samples += 1
                            result.warnings.append(
                                f"Line {line_num}: Removed invalid sample - "
                                f"{', '.join(validation.errors)}"
                            )

                    except json.JSONDecodeError as e:
                        result.invalid_samples += 1
                        result.errors.append(f"Line {line_num}: Invalid JSON - {e}")

            logger.success(
                f"Repaired dataset: {result.valid_samples} valid, "
                f"{result.invalid_samples} removed"
            )

        except Exception as e:
            result.is_valid = False
            result.errors.append(f"Repair error: {e}")

        return result

    @staticmethod
    def compute_statistics(dataset_path: Path | str) -> dict:
        """
        Compute statistics for a dataset.

        Args:
            dataset_path: Path to JSONL dataset file

        Returns:
            Dictionary with dataset statistics
        """
        dataset_path = Path(dataset_path)

        if not dataset_path.exists():
            return {"error": "Dataset file not found"}

        stats = {
            "total_samples": 0,
            "queries": {
                "total_length": 0,
                "min_length": float("inf"),
                "max_length": 0,
            },
            "operations:": {},
            "complexities": {},
        }

        try:
            with open(dataset_path) as f:
                for line in f:
                    if not line.strip():
                        continue

                    sample = json.loads(line)
                    stats["total_samples"] += 1

                    # Query length
                    if "query" in sample:
                        query_len = len(sample["query"])
                        stats["queries"]["total_length"] += query_len
                        stats["queries"]["min_length"] = min(
                            stats["queries"]["min_length"], query_len
                        )
                        stats["queries"]["max_length"] = max(
                            stats["queries"]["max_length"], query_len
                        )

                    # Operation ID distribution
                    if "operation_id" in sample:
                        op_id = sample["operation_id"]
                        stats["operations:"][op_id] = (
                            stats["operations:"].get(op_id, 0) + 1
                        )

                    # Complexity distribution
                    if "complexity" in sample:
                        complexity = sample["complexity"]
                        stats["complexities"][complexity] = (
                            stats["complexities"].get(complexity, 0) + 1
                        )

            # Calculate average
            if stats["total_samples"] > 0:
                stats["queries"]["avg_length"] = (
                    stats["queries"]["total_length"] / stats["total_samples"]
                )

        except Exception as e:
            stats["error"] = str(e)

        return stats


def deduplicate_samples(samples: list[dict], key: str = "query") -> list[dict]:
    """Remove duplicate samples by key field."""
    seen: set[str] = set()
    unique = []
    for s in samples:
        val = s.get(key, "")
        if val not in seen:
            seen.add(val)
            unique.append(s)
    return unique


def add_provenance(samples: list[dict], source: str, model: str) -> list[dict]:
    """Add provenance metadata to each sample."""
    from datetime import datetime, timezone
    ts = datetime.now(timezone.utc).isoformat()
    for s in samples:
        s.setdefault("_provenance", {"source": source, "model": model, "generated_at": ts})
    return samples


def atomic_write_jsonl(
    path: Path | str,
    samples: list[dict],
    validate: bool = True,
    pydantic_model: type | None = None
) -> int:
    """
    Atomically write samples to JSONL with optional Pydantic validation.

    Args:
        path: Output file path
        samples: List of samples to write
        validate: Whether to validate (default: True)
        pydantic_model: Optional Pydantic model for validation (overrides default)

    Returns:
        Number of samples written
    """
    import tempfile
    import os
    from pydantic import ValidationError

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Choose validator
    if not validate:
        validator = None
        pydantic_validator = None
    elif pydantic_model:
        validator = None
        pydantic_validator = pydantic_model
    else:
        validator = DatasetValidator()
        pydantic_validator = None

    written = 0
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            for sample in samples:
                # Pydantic validation
                if pydantic_validator:
                    try:
                        pydantic_validator(**sample)
                    except ValidationError as e:
                        logger.warning(f"Pydantic validation failed: {e.errors()}")
                        continue
                    except Exception as e:
                        logger.warning(f"Validation error: {e}")
                        continue
                # Default validation
                elif validator:
                    r = validator.validate_sample(sample)
                    if not r.is_valid:
                        logger.warning(f"Skipping invalid sample: {r.errors}")
                        continue

                f.write(json.dumps(sample) + "\n")
                written += 1
        os.replace(tmp, str(path))
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    logger.info(f"Wrote {written} samples to {path}")
    return written
