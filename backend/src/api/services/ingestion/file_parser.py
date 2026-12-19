"""Test-case file parser (Feature A: bulk upload).

Turns an uploaded CSV / JSON / XLSX file into a list of validated
``ParsedTestCaseRow`` objects plus a per-row error report. This service does
NO database work and makes no LLM/network calls — it is pure parse + validate.
Persistence onto ``TestCaseSpec`` happens in the upload route, which
calls ``ParsedTestCaseRow.to_structured_spec()`` / ``.raw_requirement``.

Why no new DB enum/column: uploaded rows are stored with the existing
``TestCaseSource.text`` source and the parsed fields packed into
``TestCaseSpec.structured_spec``. That keeps Feature A migration-free.

Column contract:

    intent              required   what the test is about
    scenario_type       optional   default "happy_path"
    persona_mood        optional   default "neutral"
    expected_flow       optional   comma-separated -> list[str]
    expected_tool_calls optional   comma-separated -> list[str]
    success_criteria    required   what "pass" looks like
    max_turns           optional   default 20 (must be a positive int)
    input_variables     optional   JSON object -> dict

Row numbering matches what the user sees in their file:
  - CSV / XLSX: the header is row 1, so the first data row is row 2.
  - JSON: the array is 1-indexed, so the first item is row 1.
"""
from __future__ import annotations

import csv
import io
import json
import logging
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

SUPPORTED_FORMATS = {"csv", "json", "xlsx"}
REQUIRED_COLUMNS = ("intent", "success_criteria")
MAX_ROWS = 200
DEFAULT_SCENARIO_TYPE = "happy_path"
DEFAULT_PERSONA_MOOD = "neutral"
DEFAULT_MAX_TURNS = 20


# ---------------------------------------------------------------------------
# Errors — file-level problems are raised; per-row problems go in the report.
# ---------------------------------------------------------------------------
class FileParseError(Exception):
    """Base for whole-file problems (the route maps these to 400)."""


class UnsupportedFormatError(FileParseError):
    """File format is not one of csv / json / xlsx."""


class MalformedFileError(FileParseError):
    """File cannot be parsed at all, or is missing a required column header."""


class TooManyRowsError(FileParseError):
    """File has more than MAX_ROWS data rows."""


# ---------------------------------------------------------------------------
# Result models (Pydantic v2 — no raw dicts across the service boundary)
# ---------------------------------------------------------------------------
class RowError(BaseModel):
    """One field-level validation failure for one data row."""

    row: int
    field: str
    message: str


class ParsedTestCaseRow(BaseModel):
    """A single validated row, ready to become a TestCaseSpec."""

    row: int
    intent: str
    scenario_type: str = DEFAULT_SCENARIO_TYPE
    persona_mood: str = DEFAULT_PERSONA_MOOD
    expected_flow: list[str] = Field(default_factory=list)
    expected_tool_calls: list[str] = Field(default_factory=list)
    success_criteria: str
    max_turns: int = DEFAULT_MAX_TURNS
    input_variables: dict = Field(default_factory=dict)

    @property
    def raw_requirement(self) -> str:
        """What gets stored in TestCaseSpec.raw_requirement."""
        return self.intent

    def to_structured_spec(self) -> dict:
        """The TestCaseSpec.structured_spec payload (aligns with StructuredSpecSchema)."""
        return {
            "intent": self.intent,
            "scenario_type": self.scenario_type,
            "persona_mood": self.persona_mood,
            "expected_flow": list(self.expected_flow),
            "expected_tool_calls": [
                {"name": name, "required": True} for name in self.expected_tool_calls
            ],
            "success_criteria": self.success_criteria,
            "max_turns": self.max_turns,
            "input_variables": dict(self.input_variables),
        }


class FileParseResult(BaseModel):
    """Outcome of parsing one file: the good rows + a per-row error report."""

    rows: list[ParsedTestCaseRow] = Field(default_factory=list)
    errors: list[RowError] = Field(default_factory=list)
    total_rows: int = 0  # non-blank data rows seen (imported + failed)

    @property
    def imported(self) -> int:
        return len(self.rows)

    @property
    def failed(self) -> int:
        # A row is "failed" if it was seen but not imported (it may carry >1 error).
        return self.total_rows - len(self.rows)


class FileParserService:
    """Parse + validate an uploaded test-case file. No DB, no LLM, no network."""

    @staticmethod
    def infer_format(filename: str) -> str:
        """Map a filename to a supported format, else raise UnsupportedFormatError."""
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        if ext in SUPPORTED_FORMATS:
            return ext
        raise UnsupportedFormatError(
            f"Unsupported file type {('.' + ext) if ext else filename!r}. "
            "Supported: .csv, .json, .xlsx"
        )

    async def parse(self, *, content: bytes, file_format: str) -> FileParseResult:
        """Parse raw file bytes of a known format into a FileParseResult."""
        fmt = (file_format or "").strip().lower()
        if fmt not in SUPPORTED_FORMATS:
            raise UnsupportedFormatError(
                f"Unsupported format {file_format!r}. Supported: csv, json, xlsx"
            )

        if fmt == "csv":
            records = self._read_csv(content)
        elif fmt == "json":
            records = self._read_json(content)
        else:  # xlsx
            records = self._read_xlsx(content)

        return self._build_result(records)

    # ── Format readers: each returns a list of (row_number, normalized_dict) ──

    def _read_csv(self, content: bytes) -> list[tuple[int, dict]]:
        text = content.decode("utf-8-sig", errors="replace")
        reader = csv.DictReader(io.StringIO(text))
        if reader.fieldnames is None:
            raise MalformedFileError("CSV file is empty — no header row found.")
        headers = [self._norm_key(h) for h in reader.fieldnames if h is not None]
        self._require_columns(headers)

        records: list[tuple[int, dict]] = []
        # DictReader starts after the header; first data row is file row 2.
        for offset, raw in enumerate(reader, start=2):
            records.append((offset, self._normalize_record(raw)))
        return records

    def _read_json(self, content: bytes) -> list[tuple[int, dict]]:
        try:
            data = json.loads(content.decode("utf-8-sig", errors="replace"))
        except (json.JSONDecodeError, UnicodeError) as exc:
            raise MalformedFileError(f"Invalid JSON: {exc}") from exc

        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            # Accept a wrapper ({"test_cases": [...]} / {"rows": [...]}) or a
            # single record object.
            for key in ("test_cases", "rows", "items"):
                if isinstance(data.get(key), list):
                    items = data[key]
                    break
            else:
                items = [data]
        else:
            raise MalformedFileError(
                "JSON must be an array of objects, a wrapper object with a "
                "'test_cases' list, or a single object."
            )

        records: list[tuple[int, dict]] = []
        for idx, item in enumerate(items, start=1):  # JSON is 1-indexed by item
            if not isinstance(item, dict):
                raise MalformedFileError(
                    f"JSON item {idx} is not an object (got {type(item).__name__})."
                )
            records.append((idx, self._normalize_record(item)))
        return records

    def _read_xlsx(self, content: bytes) -> list[tuple[int, dict]]:
        try:
            from openpyxl import load_workbook

            wb = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        except Exception as exc:  # openpyxl raises a variety of types on bad files
            raise MalformedFileError(f"Could not read .xlsx file: {exc}") from exc

        ws = wb.active
        rows_iter = ws.iter_rows(values_only=True)
        try:
            header_row = next(rows_iter)
        except StopIteration:
            wb.close()
            raise MalformedFileError("XLSX sheet is empty — no header row found.")

        headers = [self._norm_key(h) for h in header_row]
        self._require_columns([h for h in headers if h])

        records: list[tuple[int, dict]] = []
        # Header is row 1; data starts at row 2.
        for offset, values in enumerate(rows_iter, start=2):
            raw = {
                headers[i]: values[i]
                for i in range(min(len(headers), len(values)))
                if headers[i]
            }
            records.append((offset, raw))
        wb.close()
        return records

    # ── Validation / normalization ──────────────────────────────────────────

    def _build_result(self, records: list[tuple[int, dict]]) -> FileParseResult:
        # Drop fully-blank rows (trailing newlines, empty spreadsheet rows).
        data_rows = [(n, d) for (n, d) in records if not self._is_blank(d)]
        if len(data_rows) > MAX_ROWS:
            raise TooManyRowsError(
                f"File has {len(data_rows)} rows; the maximum is {MAX_ROWS}."
            )

        rows: list[ParsedTestCaseRow] = []
        errors: list[RowError] = []

        for row_no, data in data_rows:
            row_errors: list[RowError] = []

            intent = self._clean(data.get("intent"))
            if not intent:
                row_errors.append(RowError(row=row_no, field="intent", message="intent is required"))

            success = self._clean(data.get("success_criteria"))
            if not success:
                row_errors.append(
                    RowError(row=row_no, field="success_criteria", message="success_criteria is required")
                )

            max_turns, mt_error = self._parse_max_turns(data.get("max_turns"), row_no)
            if mt_error:
                row_errors.append(mt_error)

            input_vars, iv_error = self._parse_input_variables(data.get("input_variables"), row_no)
            if iv_error:
                row_errors.append(iv_error)

            if row_errors:
                errors.extend(row_errors)
                continue

            rows.append(
                ParsedTestCaseRow(
                    row=row_no,
                    intent=intent,
                    scenario_type=self._clean(data.get("scenario_type")) or DEFAULT_SCENARIO_TYPE,
                    persona_mood=self._clean(data.get("persona_mood")) or DEFAULT_PERSONA_MOOD,
                    expected_flow=self._split_list(data.get("expected_flow")),
                    expected_tool_calls=self._split_list(data.get("expected_tool_calls")),
                    success_criteria=success,
                    max_turns=max_turns,
                    input_variables=input_vars,
                )
            )

        return FileParseResult(rows=rows, errors=errors, total_rows=len(data_rows))

    def _parse_max_turns(self, value: Any, row_no: int) -> tuple[int, RowError | None]:
        if value is None or (isinstance(value, str) and not value.strip()):
            return DEFAULT_MAX_TURNS, None
        try:
            # Accept "20", 20, 20.0 — reject anything non-integer or <= 0.
            as_float = float(str(value).strip())
            as_int = int(as_float)
            if as_int != as_float or as_int <= 0:
                raise ValueError
        except (TypeError, ValueError):
            return DEFAULT_MAX_TURNS, RowError(
                row=row_no, field="max_turns", message="max_turns must be a positive whole number"
            )
        return as_int, None

    def _parse_input_variables(self, value: Any, row_no: int) -> tuple[dict, RowError | None]:
        if value is None or (isinstance(value, str) and not value.strip()):
            return {}, None
        if isinstance(value, dict):
            return value, None
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError:
                return {}, RowError(
                    row=row_no, field="input_variables", message="input_variables must be valid JSON"
                )
            if not isinstance(parsed, dict):
                return {}, RowError(
                    row=row_no, field="input_variables", message="input_variables must be a JSON object"
                )
            return parsed, None
        return {}, RowError(
            row=row_no, field="input_variables", message="input_variables must be a JSON object"
        )

    # ── Helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _norm_key(key: Any) -> str:
        return str(key).strip().lower() if key is not None else ""

    def _normalize_record(self, raw: dict) -> dict:
        """Lower-case + strip keys so 'Intent ' and 'intent' both match."""
        return {self._norm_key(k): v for k, v in raw.items() if self._norm_key(k)}

    @staticmethod
    def _require_columns(headers: list[str]) -> None:
        missing = [c for c in REQUIRED_COLUMNS if c not in headers]
        if missing:
            raise MalformedFileError(
                f"File is missing required column(s): {', '.join(missing)}. "
                f"Required columns: {', '.join(REQUIRED_COLUMNS)}."
            )

    @staticmethod
    def _clean(value: Any) -> str:
        if value is None:
            return ""
        return str(value).strip()

    @staticmethod
    def _split_list(value: Any) -> list[str]:
        """Comma-separated string (CSV/XLSX) or an existing list (JSON) -> list[str]."""
        if value is None:
            return []
        if isinstance(value, list):
            return [str(v).strip() for v in value if str(v).strip()]
        return [part.strip() for part in str(value).split(",") if part.strip()]

    @staticmethod
    def _is_blank(data: dict) -> bool:
        return all(
            v is None or (isinstance(v, str) and not v.strip())
            for v in data.values()
        )
