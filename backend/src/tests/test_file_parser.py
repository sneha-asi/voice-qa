"""Tests for the test-case file parser (, Feature A).

The parser turns an uploaded CSV / JSON / XLSX file into a list of validated
``ParsedTestCaseRow`` objects plus a per-row error report. It does NO database
work — persistence happens later in the upload route — so every test
here is a pure in-memory parse with no DB, no LLM, and no network.

Column contract:
  intent              (required)
  scenario_type       (optional, default "happy_path")
  persona_mood        (optional, default "neutral")
  expected_flow       (optional, comma-separated -> list[str])
  expected_tool_calls (optional, comma-separated -> list[str])
  success_criteria    (required)
  max_turns           (optional, default 20)
  input_variables     (optional, JSON object -> dict)

Row numbering matches what the user sees in their file:
  - CSV / XLSX: the header is row 1, so the first data row is row 2.
  - JSON: the array is 1-indexed, so the first item is row 1.
"""
from __future__ import annotations

import io
import json

import pytest

from api.services.ingestion.file_parser import (
    FileParseResult,
    FileParserService,
    MalformedFileError,
    ParsedTestCaseRow,
    RowError,
    TooManyRowsError,
    UnsupportedFormatError,
)


def _csv_bytes(text: str) -> bytes:
    return text.encode("utf-8")


def _xlsx_bytes(header: list[str], rows: list[list]) -> bytes:
    """Build a single-sheet .xlsx in memory with the given header + data rows."""
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.append(header)
    for row in rows:
        ws.append(row)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


FULL_HEADER = (
    "intent,scenario_type,persona_mood,expected_flow,"
    "expected_tool_calls,success_criteria,max_turns,input_variables\n"
)


class TestFormatInference:
    """infer_format maps a filename to a supported format or rejects it."""

    def test_infers_csv(self):
        assert FileParserService.infer_format("cases.csv") == "csv"

    def test_infers_json(self):
        assert FileParserService.infer_format("My Cases.JSON") == "json"

    def test_infers_xlsx(self):
        assert FileParserService.infer_format("export.xlsx") == "xlsx"

    def test_unknown_extension_raises(self):
        with pytest.raises(UnsupportedFormatError):
            FileParserService.infer_format("notes.txt")

    def test_no_extension_raises(self):
        with pytest.raises(UnsupportedFormatError):
            FileParserService.infer_format("cases")


class TestParseCsv:
    """CSV is the primary upload format (engineers export from spreadsheets)."""

    async def test_parses_full_row_with_all_columns(self):
        svc = FileParserService()
        content = _csv_bytes(
            FULL_HEADER
            + 'Book a flight,happy_path,polite,"greet, collect origin, confirm",'
            '"search_flights, book_flight",Booking confirmed,15,"{""name"": ""Asha""}"\n'
        )
        result = await svc.parse(content=content, file_format="csv")

        assert isinstance(result, FileParseResult)
        assert result.errors == []
        assert result.total_rows == 1
        assert result.imported == 1
        assert result.failed == 0

        row = result.rows[0]
        assert row.row == 2  # header is row 1
        assert row.intent == "Book a flight"
        assert row.scenario_type == "happy_path"
        assert row.persona_mood == "polite"
        assert row.expected_flow == ["greet", "collect origin", "confirm"]
        assert row.expected_tool_calls == ["search_flights", "book_flight"]
        assert row.success_criteria == "Booking confirmed"
        assert row.max_turns == 15
        assert row.input_variables == {"name": "Asha"}

    async def test_applies_defaults_when_optional_columns_absent(self):
        svc = FileParserService()
        content = _csv_bytes("intent,success_criteria\nBook a flight,Booking confirmed\n")
        result = await svc.parse(content=content, file_format="csv")

        assert result.failed == 0
        row = result.rows[0]
        assert row.scenario_type == "happy_path"
        assert row.persona_mood == "neutral"
        assert row.max_turns == 20
        assert row.expected_flow == []
        assert row.expected_tool_calls == []
        assert row.input_variables == {}

    async def test_strips_utf8_bom_from_excel_export(self):
        # Excel writes a UTF-8 BOM; the first header cell must still be "intent".
        svc = FileParserService()
        content = b"\xef\xbb\xbf" + _csv_bytes("intent,success_criteria\nBook,Done\n")
        result = await svc.parse(content=content, file_format="csv")
        assert result.imported == 1
        assert result.rows[0].intent == "Book"

    async def test_missing_intent_value_is_row_error(self):
        svc = FileParserService()
        content = _csv_bytes("intent,success_criteria\n,Booking confirmed\n")
        result = await svc.parse(content=content, file_format="csv")

        assert result.imported == 0
        assert result.failed == 1
        assert result.errors == [
            RowError(row=2, field="intent", message="intent is required")
        ]

    async def test_missing_success_criteria_value_is_row_error(self):
        svc = FileParserService()
        content = _csv_bytes("intent,success_criteria\nBook a flight,\n")
        result = await svc.parse(content=content, file_format="csv")

        assert result.imported == 0
        assert [(e.row, e.field) for e in result.errors] == [(2, "success_criteria")]

    async def test_row_missing_both_required_fields_reports_both(self):
        # The row has a filled optional cell (scenario_type) so it is NOT a
        # fully-blank row — a fully-blank row is skipped, not reported. Both
        # required fields are empty, so the row produces TWO field errors.
        svc = FileParserService()
        content = _csv_bytes(
            "intent,scenario_type,success_criteria\n"
            ",edge_case,\n"       # row 2: missing intent AND success_criteria
            "Good,happy_path,Done\n"  # row 3: ok
        )
        result = await svc.parse(content=content, file_format="csv")

        assert result.imported == 1  # row 3 is fine
        assert result.failed == 1
        assert result.total_rows == 2
        assert {(e.row, e.field) for e in result.errors} == {
            (2, "intent"),
            (2, "success_criteria"),
        }

    async def test_fully_blank_row_is_skipped_not_reported(self):
        # A row where EVERY cell is empty is treated as a trailing blank line
        # and skipped — it must not become a spurious failed row.
        svc = FileParserService()
        content = _csv_bytes("intent,success_criteria\n,\nGood,Done\n")
        result = await svc.parse(content=content, file_format="csv")

        assert result.total_rows == 1  # only "Good,Done" counts
        assert result.imported == 1
        assert result.failed == 0
        assert result.errors == []

    async def test_invalid_max_turns_is_row_error(self):
        svc = FileParserService()
        content = _csv_bytes("intent,success_criteria,max_turns\nBook,Done,abc\n")
        result = await svc.parse(content=content, file_format="csv")
        assert result.imported == 0
        assert [(e.row, e.field) for e in result.errors] == [(2, "max_turns")]

    async def test_zero_or_negative_max_turns_is_row_error(self):
        svc = FileParserService()
        content = _csv_bytes("intent,success_criteria,max_turns\nBook,Done,0\n")
        result = await svc.parse(content=content, file_format="csv")
        assert [(e.row, e.field) for e in result.errors] == [(2, "max_turns")]

    async def test_invalid_input_variables_json_is_row_error(self):
        svc = FileParserService()
        content = _csv_bytes(
            'intent,success_criteria,input_variables\nBook,Done,"not json"\n'
        )
        result = await svc.parse(content=content, file_format="csv")
        assert [(e.row, e.field) for e in result.errors] == [(2, "input_variables")]

    async def test_input_variables_must_be_object_not_array(self):
        svc = FileParserService()
        content = _csv_bytes(
            'intent,success_criteria,input_variables\nBook,Done,"[1, 2]"\n'
        )
        result = await svc.parse(content=content, file_format="csv")
        assert [(e.row, e.field) for e in result.errors] == [(2, "input_variables")]

    async def test_blank_rows_are_skipped_silently(self):
        svc = FileParserService()
        content = _csv_bytes("intent,success_criteria\nBook,Done\n\n,\n")
        result = await svc.parse(content=content, file_format="csv")
        assert result.total_rows == 1  # the two trailing blank rows don't count
        assert result.imported == 1
        assert result.errors == []

    async def test_missing_required_column_header_raises(self):
        # No "intent" column at all -> a whole-file problem, not 200 row errors.
        svc = FileParserService()
        content = _csv_bytes("scenario_type,success_criteria\nhappy_path,Done\n")
        with pytest.raises(MalformedFileError):
            await svc.parse(content=content, file_format="csv")

    async def test_more_than_200_rows_raises(self):
        svc = FileParserService()
        body = "".join(f"Intent {i},Done\n" for i in range(201))
        content = _csv_bytes("intent,success_criteria\n" + body)
        with pytest.raises(TooManyRowsError):
            await svc.parse(content=content, file_format="csv")

    async def test_exactly_200_rows_is_allowed(self):
        svc = FileParserService()
        body = "".join(f"Intent {i},Done\n" for i in range(200))
        content = _csv_bytes("intent,success_criteria\n" + body)
        result = await svc.parse(content=content, file_format="csv")
        assert result.imported == 200

    async def test_partial_failure_report_mixes_ok_and_error_rows(self):
        svc = FileParserService()
        content = _csv_bytes(
            "intent,success_criteria\n"
            "Good one,Done\n"      # row 2 ok
            ",Missing intent\n"     # row 3 error
            "Another good,Done\n"   # row 4 ok
        )
        result = await svc.parse(content=content, file_format="csv")
        assert result.total_rows == 3
        assert result.imported == 2
        assert result.failed == 1
        assert [(e.row, e.field) for e in result.errors] == [(3, "intent")]


class TestParseJson:
    """JSON upload: a top-level array of objects, or a wrapper object."""

    async def test_parses_array_of_objects(self):
        svc = FileParserService()
        payload = [
            {
                "intent": "Book a flight",
                "success_criteria": "confirmed",
                "expected_flow": ["greet", "collect"],
                "expected_tool_calls": ["search_flights"],
                "input_variables": {"name": "Asha"},
                "max_turns": 12,
            },
            {"intent": "Cancel booking", "success_criteria": "cancelled"},
        ]
        result = await svc.parse(content=json.dumps(payload).encode(), file_format="json")

        assert result.imported == 2
        assert result.failed == 0
        first = result.rows[0]
        assert first.row == 1  # JSON is 1-indexed by item
        assert first.expected_flow == ["greet", "collect"]
        assert first.expected_tool_calls == ["search_flights"]
        assert first.input_variables == {"name": "Asha"}
        assert first.max_turns == 12
        # defaults applied to the minimal second item
        assert result.rows[1].scenario_type == "happy_path"
        assert result.rows[1].persona_mood == "neutral"
        assert result.rows[1].max_turns == 20

    async def test_input_variables_already_object_is_kept(self):
        svc = FileParserService()
        payload = [{"intent": "X", "success_criteria": "Y", "input_variables": {"id": 7}}]
        result = await svc.parse(content=json.dumps(payload).encode(), file_format="json")
        assert result.rows[0].input_variables == {"id": 7}

    async def test_missing_required_field_is_row_error(self):
        svc = FileParserService()
        payload = [{"success_criteria": "only this"}]
        result = await svc.parse(content=json.dumps(payload).encode(), file_format="json")
        assert result.imported == 0
        assert [(e.row, e.field) for e in result.errors] == [(1, "intent")]

    async def test_wrapper_object_with_test_cases_key(self):
        svc = FileParserService()
        payload = {"test_cases": [{"intent": "X", "success_criteria": "Y"}]}
        result = await svc.parse(content=json.dumps(payload).encode(), file_format="json")
        assert result.imported == 1

    async def test_single_object_is_treated_as_one_row(self):
        svc = FileParserService()
        payload = {"intent": "X", "success_criteria": "Y"}
        result = await svc.parse(content=json.dumps(payload).encode(), file_format="json")
        assert result.imported == 1

    async def test_invalid_json_raises(self):
        svc = FileParserService()
        with pytest.raises(MalformedFileError):
            await svc.parse(content=b"{not valid json", file_format="json")

    async def test_top_level_scalar_raises(self):
        svc = FileParserService()
        with pytest.raises(MalformedFileError):
            await svc.parse(content=json.dumps(42).encode(), file_format="json")


class TestParseXlsx:
    """XLSX upload: first sheet, header row 1, data from row 2."""

    async def test_parses_valid_xlsx(self):
        svc = FileParserService()
        content = _xlsx_bytes(
            ["intent", "success_criteria", "expected_flow", "max_turns"],
            [
                ["Book a flight", "confirmed", "greet, collect, confirm", 15],
                ["Cancel booking", "cancelled", None, None],
            ],
        )
        result = await svc.parse(content=content, file_format="xlsx")

        assert result.imported == 2
        assert result.failed == 0
        first = result.rows[0]
        assert first.row == 2
        assert first.intent == "Book a flight"
        assert first.expected_flow == ["greet", "collect", "confirm"]
        assert first.max_turns == 15
        # blank optional cells -> defaults
        assert result.rows[1].max_turns == 20
        assert result.rows[1].expected_flow == []

    async def test_xlsx_missing_required_value_is_row_error(self):
        svc = FileParserService()
        content = _xlsx_bytes(
            ["intent", "success_criteria"],
            [[None, "has criteria but no intent"]],
        )
        result = await svc.parse(content=content, file_format="xlsx")
        assert result.imported == 0
        assert [(e.row, e.field) for e in result.errors] == [(2, "intent")]

    async def test_xlsx_missing_required_column_raises(self):
        svc = FileParserService()
        content = _xlsx_bytes(["scenario_type", "success_criteria"], [["happy_path", "Done"]])
        with pytest.raises(MalformedFileError):
            await svc.parse(content=content, file_format="xlsx")


class TestUnsupportedFormat:
    async def test_unsupported_format_raises(self):
        svc = FileParserService()
        with pytest.raises(UnsupportedFormatError):
            await svc.parse(content=b"whatever", file_format="pdf")


class TestRowMapping:
    """A parsed row maps cleanly onto TestCaseSpec fields (raw_requirement +
    structured_spec) — the shape saved by the upload route."""

    def test_raw_requirement_is_the_intent(self):
        row = ParsedTestCaseRow(row=2, intent="Book a flight", success_criteria="done")
        assert row.raw_requirement == "Book a flight"

    def test_to_structured_spec_shape(self):
        row = ParsedTestCaseRow(
            row=2,
            intent="Book a flight",
            scenario_type="edge_case",
            persona_mood="frustrated",
            expected_flow=["greet", "confirm"],
            expected_tool_calls=["search_flights", "book_flight"],
            success_criteria="Booking confirmed",
            max_turns=15,
            input_variables={"name": "Asha"},
        )
        spec = row.to_structured_spec()
        assert spec == {
            "intent": "Book a flight",
            "scenario_type": "edge_case",
            "persona_mood": "frustrated",
            "expected_flow": ["greet", "confirm"],
            "expected_tool_calls": [
                {"name": "search_flights", "required": True},
                {"name": "book_flight", "required": True},
            ],
            "success_criteria": "Booking confirmed",
            "max_turns": 15,
            "input_variables": {"name": "Asha"},
        }
