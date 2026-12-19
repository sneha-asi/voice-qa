"""Test case ingestion — parse raw input and persist TestCaseSpec."""
import logging

import yaml
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from api.db.models import TestCaseSpec, TestCaseSource

logger = logging.getLogger(__name__)


class IngestionService:
    """Parse raw input (text, OpenAPI, YAML) and persist as TestCaseSpec."""

    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def ingest_text(self, text: str) -> TestCaseSpec:
        """Ingest a plain-text requirement. Source = 'text'.
        structured_spec left None — filled by Spec Builder.
        """
        tc = TestCaseSpec(
            raw_requirement=text,
            source=TestCaseSource.text,
        )
        self._db.add(tc)
        await self._db.flush()
        return tc

    async def ingest_openapi(self, openapi_spec: dict) -> TestCaseSpec:
        """Ingest an OpenAPI 3.0 spec. Source = 'openapi'.
        Validates that it contains 'openapi' key starting with '3.'.
        Raises ValueError if invalid.
        """
        version = str(openapi_spec.get("openapi", ""))
        if not version.startswith("3."):
            raise ValueError(
                f"Only OpenAPI 3.x is supported, got version: {version!r}"
            )
        # Use info.title + first path as raw_requirement summary
        info = openapi_spec.get("info", {})
        title = info.get("title", "OpenAPI spec")
        paths = list(openapi_spec.get("paths", {}).keys())
        raw = f"{title}: {', '.join(paths[:5])}" if paths else title

        tc = TestCaseSpec(
            raw_requirement=raw,
            source=TestCaseSource.openapi,
            openapi_spec=openapi_spec,
        )
        self._db.add(tc)
        await self._db.flush()
        return tc

    async def ingest_yaml(self, yaml_scenario: str) -> TestCaseSpec:
        """Ingest a YAML scenario definition. Source = 'yaml'.
        Validates YAML syntax. Raises ValueError on parse error.
        """
        try:
            parsed = yaml.safe_load(yaml_scenario)
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML: {e}") from e

        # Extract a summary from the YAML if it has a name/description field
        raw = "YAML scenario"
        if isinstance(parsed, dict):
            raw = parsed.get("name", parsed.get("description", raw))

        tc = TestCaseSpec(
            raw_requirement=str(raw),
            source=TestCaseSource.yaml,
            yaml_scenario=yaml_scenario,
        )
        self._db.add(tc)
        await self._db.flush()
        return tc

    async def get_test_case(self, test_case_id: str) -> TestCaseSpec | None:
        """Fetch a single test case by ID. Returns None if not found."""
        result = await self._db.execute(
            select(TestCaseSpec).where(TestCaseSpec.id == test_case_id)
        )
        return result.scalar_one_or_none()

    async def list_test_cases(self, created_by: str | None = None) -> list[TestCaseSpec]:
        """List test cases ordered by created_at DESC.

        When created_by is provided, only returns test cases created by that user
        (matched against TestCaseSpec.created_by = Google email).
        """
        stmt = select(TestCaseSpec).order_by(TestCaseSpec.created_at.desc())
        if created_by:
            stmt = stmt.where(TestCaseSpec.created_by == created_by)
        result = await self._db.execute(stmt)
        return list(result.scalars().all())
