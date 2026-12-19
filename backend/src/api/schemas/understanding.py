"""Pydantic v2 schemas for Flow Analyzer output."""
from pydantic import BaseModel, ConfigDict


class FlowNode(BaseModel):
    id: str
    description: str
    required: bool = True


class FlowEdge(BaseModel):
    from_id: str
    to_id: str
    condition: str | None = None


class FlowGraph(BaseModel):
    nodes: list[FlowNode]
    edges: list[FlowEdge]


class FlowAnalysisResult(BaseModel):
    """Returned by FlowAnalyzerService.analyze() when successful."""
    test_case_id: str
    flow_graph: FlowGraph

    model_config = ConfigDict(from_attributes=True)
