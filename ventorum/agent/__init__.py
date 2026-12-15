# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Provide Ventorum tools for AI agents.

Tools with strict JSON inputs (units in the key names, unknown keys refused)
and JSON-safe outputs, for LLM function calling and the Model Context
Protocol (MCP). See :mod:`ventorum.agent.schemas` for the input rules.

Every tool returns ``"status": "success"`` or ``"status": "error"`` with
``"error": {"type", "message"}``; the types are ``invalid_input``,
``ground_strike``, ``invalid_method`` and ``internal``.
"""

from __future__ import annotations

from ventorum.agent.dispatcher import call_tool
from ventorum.agent.mcp_server import handle_message, handle_request, run_mcp_server
from ventorum.agent.schemas import (
    AGENT_TOOL_DEFINITIONS,
    MAX_PANEL_CALL_WORK,
    MAX_PANEL_PANELS,
    InputError,
    build_aircraft_from_spec,
    build_flight_condition_from_spec,
    get_tool_schemas,
)
from ventorum.agent.tools import (
    airfoil_geometry,
    airfoil_polar,
    batch_evaluate,
    derivative_matrix,
    dynamic_derivatives,
    error_bars,
    free_flight,
    free_flight_batch,
    ground_effect,
    indicial_response,
    machine_capabilities,
    mesh_convergence,
    panel_analysis,
    polar_sweep,
    stability_derivatives,
    time_response,
    time_response_batch,
    trim,
    tune_machine,
    undeformed_nodes,
    wing_analysis,
)

__all__ = [
    "AGENT_TOOL_DEFINITIONS",
    "InputError",
    "MAX_PANEL_CALL_WORK",
    "MAX_PANEL_PANELS",
    "airfoil_geometry",
    "airfoil_polar",
    "batch_evaluate",
    "build_aircraft_from_spec",
    "build_flight_condition_from_spec",
    "call_tool",
    "derivative_matrix",
    "dynamic_derivatives",
    "error_bars",
    "free_flight",
    "free_flight_batch",
    "get_tool_schemas",
    "ground_effect",
    "handle_message",
    "handle_request",
    "indicial_response",
    "machine_capabilities",
    "mesh_convergence",
    "panel_analysis",
    "polar_sweep",
    "run_mcp_server",
    "stability_derivatives",
    "time_response",
    "time_response_batch",
    "trim",
    "tune_machine",
    "undeformed_nodes",
    "wing_analysis",
]
