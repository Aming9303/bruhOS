"""LeRobot policy-service adapter — interface in v0.1.

Talks to a policy server over HTTP: ``POST {url}`` with ``{"instruction", "observation"}`` and
expects skill JSON back (``{"plan": [...]}``). Policies that emit continuous actions are for arms
(v0.3, SO-ARM101 / NexArm) and are rejected here by the shared guard.
"""

from __future__ import annotations

import json
from typing import Any

from bruhos.brain.base import Planner, parse_plan
from bruhos.schemas import Observation, SkillCall

from .openai import Transport, http_post


class LeRobotPolicyPlanner(Planner):
    name = "lerobot_policy"

    def __init__(self, url: str = "http://127.0.0.1:8100/plan", timeout: float = 10.0,
                 transport: Transport | None = None):
        self.url = url
        self.timeout = timeout
        self.transport = transport or http_post
        self.version = f"lerobot_policy:{url}"

    def _request(self, instruction: str, obs: Observation, catalog: list[dict[str, Any]],
                 history: list[dict[str, Any]] | None = None) -> list[SkillCall]:
        payload: dict[str, Any] = {"instruction": instruction, "observation": obs.to_dict(),
                                   "skills": catalog}
        if history is not None:
            payload["history"] = history
        raw = self.transport(self.url, {"Content-Type": "application/json"},
                             json.dumps(payload).encode(), self.timeout)
        return parse_plan(raw)

    def plan(self, instruction: str, obs: Observation, catalog: list[dict[str, Any]]) -> list[SkillCall]:
        return self._request(instruction, obs, catalog)

    def replan(self, instruction: str, obs: Observation, catalog: list[dict[str, Any]],
               history: list[dict[str, Any]]) -> list[SkillCall]:
        # Forward the failed attempt, like the OpenAI adapter does: without it the
        # policy server cannot tell a replan from a fresh request and may repeat
        # the exact plan that just failed.
        return self._request(instruction, obs, catalog, history)
