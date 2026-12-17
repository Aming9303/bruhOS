import json

from bruhos.brain.adapters.lerobot_policy import LeRobotPolicyPlanner
from bruhos.runtime import Runtime
from bruhos.sim.kinematic import SimBody


def test_policy_can_recover_from_a_failed_grab():
    requests = []

    def transport(url, headers, body, timeout):
        request = json.loads(body)
        requests.append(request)
        plan = [{"skill": "grab", "args": {}}]
        if request.get("history"):
            plan.insert(0, {"skill": "walk_toward", "args": {"target": "red_block"}})
        return json.dumps({"plan": plan}).encode()

    planner = LeRobotPolicyPlanner(transport=transport)
    ep = Runtime(SimBody(), planner).run("Pick up the red block.")
    assert set(requests[0]) == {"instruction", "observation", "skills"}
    failed = ep.steps[0]
    assert failed.call["skill"] == "grab"
    assert failed.outcome["status"] == "failed"
    assert requests[1]["history"] == [{"call": failed.call, "outcome": failed.outcome}]
    assert len(requests) == 2
    assert ep.success
