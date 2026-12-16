"""Action durations are a TTL cache, not a connect-time snapshot.

If the construction-time ``profile.describe`` fails transiently, ``durations``
stays empty and every ``action.play`` waits the 1 s default for the life of the
body -- returning early while a longer action is still running on the robot.
The body must re-ask the bridge once the cached durations are older than the
TTL (and not on every action).
"""

import threading
import time

import pytest

from bruhos.body.eliza_bridge import BridgeError, ElizaBridgeBody


def _body(profile):
    """An ElizaBridgeBody without a socket: _send is stubbed, profile is mutable."""
    body = ElizaBridgeBody.__new__(ElizaBridgeBody)
    body.actions = {"wave": "wave"}
    body._halted = threading.Event()
    body._deadman = threading.Event()
    body.calls = []

    def send(command, payload, preempt=False):
        body.calls.append(command)
        if command == "profile.describe":
            if profile.get("fail"):
                raise BridgeError("transient")
            return {"ok": True, "data": {"profile": {"actions": {"groups": profile["groups"]}}}}
        return {"ok": True}

    body._send = send
    body.durations = body._action_durations()
    body._durations_checked_at = time.monotonic()
    return body


def test_transient_profile_failure_is_retried_after_ttl():
    profile = {"fail": True, "groups": {"wave": {"duration_s": 0.01}}}
    body = _body(profile)
    assert body.durations == {}  # negative-cached at connect time
    profile["fail"] = False  # bridge healthy now
    body._durations_checked_at -= 3600
    started = time.monotonic()
    assert body._play("wave")
    assert time.monotonic() - started < 0.5  # profile wait, not the 1 s default
    assert body.durations == {"wave": 0.01}
    assert body.calls.count("profile.describe") == 2


@pytest.mark.parametrize("invalid", ["NaN", "Infinity", -1, 10**400])
def test_invalid_refresh_preserves_cache_until_next_ttl(invalid):
    profile = {"groups": {"wave": {"duration_s": 0.5}}}
    body = _body(profile)
    profile["groups"]["wave"]["duration_s"] = invalid
    body._durations_checked_at -= 3600
    body._refresh_durations()
    assert body.durations == {"wave": 0.5}
    body._refresh_durations()
    assert body.calls.count("profile.describe") == 2


def test_fresh_durations_are_not_refetched_on_every_action():
    profile = {"groups": {"wave": {"duration_s": 0.01}}}
    body = _body(profile)
    assert body._play("wave")
    assert body._play("wave")
    assert body.calls.count("profile.describe") == 1


def test_failed_refresh_keeps_last_good_durations_and_waits_for_ttl():
    profile = {"groups": {"wave": {"duration_s": 0.01}}}
    body = _body(profile)
    profile["fail"] = True
    body._durations_checked_at -= 3600
    assert body._play("wave")
    assert body.durations == {"wave": 0.01}  # not wiped by the failed refresh
    assert body._play("wave")  # immediate retry would hammer a sick bridge
    assert body.calls.count("profile.describe") == 2
