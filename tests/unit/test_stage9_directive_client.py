"""Stage 9 unit and integration tests: DirectiveClient, token auth, version negotiation, and FailMode.

SRS references: REQ-5.4, REQ-5.5, REQ-5.6, REQ-5.8, REQ-5.9, REQ-5.10, REQ-10.6, SRS 5.1, SRS 5.2, SRS 5.3.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import time

import pytest

from agent_guardian.bootstrap.directive_client import (
    DECISION_BLOCK,
    DECISION_PROCEED,
    DECISION_TERMINATE,
    DEFAULT_DIRECTIVE_TIMEOUT_SEC,
    LOSS_POLICY_FAIL_CLOSED,
    LOSS_POLICY_FAIL_OPEN,
    LOSS_POLICY_FAIL_SAFE,
    LOSS_POLICY_TERMINATE,
    OP_CLASS_NON_IDEMPOTENT,
    OP_CLASS_READ_ONLY,
    OP_CLASS_UNKNOWN,
    DirectiveClient,
    compute_fail_mode,
)
from agent_guardian.bootstrap.worker import Worker
from agent_guardian.cli.launcher import build_agent_env, generate_run_token
from agent_guardian.cli.main import main as cli_main
from agent_guardian.supervisor.tcp_server import IngestServer
from tests.fakes.fake_supervisor import FakeSupervisor, make_directive_frame


def test_valid_directive_returned_and_negotiated_version_syncs_worker_and_sender():
    assert DEFAULT_DIRECTIVE_TIMEOUT_SEC == 30.0
    token = generate_run_token()
    assert len(token) >= 32

    ingest = IngestServer(0)
    ingest.start()
    try:
        with FakeSupervisor(
            expected_token=token,
            forced_version="1.1",
            gated_tools=["send_email", "delete_row"],
        ) as fake_sup:
            # Worker starts at default "1.0"; handshake with FakeSupervisor negotiates "1.1"
            worker = Worker(
                port=ingest.server_address[1],
                run_id="run-stage9-negotiate",
                protocol_version="1.0",
                run_token=token,
                directive_port=fake_sup.port,
            )
            try:
                assert worker.protocol_version == "1.0"
                assert worker.sender.protocol_version == "1.0"

                corr_id = "11111111-1111-4111-8111-111111111111"
                fake_sup.enqueue_reply(
                    lambda req: make_directive_frame(
                        action="RETRY",
                        correlation_id=req["correlation_id"],
                        parameters={"delay_ms": 120},
                    )
                )

                directive = worker.directive_client.request_directive_sync(
                    {
                        "correlation_id": corr_id,
                        "operation_class": OP_CLASS_READ_ONLY,
                        "http_status": 429,
                    },
                    timeout=2.0,
                )

                assert directive is not None
                assert directive.is_fallback is False
                assert directive.fail_mode is None
                assert directive.action == "RETRY"
                assert directive.correlation_id == corr_id
                assert directive.parameters == {"delay_ms": 120}

                # REQ-5.5: Worker, telemetry Sender, and DirectiveClient all agree on negotiated version
                assert worker.directive_client.negotiated_version == "1.1"
                assert worker.protocol_version == "1.1"
                assert worker.sender.protocol_version == "1.1"
                assert worker.directive_client.gated_tools == frozenset({"send_email", "delete_row"})

                assert len(fake_sup.handshakes) == 1
                assert fake_sup.handshakes[0]["supported_versions"] == ["1.0", "1.1"]
                assert fake_sup.handshakes[0]["run_id"] == "run-stage9-negotiate"
            finally:
                worker.shutdown(exit_status=0)
    finally:
        ingest.stop()


def test_wrong_token_rejected_by_fake_supervisor_without_printing_secret(capsys):
    expected_secret = "super-secret-expected-token-value-111"
    wrong_secret = "wrong-token-value-must-never-print-222"

    with FakeSupervisor(expected_token=expected_secret) as fake_sup:
        client = DirectiveClient(
            port=fake_sup.port,
            run_id="run-stage9-bad-token",
            token=wrong_secret,
            connect_timeout=1.0,
        )
        try:
            res_ro = client.request_directive_sync(
                {"correlation_id": "corr-auth-1", "operation_class": OP_CLASS_READ_ONLY},
                timeout=1.0,
            )
            res_mut = client.request_directive_sync(
                {"correlation_id": "corr-auth-2", "operation_class": OP_CLASS_NON_IDEMPOTENT},
                timeout=1.0,
            )
        finally:
            client.close()

        assert fake_sup.rejected_handshakes >= 1
        assert client.auth_rejected is True

        assert res_ro is not None and res_ro.is_fallback is True
        assert res_ro.fail_mode is not None and res_ro.fail_mode.decision == DECISION_PROCEED

        assert res_mut is not None and res_mut.is_fallback is True
        assert res_mut.fail_mode is not None and res_mut.fail_mode.decision == DECISION_BLOCK

    captured = capsys.readouterr()
    assert "[Agent Guardian] supervision lost:" in captured.err
    assert expected_secret not in captured.err and expected_secret not in captured.out
    assert wrong_secret not in captured.err and wrong_secret not in captured.out
    assert wrong_secret not in repr(client)


def test_timeout_returns_fail_open_for_read_only_and_fail_closed_for_non_idempotent():
    # Pure unit check on compute_fail_mode across policies (REQ-5.8, REQ-10.6)
    assert compute_fail_mode(OP_CLASS_READ_ONLY, LOSS_POLICY_FAIL_SAFE).decision == DECISION_PROCEED
    assert compute_fail_mode(OP_CLASS_NON_IDEMPOTENT, LOSS_POLICY_FAIL_SAFE).decision == DECISION_BLOCK
    assert compute_fail_mode(OP_CLASS_UNKNOWN, LOSS_POLICY_FAIL_SAFE).decision == DECISION_BLOCK
    assert compute_fail_mode(OP_CLASS_NON_IDEMPOTENT, LOSS_POLICY_FAIL_OPEN).decision == DECISION_PROCEED
    assert compute_fail_mode(OP_CLASS_READ_ONLY, LOSS_POLICY_FAIL_CLOSED).decision == DECISION_BLOCK
    assert compute_fail_mode(OP_CLASS_READ_ONLY, LOSS_POLICY_TERMINATE).decision == DECISION_TERMINATE

    token = generate_run_token()
    with FakeSupervisor(expected_token=token, default_delay_sec=0.8) as fake_sup:
        client = DirectiveClient(
            port=fake_sup.port,
            run_id="run-stage9-timeout",
            token=token,
            connect_timeout=1.0,
        )
        try:
            t0 = time.monotonic()
            ro_res = client.request_directive_sync(
                {"correlation_id": "corr-to-ro", "operation_class": OP_CLASS_READ_ONLY},
                timeout=0.12,
            )
            ro_elapsed = time.monotonic() - t0

            t1 = time.monotonic()
            mut_res = client.request_directive_sync(
                {"correlation_id": "corr-to-mut", "operation_class": OP_CLASS_NON_IDEMPOTENT},
                timeout=0.12,
            )
            mut_elapsed = time.monotonic() - t1
        finally:
            client.close()

    assert ro_elapsed < 0.45
    assert mut_elapsed < 0.45

    assert ro_res is not None and ro_res.is_fallback is True
    assert ro_res.fail_mode is not None
    assert ro_res.fail_mode.mode == "fail-open"
    assert ro_res.fail_mode.decision == DECISION_PROCEED
    assert ro_res.should_proceed is True

    assert mut_res is not None and mut_res.is_fallback is True
    assert mut_res.fail_mode is not None
    assert mut_res.fail_mode.mode == "fail-closed"
    assert mut_res.fail_mode.decision == DECISION_BLOCK
    assert mut_res.should_proceed is False


def test_duplicate_directive_ignored_and_expired_or_malformed_directives_rejected():
    token = generate_run_token()
    with FakeSupervisor(expected_token=token) as fake_sup:
        client = DirectiveClient(
            port=fake_sup.port,
            run_id="run-stage9-hygiene",
            token=token,
        )
        try:
            # 1. Valid directive with message_id 'dir-msg-001'
            fake_sup.enqueue_reply(
                make_directive_frame(
                    action="APPROVE",
                    correlation_id="corr-1",
                    message_id="dir-msg-001",
                )
            )
            d1 = client.request_directive_sync({"correlation_id": "corr-1"}, timeout=1.0)
            assert d1 is not None and d1.action == "APPROVE" and d1.message_id == "dir-msg-001"

            # 2. Duplicate message_id 'dir-msg-001' sent alone -> ignored (returns None)
            fake_sup.enqueue_reply(
                make_directive_frame(
                    action="APPROVE",
                    correlation_id="corr-2",
                    message_id="dir-msg-001",
                )
            )
            d_dup = client.request_directive_sync({"correlation_id": "corr-2"}, timeout=1.0)
            assert d_dup is None
            assert client.ignored_duplicate_count == 1

            # 3. Duplicate followed immediately by a fresh directive -> duplicate skipped, fresh returned
            fake_sup.enqueue_reply(
                [
                    make_directive_frame(
                        action="REJECT",
                        correlation_id="corr-3",
                        message_id="dir-msg-001",
                    ),
                    make_directive_frame(
                        action="STEER",
                        correlation_id="corr-3",
                        message_id="dir-msg-003",
                        parameters={"message": "Try another query."},
                    ),
                ]
            )
            d_after_dup = client.request_directive_sync({"correlation_id": "corr-3"}, timeout=1.0)
            assert d_after_dup is not None and d_after_dup.action == "STEER"
            assert client.ignored_duplicate_count == 2

            # 4. Expired directive -> rejected (REQ-5.10)
            fake_sup.enqueue_reply(
                make_directive_frame(
                    action="RETRY",
                    correlation_id="corr-4",
                    message_id="dir-msg-expired",
                    expires_at="2020-01-01T00:00:00Z",
                )
            )
            d_expired = client.request_directive_sync({"correlation_id": "corr-4"}, timeout=1.0)
            assert d_expired is None
            assert client.rejected_count == 1

            # 5. Mismatched correlation_id -> rejected
            fake_sup.enqueue_reply(
                make_directive_frame(
                    action="RETRY",
                    correlation_id="wrong-correlation-id",
                    message_id="dir-msg-wrong-corr",
                )
            )
            d_wrong_corr = client.request_directive_sync({"correlation_id": "corr-5"}, timeout=1.0)
            assert d_wrong_corr is None
            assert client.rejected_count == 2

            # 6. Malformed directive (unknown action / missing expires_at) -> rejected
            fake_sup.enqueue_reply(
                {
                    "type": "DIRECTIVE",
                    "message_id": "dir-msg-malformed",
                    "correlation_id": "corr-6",
                    "action": "UNKNOWN_BOGUS_ACTION",
                }
            )
            d_malformed = client.request_directive_sync({"correlation_id": "corr-6"}, timeout=1.0)
            assert d_malformed is None
            assert client.rejected_count == 3
        finally:
            client.close()


def test_async_path_does_not_block_event_loop_and_supports_cancellation():
    token = generate_run_token()
    with FakeSupervisor(expected_token=token) as fake_sup:
        # First reply delayed 0.16s; second reply delayed 1.0s (for cancellation check)
        fake_sup.enqueue_reply(
            lambda req: make_directive_frame(
                action="FALLBACK_MODEL",
                correlation_id=req["correlation_id"],
                parameters={"model": "gpt-4o"},
            ),
            delay_sec=0.16,
        )
        fake_sup.enqueue_reply(
            lambda req: make_directive_frame(action="APPROVE", correlation_id=req["correlation_id"]),
            delay_sec=1.0,
        )

        client = DirectiveClient(
            port=fake_sup.port,
            run_id="run-stage9-async",
            token=token,
        )

        async def _scenario() -> int:
            ticks = 0
            stop_ticker = asyncio.Event()

            async def _ticker() -> None:
                nonlocal ticks
                while not stop_ticker.is_set():
                    ticks += 1
                    await asyncio.sleep(0.01)

            ticker_task = asyncio.create_task(_ticker())
            try:
                res = await client.request_directive_async(
                    {"correlation_id": "corr-async-1", "operation_class": OP_CLASS_READ_ONLY},
                    timeout=1.5,
                )
                assert res is not None and not res.is_fallback
                assert res.action == "FALLBACK_MODEL"
                assert res.parameters == {"model": "gpt-4o"}
                ticks_during_wait = ticks

                # Cancellation test: cancel mid-wait cleanly without hanging
                pending = asyncio.create_task(
                    client.request_directive_async(
                        {"correlation_id": "corr-async-cancel", "operation_class": OP_CLASS_NON_IDEMPOTENT},
                        timeout=2.0,
                    )
                )
                await asyncio.sleep(0.04)
                pending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await pending

                return ticks_during_wait
            finally:
                stop_ticker.set()
                await ticker_task
                client.close()

        recorded_ticks = asyncio.run(_scenario())
        # During a 160ms non-blocking async wait, a 10ms ticker must fire multiple times
        assert recorded_ticks >= 5


def test_supervisor_killed_mid_run_logs_loss_once_and_never_hangs(capsys):
    token = generate_run_token()
    fake_sup = FakeSupervisor(expected_token=token).start()
    client = DirectiveClient(
        port=fake_sup.port,
        run_id="run-stage9-midrun-kill",
        token=token,
        connect_timeout=0.15,
        max_retries=1,
    )
    try:
        # 1. Healthy exchange before crash
        fake_sup.enqueue_reply(
            make_directive_frame(action="APPROVE", correlation_id="corr-before-kill")
        )
        ok_dir = client.request_directive_sync(
            {"correlation_id": "corr-before-kill", "operation_class": OP_CLASS_NON_IDEMPOTENT},
            timeout=1.0,
        )
        assert ok_dir is not None and not ok_dir.is_fallback and ok_dir.action == "APPROVE"

        # 2. Kill Supervisor mid-run
        fake_sup.stop()

        start = time.monotonic()
        r1 = client.request_directive_sync(
            {"correlation_id": "corr-after-kill-1", "operation_class": OP_CLASS_NON_IDEMPOTENT},
            timeout=0.3,
        )
        r2 = client.request_directive_sync(
            {"correlation_id": "corr-after-kill-2", "operation_class": OP_CLASS_READ_ONLY},
            timeout=0.3,
        )
        r3 = asyncio.run(
            client.request_directive_async(
                {"correlation_id": "corr-after-kill-3", "operation_class": OP_CLASS_NON_IDEMPOTENT},
                timeout=0.3,
            )
        )
        elapsed = time.monotonic() - start

        assert elapsed < 1.2
        assert r1 is not None and r1.is_fallback and r1.fail_mode is not None and r1.fail_mode.decision == DECISION_BLOCK
        assert r2 is not None and r2.is_fallback and r2.fail_mode is not None and r2.fail_mode.decision == DECISION_PROCEED
        assert r3 is not None and r3.is_fallback and r3.fail_mode is not None and r3.fail_mode.decision == DECISION_BLOCK

        err = capsys.readouterr().err
        assert err.count("[Agent Guardian] supervision lost:") == 1
    finally:
        client.close()
        fake_sup.stop()


def test_launcher_passes_and_sitecustomize_pops_run_token_without_printing(tmp_path: Path, capsys):
    env_with_token = build_agent_env(
        port=19123,
        run_id="run-token-env",
        base_env={},
        run_token="tok-check-123",
    )
    assert env_with_token["GUARDIAN_RUN_TOKEN"] == "tok-check-123"

    cleared_env = build_agent_env(
        port=None,
        run_id=None,
        base_env={"GUARDIAN_RUN_TOKEN": "tok-stale", "GUARDIAN_PORT": "19123"},
    )
    assert "GUARDIAN_RUN_TOKEN" not in cleared_env

    db_file = tmp_path / "stage9_token.db"
    marker = tmp_path / "token_status.txt"
    agent_code = (
        "import os, pathlib, sitecustomize\n"
        "env_has_token = 'GUARDIAN_RUN_TOKEN' in os.environ\n"
        "dc = sitecustomize._ACTIVE_WORKER.directive_client\n"
        "tok_len = len(dc._token)\n"
        f"pathlib.Path({str(marker)!r}).write_text(f'{{env_has_token}},{{tok_len}}', encoding='utf-8')\n"
    )
    rc = cli_main(["run", "--db", str(db_file), "--", "python", "-c", agent_code])
    assert rc == 0
    assert marker.read_text(encoding="utf-8") != ""
    env_has_str, tok_len_str = marker.read_text(encoding="utf-8").split(",")
    assert env_has_str == "False"
    assert int(tok_len_str) >= 32
    # Confirm no token announcement appears in launcher output
    captured = capsys.readouterr()
    assert "GUARDIAN_RUN_TOKEN" not in captured.err and "GUARDIAN_RUN_TOKEN" not in captured.out
