"""Unit tests for Tsuchi's durable enqueue when it records Work updates."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4, uuid5

import pytest
from tsuchi import models
from tsuchi.repository import Repository


@pytest.fixture
def storage(tmp_path):
    repo = Repository(tmp_path)
    repo.initialize()
    room = repo.get_or_create_default_group_chat_room()

    def participant(name):
        return repo.create_group_chat_participant(
            room.id,
            models.GroupChatParticipantInput(
                display_name=name,
                kind="external_agent",
                token_hash=uuid4().hex,
            ),
        )

    owner = participant("Dot")
    computer = repo.register_work_machine(
        models.WorkMachineRegister(
            id=uuid4(),
            role="remote",
            os="windows",
            hostname="desk",
            display_name="Desk",
        )
    )
    project = repo.create_work_project(
        models.WorkProjectInput(
            title="Project", root_path="C:/Project", machine_id=computer.id
        )
    )
    thread = repo.create_work_thread(
        models.WorkThreadInput(
            project_id=project.id,
            title="Fix [bug]",
            harness="codex",
            origin_participant_id=owner.id,
        )
    )

    def subscribe(
        who, *, filters=None, event_name="work.thread_updated", expired=False
    ):
        return repo.create_group_chat_subscription(
            room.id,
            models.GroupChatEventSubscriptionInput(
                participant_id=who.id,
                event_name=event_name,
                filters=filters or {},
                callback_url="https://callback.example.test/webhook",
                signing_secret="test secret",
                expires_at=datetime.now(UTC) + timedelta(hours=-1 if expired else 1),
            ),
        )

    def create_run():
        return repo.create_work_run(
            thread.id, models.WorkRunInput(prompt="Fix the bug")
        )

    return SimpleNamespace(
        repo=repo,
        models=models,
        room=room,
        owner=owner,
        computer=computer,
        project=project,
        thread=thread,
        participant=participant,
        subscribe=subscribe,
        create_run=create_run,
    )


def test_work_webhook_filter_matches_only_intended_subscriptions(storage):
    own = storage.subscribe(storage.owner)
    storage.subscribe(storage.participant("Default filter"))
    storage.subscribe(
        storage.participant("Another thread"),
        filters={
            "origin_only": False,
            "thread_id": str(uuid4()),
        },
    )
    everyone = storage.subscribe(
        storage.participant("This thread"),
        filters={
            "origin_only": False,
            "thread_id": str(storage.thread.id),
        },
    )
    storage.subscribe(
        storage.participant("Expired"), filters={"origin_only": False}, expired=True
    )
    storage.subscribe(
        storage.participant("For tags"), event_name="group_chat.turn_requested"
    )

    run = storage.create_run()
    storage.repo.update_work_run(
        run.id,
        storage.models.WorkRunUpdate(
            status="completed",
            final_message="Fixed the bug.",
            expected_version=run.version,
        ),
    )
    deliveries = storage.repo.list_group_chat_webhook_deliveries(status="pending")
    assert {delivery.subscription_id for delivery in deliveries} == {
        own.id,
        everyone.id,
    }
    for delivery in deliveries:
        assert delivery.message_id is None
        assert delivery.payload == {
            "event_type": "work.thread_updated",
            "trigger": "completed",
            "thread_id": str(storage.thread.id),
            "thread_title": "Fix [bug]",
            "thread_url": f"#work/{storage.thread.id}",
            "thread_link": f"[Fix (bug)](#work/{storage.thread.id})",
            "project_id": str(storage.project.id),
            "machine_id": str(storage.computer.id),
            "machine_name": "Desk",
            "harness": "codex",
            "run_status": "completed",
            "origin_participant_id": str(storage.owner.id),
            "pending_requests": [],
            "message": "Fixed the bug.",
            "error": None,
        }
    assert storage.repo.get_work_thread(storage.thread.id).run_status == "completed"


def test_work_pending_event_has_stable_id_and_preview(storage):
    sub = storage.subscribe(storage.owner)
    run = storage.create_run()
    question = storage.models.WorkPendingRequest(
        id="question-id",
        run_id=run.id,
        kind="question",
        title="Choose",
        prompt="Choose one." * 500,
    )
    storage.repo.upsert_work_pending_request(storage.thread.id, question)
    storage.repo.upsert_work_pending_request(storage.thread.id, question)
    (delivery,) = storage.repo.list_group_chat_webhook_deliveries()
    assert delivery.id == uuid5(sub.id, str(uuid5(run.id, "work-pending:question-id")))
    assert delivery.seq == 1
    assert delivery.payload["trigger"] == "pending_request"
    assert delivery.payload["run_status"] == "waiting"
    assert delivery.payload["pending_requests"][0]["id"] == "question-id"
    assert len(delivery.payload["pending_requests"][0]["prompt"]) == 1000
    assert len(delivery.payload["message"]) == 4000
    assert storage.repo.get_work_thread(storage.thread.id).run_status == "waiting"


@pytest.mark.parametrize(
    ("status", "trigger", "error"),
    [
        ("completed", "completed", None),
        ("failed", "failed", "Desk went offline before this turn finished."),
        ("interrupted", "cancelled", None),
        ("cancelled", "cancelled", None),
    ],
)
def test_work_terminal_event_enqueued_once_per_run(storage, status, trigger, error):
    sub = storage.subscribe(storage.owner)
    run = storage.create_run()
    if status == "cancelled":
        storage.repo.cancel_work_run(run.id)
        storage.repo.cancel_work_run(run.id)
    else:
        updated = storage.repo.update_work_run(
            run.id,
            storage.models.WorkRunUpdate(
                status=status,
                machine_id=storage.computer.id,
                error=error,
                expected_version=run.version,
            ),
        )
        storage.repo.update_work_run(
            run.id,
            storage.models.WorkRunUpdate(
                status=status,
                expected_version=updated.version,
                wakeup_delivered=True,
            ),
        )
    (delivery,) = storage.repo.list_group_chat_webhook_deliveries()
    assert delivery.id == uuid5(sub.id, str(uuid5(run.id, "work-done")))
    assert delivery.payload["trigger"] == trigger
    assert delivery.payload["run_status"] == status
    assert delivery.payload["error"] == error

    follow_up = storage.create_run()
    storage.repo.cancel_work_run(follow_up.id)
    deliveries = storage.repo.list_group_chat_webhook_deliveries()
    assert [(d.payload["trigger"], d.seq) for d in deliveries] == [
        (trigger, 1),
        ("cancelled", 2),
    ]


def test_webhook_enqueue_is_atomic_with_terminal_state(storage, monkeypatch):
    storage.subscribe(storage.owner)
    run = storage.create_run()

    def fail_enqueue(*_):
        raise RuntimeError("Database write failed")

    monkeypatch.setattr(storage.repo, "_enqueue_group_chat_webhook", fail_enqueue)
    update = storage.models.WorkRunUpdate(
        status="completed", expected_version=run.version
    )
    with pytest.raises(RuntimeError, match="Database write failed"):
        storage.repo.update_work_run(run.id, update)
    assert storage.repo.get_work_run(run.id).status == "queued"
    assert storage.repo.get_work_thread(storage.thread.id).run_status == "queued"
    assert storage.repo.list_group_chat_webhook_deliveries() == []


def test_no_work_event_for_a_revoked_subscription(storage):
    sub = storage.subscribe(storage.owner)
    storage.repo.revoke_group_chat_subscription(sub.id, participant_id=storage.owner.id)
    run = storage.create_run()
    storage.repo.cancel_work_run(run.id)
    assert storage.repo.list_group_chat_webhook_deliveries() == []


def test_work_launch_and_message_request_ids_replay_storage_writes(storage):
    request = storage.models.WorkThreadInput(
        project_id=storage.project.id,
        title="Retry test",
        harness="codex",
        origin_participant_id=storage.owner.id,
        client_request_id="launch",
    )
    launched = storage.repo.create_work_thread(request)
    assert storage.repo.create_work_thread(request).id == launched.id
    assert launched.origin_participant_id == storage.owner.id
    first_run = storage.models.WorkRunInput(
        prompt="Start", client_request_id="launch:initial-run"
    )
    follow_up = storage.models.WorkRunInput(
        prompt="Follow up", mode="queue", client_request_id="send"
    )
    for message in (first_run, follow_up):
        turn = storage.repo.create_work_run(launched.id, message)
        assert storage.repo.create_work_run(launched.id, message).id == turn.id
    assert len(storage.repo.list_work_runs(thread_id=launched.id)) == 2
