import base64
import hmac
import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from itertools import islice
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4, uuid5

from kadan_tracing import carrier, traced
from pydantic import JsonValue, TypeAdapter

from .config import StorageError
from .memory_index import (
    VECTOR_DIM,
    VECTOR_MODEL_HASH,
    build_fts_or_expression,
    compute_memory_vector,
    compute_query_vector,
    extract_entity_candidates,
    extract_query_terms,
    find_similar_vector_pairs,
    fuse_hybrid_rankings,
    normalize_entity,
    pack_vector,
    score_vectors,
)
from .models import (
    DEFAULT_GROUP_CHAT_ROOM_ID,
    PET_FRAME_COUNTS,
    SITE_STATE_MAX_KEY_LENGTH,
    SITE_STATE_MAX_KEYS,
    SITE_STATE_MAX_TOTAL_BYTES,
    SITE_STATE_MAX_VALUE_BYTES,
    Activity,
    Agent,
    AgentHeartbeatState,
    AgentHeartbeatStateUpdate,
    AgentInput,
    AgentRename,
    AgentRoutine,
    AgentRoutineInput,
    AgentRoutineUpdate,
    AgentRun,
    AgentRunState,
    Asset,
    AssetMetadata,
    BuiltinPluginState,
    BuiltinPluginStateInput,
    ChatGptImportCategoryProgress,
    ChatGptImportJob,
    ChatGptImportJobCreate,
    ChatGptImportJobStatus,
    ChatGptImportJobUpdate,
    ChatGptImportLedgerBulkUpsertRequest,
    ChatGptImportLedgerBulkUpsertResponse,
    ChatGptImportLedgerEntry,
    ChatGptImportLedgerKey,
    ChatGptImportLedgerLookupRequest,
    ChatGptImportLedgerLookupResponse,
    ChatGptImportProgress,
    ChatGptImportSummary,
    ConversationCompactionUpdate,
    ConversationMemoryStateUpdate,
    ConversationTaskPage,
    ConversationTaskStatus,
    ExportManifest,
    ExportRevision,
    ExportSite,
    GroupChatDeliveryStatus,
    GroupChatDirectRoomSummary,
    GroupChatEventSubscription,
    GroupChatEventSubscriptionInput,
    GroupChatEventSubscriptionUpdate,
    GroupChatMessage,
    GroupChatMessageInput,
    GroupChatMessagesPage,
    GroupChatMessageWriteResult,
    GroupChatOAuthClient,
    GroupChatOAuthClientInput,
    GroupChatOAuthCode,
    GroupChatOAuthCodeInput,
    GroupChatOAuthToken,
    GroupChatOAuthTokenInput,
    GroupChatOAuthTokenRefresh,
    GroupChatParticipant,
    GroupChatParticipantInput,
    GroupChatParticipantTouch,
    GroupChatParticipantUpdate,
    GroupChatRoom,
    GroupChatRoomUpdate,
    GroupChatSubscriptionStatus,
    GroupChatWebhookDelivery,
    GroupChatWebhookDeliveryUpdate,
    ImageJob,
    ImageJobState,
    MarkdownContent,
    MarkdownResource,
    McpEventSubscription,
    McpEventSubscriptionInput,
    McpEventSubscriptionStatus,
    McpEventSubscriptionUpdate,
    McpOAuthState,
    McpServer,
    McpServerInput,
    McpServerUpdate,
    MemoryDuplicatePair,
    MemoryObservation,
    MemoryObservationInput,
    MemoryObservationReflectInput,
    MemoryRecallHit,
    MemoryRecallRequest,
    MemoryRecallResponse,
    MemorySupersedeInput,
    MemorySupersedeResult,
    Message,
    NetworkAgent,
    NetworkAgentChatMessage,
    NetworkAgentChatSnapshot,
    NetworkAgentChatSyncRequest,
    NetworkAgentChatSyncResult,
    NetworkAgentPetRecord,
    NetworkAgentPetUpload,
    NetworkAgentQueuedMessage,
    NetworkAgentQueuedMessageAck,
    NetworkAgentQueuedMessageInput,
    NetworkAgentQueuedStatus,
    NetworkAgentUpsert,
    OnceTimerSchedule,
    OwnedPersonaUpdate,
    OwnerAuthRecord,
    OwnerPasswordUpdate,
    OwnerPasswordVerifyResult,
    OwnerSession,
    OwnerSessionInput,
    OwnerSessionKind,
    OwnerSessionsRevoked,
    PetJob,
    PetManifest,
    PetRef,
    PetReferenceMode,
    PetRejection,
    PetState,
    PluginJob,
    PluginJobState,
    PluginWatch,
    PluginWatchInput,
    PluginWatchMode,
    PluginWatchStatus,
    PluginWatchUpdate,
    ReferenceSnapshot,
    RegularChatMemoryCursorUpdate,
    RegularChatMessage,
    RegularChatMessageBatchInput,
    RegularChatMessageBatchResult,
    RegularChatMessageInput,
    RegularChatMessagesPage,
    RegularChatMessageWriteResult,
    RegularChatThread,
    RegularChatThreadInput,
    RegularChatThreadPage,
    RegularChatThreadUpdate,
    RegularChatThreadWriteResult,
    RemoteAccessSettings,
    RemoteAccessSettingsUpdate,
    RequestReference,
    Resource,
    ResourceInput,
    ResourceKind,
    ResourceRecord,
    ResourceVersion,
    RoutineObservationEntry,
    RoutineRun,
    RoutineRunBucket,
    RoutineRunClaim,
    RoutineRunCreate,
    RoutineRunEvent,
    RoutineRunEventInput,
    RoutineRunPage,
    RoutineRunSource,
    RoutineRunStatus,
    RoutineRunUpdate,
    RoutineTriggerInput,
    RoutineTriggerResult,
    RunEvent,
    Runner,
    Site,
    SiteFileEntry,
    SiteRollback,
    SiteSource,
    SiteStateEntry,
    SiteStateItem,
    SiteStateKeyDeleteResult,
    SiteStateKeyPut,
    SiteStatePatch,
    SiteStatePut,
    SiteStateSnapshot,
    SiteUpdate,
    SiteVersion,
    SiteVersionDetail,
    Stats,
    T3ThreadWatch,
    T3ThreadWatchInput,
    T3ThreadWatchUpdate,
    UserProfile,
    UserProfileUpdate,
    WorkActivityInput,
    WorkActivityItem,
    WorkBucket,
    WorkHarnessConfig,
    WorkHarnessConfigInput,
    WorkMachine,
    WorkMachineHeartbeat,
    WorkMachineRegister,
    WorkMachineUpdate,
    WorkPendingRequest,
    WorkPendingRequestResponse,
    WorkProject,
    WorkProjectInput,
    WorkProjectUpdate,
    WorkRun,
    WorkRunClaimInput,
    WorkRunInput,
    WorkRunStatus,
    WorkRunUpdate,
    WorkSettings,
    WorkSettingsUpdate,
    WorkSyncActivityInput,
    WorkSyncImportRequest,
    WorkSyncRequest,
    WorkSyncResponse,
    WorkSyncSnapshot,
    WorkThread,
    WorkThreadInput,
    WorkThreadOrganize,
    WorkThreadUpdate,
    _require_aware,
    pet_step_order,
    resource_adapter,
    resource_input_adapter,
    utc_now,
    work_machine_online,
)
from .owner_passwords import hash_password, verify_password
from .routine_schedules import compute_next_run_at, iso_utc
from .site_storage import DEFAULT_SITE_MAX_RETAINED_VERSIONS
from .transcript_migration import upgrade_transcripts
from .work_schema import (
    LEGACY_HOST_MACHINE_ID,
    ensure_legacy_host_machine,
    upgrade_work_storage,
)


def search_expression(query: str) -> str:
    """Treat punctuation and FTS operators as text, never SQL/FTS syntax."""
    tokens = re.findall(r"\w+", query, flags=re.UNICODE)
    if len(tokens) > 30:
        raise StorageError("Resource searches cannot exceed 30 words.", 422)
    return " AND ".join(f'"{token}"*' for token in tokens)


def resource_search_text(resource: Resource) -> str:
    parts = [resource.title, resource.markdown, *resource.tags]
    if resource.kind == ResourceKind.MEMORY:
        parts.extend(resource.entities)
        parts.extend(resource.cues)
    parts.extend(f"{source.label} {source.url}" for source in resource.sources)
    if resource.deck:
        for slide in resource.deck.slides:
            parts.extend([slide.title, slide.body, slide.notes])
    for message in resource.messages:
        parts.append(message.content)
        parts.extend(f"{source.label} {source.url}" for source in message.sources)
    return "\n".join(parts)


def asset_references(resource: ResourceInput) -> set[UUID]:
    refs = set(resource.attachment_ids)
    for message in resource.messages:
        refs.update(message.attachment_ids)
    if resource.deck:
        refs.update(
            slide.image_asset_id
            for slide in resource.deck.slides
            if slide.image_asset_id
        )
    return refs


SPACE_PARENTS = frozenset({ResourceKind.SPACE})
FOLDER_PARENTS = frozenset({ResourceKind.FOLDER})
PAGE_PARENTS = frozenset({ResourceKind.FOLDER, ResourceKind.SPACE})
MAX_GROUP_CHAT_OAUTH_CLIENTS = 200
STALE_OAUTH_CLIENT_MAX_AGE = timedelta(hours=24)
CONSUMED_OAUTH_CODE_RETENTION = timedelta(hours=1)
REVOKED_OAUTH_TOKEN_RETENTION = timedelta(days=30)
PARENT_ERRORS = {
    SPACE_PARENTS: "Parent must be an active Space in this namespace",
    FOLDER_PARENTS: "Parent must be an active folder in this namespace",
    PAGE_PARENTS: "Parent must be an active folder or Space in this namespace",
}


def parent_kinds(kind: ResourceKind) -> frozenset[ResourceKind]:
    """Folders hold folders, Spaces and decks; anything else may sit in a Space."""
    if kind == ResourceKind.FOLDER:
        return FOLDER_PARENTS
    if kind in {ResourceKind.SPACE, ResourceKind.DECK}:
        return PAGE_PARENTS
    return SPACE_PARENTS


site_files_adapter = TypeAdapter(list[SiteFileEntry])


class DeletedAgentAssets(list[UUID]):
    """Asset IDs removed on agent deletion, also carrying deleted site IDs."""

    def __init__(self, asset_ids: list[UUID], site_ids: list[UUID]):
        super().__init__(asset_ids)
        self.site_ids = site_ids


def _validate_site_state_key(key: str) -> str:
    if not isinstance(key, str) or not key or not key.strip():
        raise StorageError("Site state key cannot be empty", 422)
    if len(key) > SITE_STATE_MAX_KEY_LENGTH:
        raise StorageError(
            f"Site state key exceeds the {SITE_STATE_MAX_KEY_LENGTH}-character limit",
            422,
        )
    if "\x00" in key or any(ord(ch) < 32 or ord(ch) == 127 for ch in key):
        raise StorageError(
            "Site state key cannot contain NUL bytes or control characters", 422
        )
    return key


def _serialize_site_state_value(key: str, value: JsonValue) -> tuple[str, int]:
    try:
        serialized = json.dumps(
            value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        )
    except (TypeError, ValueError) as error:
        raise StorageError(
            f"State value for key '{key}' must be valid JSON", 422
        ) from error
    size_bytes = len(serialized.encode("utf-8"))
    if size_bytes > SITE_STATE_MAX_VALUE_BYTES:
        raise StorageError(
            f"State value for key '{key}' exceeds the {SITE_STATE_MAX_VALUE_BYTES}-byte limit",
            413,
        )
    return serialized, size_bytes


class Repository:
    max_group_chat_oauth_clients: int = MAX_GROUP_CHAT_OAUTH_CLIENTS

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.database_path = data_dir / "tsuchi.sqlite3"

    def initialize(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.database_path)) as db:
            db.executescript("""
                PRAGMA journal_mode = WAL;
                PRAGMA foreign_keys = OFF;
                CREATE TABLE IF NOT EXISTS agents (
                    key TEXT PRIMARY KEY, name TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runners (
                    runner_id TEXT PRIMARY KEY, worker_id TEXT NOT NULL UNIQUE,
                    capacity INTEGER NOT NULL CHECK(capacity > 0), lease_expires_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runner_assignments (
                    agent_key TEXT PRIMARY KEY REFERENCES agents(key),
                    runner_id TEXT NOT NULL REFERENCES runners(runner_id)
                );
                CREATE TABLE IF NOT EXISTS resources (
                    id TEXT PRIMARY KEY, agent_key TEXT NOT NULL REFERENCES agents(key),
                    kind TEXT NOT NULL, parent_id TEXT, deleted INTEGER NOT NULL,
                    updated_at TEXT NOT NULL, data TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS resources_namespace ON resources(agent_key, deleted, kind);
                CREATE INDEX IF NOT EXISTS resources_parent ON resources(agent_key, parent_id, deleted);
                CREATE VIRTUAL TABLE IF NOT EXISTS resource_search USING fts5(
                    id UNINDEXED, agent_key UNINDEXED, text, tokenize='unicode61'
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
                    id UNINDEXED,
                    agent_key UNINDEXED,
                    title,
                    entities,
                    cues,
                    tags,
                    markdown,
                    tokenize='porter unicode61'
                );
                CREATE TABLE IF NOT EXISTS memory_entities (
                    agent_key TEXT NOT NULL REFERENCES agents(key),
                    entity_norm TEXT NOT NULL,
                    entity_display TEXT NOT NULL,
                    memory_id TEXT NOT NULL REFERENCES resources(id),
                    PRIMARY KEY (agent_key, entity_norm, memory_id)
                );
                CREATE INDEX IF NOT EXISTS memory_entities_lookup
                    ON memory_entities(agent_key, entity_norm);
                CREATE INDEX IF NOT EXISTS memory_entities_memory
                    ON memory_entities(agent_key, memory_id);
                CREATE TABLE IF NOT EXISTS memory_links (
                    agent_key TEXT NOT NULL REFERENCES agents(key),
                    source_memory_id TEXT NOT NULL REFERENCES resources(id),
                    target_memory_id TEXT NOT NULL REFERENCES resources(id),
                    relation TEXT NOT NULL,
                    weight REAL NOT NULL DEFAULT 1.0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (agent_key, source_memory_id, target_memory_id, relation)
                );
                CREATE INDEX IF NOT EXISTS memory_links_source
                    ON memory_links(agent_key, source_memory_id);
                CREATE INDEX IF NOT EXISTS memory_links_target
                    ON memory_links(agent_key, target_memory_id);
                CREATE TABLE IF NOT EXISTS memory_vectors (
                    memory_id TEXT PRIMARY KEY REFERENCES resources(id),
                    agent_key TEXT NOT NULL REFERENCES agents(key),
                    dim INTEGER NOT NULL,
                    model TEXT NOT NULL,
                    vec BLOB NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS memory_vectors_agent
                    ON memory_vectors(agent_key, model);
                CREATE TABLE IF NOT EXISTS memory_observations (
                    id TEXT PRIMARY KEY,
                    agent_key TEXT NOT NULL REFERENCES agents(key),
                    conversation_id TEXT,
                    observed_date TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    content TEXT NOT NULL,
                    entities_json TEXT NOT NULL,
                    importance REAL NOT NULL DEFAULT 0.6,
                    compacted INTEGER NOT NULL DEFAULT 0,
                    source_through_message_id TEXT
                );
                CREATE INDEX IF NOT EXISTS memory_observations_agent
                    ON memory_observations(agent_key, compacted, observed_date DESC, created_at DESC);
                CREATE TABLE IF NOT EXISTS revisions (
                    agent_key TEXT NOT NULL REFERENCES agents(key), resource_id TEXT NOT NULL,
                    version INTEGER NOT NULL, created_at TEXT NOT NULL, snapshot TEXT NOT NULL,
                    PRIMARY KEY (agent_key, resource_id, version)
                );
                CREATE TABLE IF NOT EXISTS assets (
                    id TEXT PRIMARY KEY, agent_key TEXT NOT NULL REFERENCES agents(key),
                    deleted INTEGER NOT NULL, is_image INTEGER NOT NULL,
                    updated_at TEXT NOT NULL, data TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS assets_namespace ON assets(agent_key, deleted, is_image);
                CREATE TABLE IF NOT EXISTS pet_jobs (
                    id TEXT PRIMARY KEY, agent_key TEXT NOT NULL REFERENCES agents(key),
                    status TEXT NOT NULL, updated_at TEXT NOT NULL, data TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS pet_jobs_namespace ON pet_jobs(agent_key, updated_at);
                CREATE INDEX IF NOT EXISTS pet_jobs_status ON pet_jobs(status);
                CREATE TABLE IF NOT EXISTS agent_runs (
                    id TEXT PRIMARY KEY, agent_key TEXT NOT NULL REFERENCES agents(key),
                    conversation_id TEXT NOT NULL REFERENCES resources(id),
                    status TEXT NOT NULL, updated_at TEXT NOT NULL, data TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS agent_runs_conversation ON agent_runs(agent_key, conversation_id);
                CREATE INDEX IF NOT EXISTS agent_runs_status ON agent_runs(status);
                CREATE TABLE IF NOT EXISTS image_jobs (
                    id TEXT PRIMARY KEY, agent_key TEXT NOT NULL REFERENCES agents(key),
                    run_id TEXT NOT NULL REFERENCES agent_runs(id),
                    conversation_id TEXT NOT NULL REFERENCES resources(id),
                    request_id TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL, updated_at TEXT NOT NULL, data TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS image_jobs_status ON image_jobs(status);
                CREATE TABLE IF NOT EXISTS builtin_plugins (
                    slug TEXT PRIMARY KEY,
                    updated_at TEXT NOT NULL,
                    data TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS plugin_jobs (
                    id TEXT PRIMARY KEY,
                    plugin_slug TEXT NOT NULL,
                    job_kind TEXT NOT NULL,
                    agent_key TEXT NOT NULL REFERENCES agents(key),
                    run_id TEXT NOT NULL REFERENCES agent_runs(id),
                    conversation_id TEXT NOT NULL REFERENCES resources(id),
                    request_id TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    data TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS plugin_jobs_status ON plugin_jobs(status);
                CREATE INDEX IF NOT EXISTS plugin_jobs_conversation
                    ON plugin_jobs(agent_key, conversation_id);
                CREATE TABLE IF NOT EXISTS activity (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent_key TEXT NOT NULL REFERENCES agents(key), data TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS activity_namespace ON activity(agent_key, sequence);
                CREATE TABLE IF NOT EXISTS mcp_servers (
                    id TEXT PRIMARY KEY,
                    slug TEXT NOT NULL UNIQUE,
                    updated_at TEXT NOT NULL,
                    data TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS mcp_oauth_states (
                    state TEXT PRIMARY KEY,
                    server_id TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    data TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS mcp_event_subscriptions (
                    id TEXT PRIMARY KEY,
                    server_id TEXT NOT NULL,
                    event_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    data TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS mcp_event_subscriptions_server
                    ON mcp_event_subscriptions(server_id, status);
                CREATE TABLE IF NOT EXISTS t3_thread_watches (
                    id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    data TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS t3_thread_watches_status ON t3_thread_watches(status, updated_at);
                CREATE TABLE IF NOT EXISTS plugin_watches (
                    id TEXT PRIMARY KEY,
                    server_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    data TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS plugin_watches_status
                    ON plugin_watches(status, updated_at);
                CREATE INDEX IF NOT EXISTS plugin_watches_server
                    ON plugin_watches(server_id, status);
                CREATE TABLE IF NOT EXISTS group_chat_rooms (
                    id TEXT PRIMARY KEY,
                    updated_at TEXT NOT NULL,
                    data TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS group_chat_participants (
                    id TEXT PRIMARY KEY,
                    room_id TEXT NOT NULL REFERENCES group_chat_rooms(id),
                    handle TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    token_hash TEXT UNIQUE,
                    updated_at TEXT NOT NULL,
                    data TEXT NOT NULL,
                    UNIQUE(room_id, handle)
                );
                CREATE INDEX IF NOT EXISTS group_chat_participants_room
                    ON group_chat_participants(room_id, kind);
                CREATE INDEX IF NOT EXISTS group_chat_participants_token
                    ON group_chat_participants(token_hash);
                CREATE TABLE IF NOT EXISTS group_chat_messages (
                    id TEXT PRIMARY KEY,
                    room_id TEXT NOT NULL REFERENCES group_chat_rooms(id),
                    seq INTEGER NOT NULL,
                    sender_scope TEXT NOT NULL,
                    client_request_id TEXT,
                    created_at TEXT NOT NULL,
                    data TEXT NOT NULL,
                    UNIQUE(room_id, seq),
                    UNIQUE(room_id, sender_scope, client_request_id)
                );
                CREATE INDEX IF NOT EXISTS group_chat_messages_room_seq
                    ON group_chat_messages(room_id, seq);
                CREATE TABLE IF NOT EXISTS group_chat_event_subscriptions (
                    id TEXT PRIMARY KEY,
                    room_id TEXT NOT NULL REFERENCES group_chat_rooms(id),
                    participant_id TEXT NOT NULL REFERENCES group_chat_participants(id),
                    event_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    data TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS group_chat_subs_participant
                    ON group_chat_event_subscriptions(participant_id, status);
                CREATE INDEX IF NOT EXISTS group_chat_subs_room_event
                    ON group_chat_event_subscriptions(room_id, event_name, status);
                CREATE TABLE IF NOT EXISTS group_chat_webhook_deliveries (
                    id TEXT PRIMARY KEY,
                    subscription_id TEXT NOT NULL REFERENCES group_chat_event_subscriptions(id),
                    room_id TEXT NOT NULL REFERENCES group_chat_rooms(id),
                    participant_id TEXT NOT NULL REFERENCES group_chat_participants(id),
                    seq INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    next_attempt_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    data TEXT NOT NULL,
                    UNIQUE(subscription_id, room_id, seq)
                );
                CREATE INDEX IF NOT EXISTS group_chat_deliveries_pending
                    ON group_chat_webhook_deliveries(status, next_attempt_at);
                CREATE TABLE IF NOT EXISTS group_chat_oauth_clients (
                    client_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    data TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS group_chat_oauth_codes (
                    code_hash TEXT PRIMARY KEY,
                    participant_id TEXT NOT NULL REFERENCES group_chat_participants(id),
                    expires_at TEXT NOT NULL,
                    consumed_at TEXT,
                    data TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS group_chat_oauth_codes_expires
                    ON group_chat_oauth_codes(expires_at);
                CREATE TABLE IF NOT EXISTS group_chat_oauth_tokens (
                    id TEXT PRIMARY KEY,
                    room_id TEXT NOT NULL REFERENCES group_chat_rooms(id),
                    participant_id TEXT NOT NULL REFERENCES group_chat_participants(id),
                    access_token_hash TEXT NOT NULL UNIQUE,
                    refresh_token_hash TEXT NOT NULL UNIQUE,
                    revoked_at TEXT,
                    updated_at TEXT NOT NULL,
                    data TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS group_chat_oauth_tokens_participant
                    ON group_chat_oauth_tokens(participant_id, revoked_at);
                CREATE TABLE IF NOT EXISTS work_activity (
                    id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL REFERENCES work_threads(id) ON DELETE CASCADE,
                    position INTEGER NOT NULL,
                    run_id TEXT,
                    created_at TEXT NOT NULL,
                    data TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS work_activity_thread ON work_activity(thread_id, position);
                CREATE TABLE IF NOT EXISTS work_harnesses (
                    harness TEXT PRIMARY KEY,
                    updated_at TEXT NOT NULL,
                    data TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS work_settings (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    updated_at TEXT NOT NULL,
                    data TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS user_profile (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    updated_at TEXT NOT NULL,
                    data TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS owner_auth (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    password_updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS remote_access_settings (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    updated_at TEXT NOT NULL,
                    data TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS agent_routines (
                    id TEXT PRIMARY KEY,
                    agent_key TEXT NOT NULL REFERENCES agents(key),
                    next_run_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    data TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS agent_routines_agent_next
                    ON agent_routines(agent_key, next_run_at, id);
                CREATE INDEX IF NOT EXISTS agent_routines_next
                    ON agent_routines(next_run_at, id);
                CREATE TABLE IF NOT EXISTS agent_routine_runs (
                    id TEXT PRIMARY KEY,
                    agent_key TEXT NOT NULL REFERENCES agents(key),
                    source TEXT NOT NULL,
                    routine_id TEXT,
                    idempotency_key TEXT,
                    status TEXT NOT NULL,
                    error_seen_at TEXT,
                    created_at TEXT NOT NULL,
                    finished_at TEXT,
                    updated_at TEXT NOT NULL,
                    data TEXT NOT NULL,
                    UNIQUE(agent_key, idempotency_key)
                );
                CREATE INDEX IF NOT EXISTS agent_routine_runs_agent_status
                    ON agent_routine_runs(agent_key, status, created_at, id);
                CREATE INDEX IF NOT EXISTS agent_routine_runs_agent_routine
                    ON agent_routine_runs(agent_key, routine_id, created_at);
                CREATE INDEX IF NOT EXISTS agent_routine_runs_agent_settled
                    ON agent_routine_runs(agent_key, finished_at, created_at, id);
                CREATE INDEX IF NOT EXISTS agent_routine_runs_unread_failed
                    ON agent_routine_runs(agent_key, status, error_seen_at);
                CREATE TABLE IF NOT EXISTS agent_heartbeat_state (
                    agent_key TEXT PRIMARY KEY REFERENCES agents(key),
                    updated_at TEXT NOT NULL,
                    data TEXT NOT NULL
                );
                DROP TABLE IF EXISTS agent_dream_dataset_refs;
                DROP TABLE IF EXISTS agent_dream_dataset;
                DROP TABLE IF EXISTS agent_dream_runs;
                DROP TABLE IF EXISTS agent_lora_adapters;
                DROP TABLE IF EXISTS agent_adapter_staging;
                DROP TABLE IF EXISTS agent_dream_settings;
                CREATE TABLE IF NOT EXISTS network_agents (
                    machine_id TEXT PRIMARY KEY,
                    agent_enabled INTEGER NOT NULL DEFAULT 0,
                    online INTEGER NOT NULL DEFAULT 0,
                    last_seen_at TEXT,
                    updated_at TEXT NOT NULL,
                    data TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS network_agents_enabled
                    ON network_agents(agent_enabled, updated_at);
                CREATE TABLE IF NOT EXISTS network_agent_pets (
                    machine_id TEXT PRIMARY KEY REFERENCES network_agents(machine_id) ON DELETE CASCADE,
                    pet_hash TEXT NOT NULL,
                    manifest TEXT NOT NULL,
                    sprite_png BLOB,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS network_agent_chat_messages (
                    machine_id TEXT NOT NULL REFERENCES network_agents(machine_id) ON DELETE CASCADE,
                    message_id TEXT NOT NULL,
                    agent_seq INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    data TEXT NOT NULL,
                    PRIMARY KEY (machine_id, message_id),
                    UNIQUE (machine_id, agent_seq)
                );
                CREATE INDEX IF NOT EXISTS network_agent_chat_messages_seq
                    ON network_agent_chat_messages(machine_id, agent_seq);
                CREATE TABLE IF NOT EXISTS network_agent_queued_messages (
                    id TEXT PRIMARY KEY,
                    machine_id TEXT NOT NULL REFERENCES network_agents(machine_id) ON DELETE CASCADE,
                    client_request_id TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('queued', 'delivered', 'failed', 'cancelled')),
                    sent_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    data TEXT NOT NULL,
                    UNIQUE (machine_id, client_request_id)
                );
                CREATE INDEX IF NOT EXISTS network_agent_queued_messages_pending
                    ON network_agent_queued_messages(machine_id, status, sent_at, id);
                CREATE TABLE IF NOT EXISTS chatgpt_import_jobs (
                    id TEXT PRIMARY KEY,
                    agent_key TEXT NOT NULL REFERENCES agents(key),
                    status TEXT NOT NULL CHECK(status IN ('queued', 'running', 'completed', 'failed')),
                    selected_categories_json TEXT NOT NULL,
                    selected_dot_room_id TEXT,
                    staged_zip_path TEXT,
                    source_filename TEXT,
                    progress_json TEXT NOT NULL,
                    checkpoint_json TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    error TEXT,
                    version INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    completed_at TEXT
                );
                CREATE INDEX IF NOT EXISTS chatgpt_import_jobs_agent_created
                    ON chatgpt_import_jobs(agent_key, created_at DESC, id);
                CREATE INDEX IF NOT EXISTS chatgpt_import_jobs_status
                    ON chatgpt_import_jobs(status, updated_at);
                CREATE TABLE IF NOT EXISTS chatgpt_import_ledger (
                    agent_key TEXT NOT NULL REFERENCES agents(key),
                    source_type TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    kadan_id TEXT NOT NULL,
                    source_updated_at TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (agent_key, source_type, source_id)
                );
                CREATE INDEX IF NOT EXISTS chatgpt_import_ledger_kadan
                    ON chatgpt_import_ledger(agent_key, kadan_id);
                CREATE INDEX IF NOT EXISTS chatgpt_import_ledger_type_updated
                    ON chatgpt_import_ledger(agent_key, source_type, updated_at DESC);
                CREATE TABLE IF NOT EXISTS sites (
                    id TEXT PRIMARY KEY,
                    agent_key TEXT NOT NULL REFERENCES agents(key),
                    slug TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    current_version_id TEXT,
                    latest_version_number INTEGER NOT NULL DEFAULT 0 CHECK(latest_version_number >= 0),
                    state_revision INTEGER NOT NULL DEFAULT 0 CHECK(state_revision >= 0),
                    state_updated_at TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(agent_key, slug)
                );
                CREATE INDEX IF NOT EXISTS sites_agent_updated
                    ON sites(agent_key, updated_at DESC, id);
                CREATE INDEX IF NOT EXISTS sites_slug
                    ON sites(slug);
                CREATE TABLE IF NOT EXISTS site_versions (
                    id TEXT PRIMARY KEY,
                    site_id TEXT NOT NULL REFERENCES sites(id) ON DELETE CASCADE,
                    version_number INTEGER NOT NULL CHECK(version_number >= 1),
                    summary TEXT NOT NULL DEFAULT '',
                    entry_file TEXT NOT NULL DEFAULT 'index.html',
                    file_count INTEGER NOT NULL CHECK(file_count >= 0),
                    total_bytes INTEGER NOT NULL CHECK(total_bytes >= 0),
                    source TEXT NOT NULL CHECK(source IN ('agent', 'work', 'import', 'manual')),
                    files_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(site_id, version_number)
                );
                CREATE INDEX IF NOT EXISTS site_versions_site_number
                    ON site_versions(site_id, version_number DESC);
                CREATE TABLE IF NOT EXISTS site_state (
                    site_id TEXT NOT NULL REFERENCES sites(id) ON DELETE CASCADE,
                    key TEXT NOT NULL,
                    value_json TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL CHECK(size_bytes >= 0),
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (site_id, key)
                );
                CREATE INDEX IF NOT EXISTS site_state_site_updated
                    ON site_state(site_id, updated_at DESC);
                CREATE TABLE IF NOT EXISTS regular_chat_threads (
                    id TEXT PRIMARY KEY,
                    agent_key TEXT NOT NULL REFERENCES agents(key),
                    title TEXT NOT NULL,
                    external_source TEXT,
                    external_id TEXT,
                    memory_cursor TEXT,
                    message_count INTEGER NOT NULL DEFAULT 0,
                    last_message_at TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    data TEXT NOT NULL,
                    UNIQUE(agent_key, external_source, external_id)
                );
                CREATE INDEX IF NOT EXISTS regular_chat_threads_agent_activity
                    ON regular_chat_threads(agent_key, updated_at DESC, id DESC);
                CREATE INDEX IF NOT EXISTS regular_chat_threads_external
                    ON regular_chat_threads(agent_key, external_source, external_id);
                CREATE TABLE IF NOT EXISTS regular_chat_messages (
                    id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL REFERENCES regular_chat_threads(id) ON DELETE CASCADE,
                    agent_key TEXT NOT NULL REFERENCES agents(key),
                    seq INTEGER NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    external_id TEXT,
                    created_at TEXT NOT NULL,
                    data TEXT NOT NULL,
                    UNIQUE(thread_id, seq),
                    UNIQUE(thread_id, external_id)
                );
                CREATE INDEX IF NOT EXISTS regular_chat_messages_thread_seq
                    ON regular_chat_messages(thread_id, seq);
                CREATE INDEX IF NOT EXISTS regular_chat_messages_thread_created
                    ON regular_chat_messages(thread_id, created_at, seq);
                CREATE INDEX IF NOT EXISTS regular_chat_messages_agent
                    ON regular_chat_messages(agent_key, thread_id);
                CREATE VIRTUAL TABLE IF NOT EXISTS regular_chat_search USING fts5(
                    thread_id UNINDEXED,
                    agent_key UNINDEXED,
                    title,
                    content,
                    tokenize='unicode61'
                );
            """)
            # Serialize migrations for existing storage volumes.
            db.execute("BEGIN IMMEDIATE")
            self._migrate_delivery_uniqueness(db)
            columns = {row[1] for row in db.execute("PRAGMA table_info(agents)")}
            if "selected_pet_id" not in columns:
                db.execute("ALTER TABLE agents ADD COLUMN selected_pet_id TEXT")
            if "persona_id" not in columns:
                db.execute("ALTER TABLE agents ADD COLUMN persona_id TEXT")
            upgrade_work_storage(db)
            upgrade_transcripts(db)
            self._backfill_memory_index(db)
            self._backfill_regular_chat_search(db)
            db.commit()

    @contextmanager
    def connect(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.database_path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA busy_timeout = 30000")
        try:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def health(self) -> None:
        with self.connect() as db:
            db.execute("SELECT count(*) FROM agents").fetchone()

    @staticmethod
    def _runner(db: sqlite3.Connection, runner_id: str) -> Runner:
        row = db.execute(
            "SELECT * FROM runners WHERE runner_id = ?", (runner_id,)
        ).fetchone()
        if row is None:
            raise StorageError("Runner not found", 404)
        return Runner(
            **dict(row),
            agent_keys=[
                r[0]
                for r in db.execute(
                    "SELECT agent_key FROM runner_assignments WHERE runner_id = ? ORDER BY agent_key",
                    (runner_id,),
                )
            ],
        )

    def list_runners(self) -> list[Runner]:
        with self.connect() as db:
            return [
                self._runner(db, row[0])
                for row in db.execute(
                    "SELECT runner_id FROM runners ORDER BY runner_id"
                )
            ]

    def _expire_agent_runs(self, db: sqlite3.Connection, key: str) -> None:
        now = utc_now()
        for row in db.execute(
            "SELECT data FROM agent_runs WHERE agent_key = ? AND status = 'running'",
            (key,),
        ).fetchall():
            run = AgentRun.model_validate_json(row[0])
            self._save_run(
                db,
                run.model_copy(
                    update={
                        "lease_expires_at": now,
                        "version": run.version + 1,
                        "updated_at": now,
                    }
                ),
            )
        for row in db.execute(
            "SELECT data FROM agent_routine_runs WHERE agent_key = ? AND status = 'running'",
            (key,),
        ).fetchall():
            routine_run = RoutineRun.model_validate_json(row[0])
            self._save_routine_run(
                db,
                routine_run.model_copy(
                    update={
                        "lease_expires_at": now,
                        "version": routine_run.version + 1,
                        "updated_at": now,
                    }
                ),
            )

    def register_runner(
        self,
        runner_id: str,
        worker_id: UUID,
        capacity: int = 5,
        expected_worker_id: UUID | None = None,
    ) -> Runner:
        Runner(
            runner_id=runner_id,
            worker_id=worker_id,
            capacity=capacity,
            lease_expires_at=utc_now() + timedelta(seconds=60),
        )
        with self.connect(write=True) as db:
            duplicate = db.execute(
                "SELECT runner_id FROM runners WHERE worker_id = ? AND runner_id != ?",
                (str(worker_id), runner_id),
            ).fetchone()
            if duplicate:
                raise StorageError("Worker already owns another runner identity", 409)
            row = db.execute(
                "SELECT worker_id FROM runners WHERE runner_id = ?", (runner_id,)
            ).fetchone()
            if row is None:
                if expected_worker_id is not None:
                    raise StorageError("Runner ownership changed", 409)
                db.execute(
                    "INSERT INTO runners VALUES (?, ?, ?, ?)",
                    (
                        runner_id,
                        str(worker_id),
                        capacity,
                        (utc_now() + timedelta(seconds=60)).isoformat(),
                    ),
                )
            else:
                current = self._runner(db, runner_id)
                if (
                    current.worker_id != worker_id
                    and current.worker_id != expected_worker_id
                    and current.lease_expires_at > utc_now()
                ):
                    raise StorageError(
                        "Runner replacement requires its current worker ID", 409
                    )
                if capacity < len(current.agent_keys):
                    raise StorageError("Capacity is below assigned agent count", 409)
                if current.worker_id != worker_id:
                    for key in current.agent_keys:
                        self._expire_agent_runs(db, key)
                db.execute(
                    "UPDATE runners SET worker_id = ?, capacity = ?, lease_expires_at = ? WHERE runner_id = ?",
                    (
                        str(worker_id),
                        capacity,
                        (utc_now() + timedelta(seconds=60)).isoformat(),
                        runner_id,
                    ),
                )
            return self._runner(db, runner_id)

    def assign_runner(self, runner_id: str, worker_id: UUID) -> Runner:
        with self.connect(write=True) as db:
            runner = self._runner(db, runner_id)
            if runner.worker_id != worker_id or runner.lease_expires_at <= utc_now():
                raise StorageError("Runner ownership changed", 409)
            rows = db.execute(
                "SELECT key FROM agents WHERE key NOT IN (SELECT agent_key FROM runner_assignments) "
                "ORDER BY created_at, key LIMIT ?",
                (runner.capacity - len(runner.agent_keys),),
            ).fetchall()
            db.executemany(
                "INSERT INTO runner_assignments VALUES (?, ?)",
                [(row[0], runner_id) for row in rows],
            )
            return self._runner(db, runner_id)

    def reassign_agent(
        self, key: str, runner_id: str | None, expected_runner_id: str | None
    ) -> None:
        with self.connect(write=True) as db:
            self._agent(db, key)
            row = db.execute(
                "SELECT runner_id FROM runner_assignments WHERE agent_key = ?", (key,)
            ).fetchone()
            current = row[0] if row else None
            if current != expected_runner_id:
                raise StorageError("Agent assignment changed", 409)
            if current == runner_id:
                return
            if runner_id is not None:
                runner = self._runner(db, runner_id)
                if len(runner.agent_keys) >= runner.capacity:
                    raise StorageError("Runner is at capacity", 409)
            self._expire_agent_runs(db, key)
            db.execute("DELETE FROM runner_assignments WHERE agent_key = ?", (key,))
            if runner_id is not None:
                db.execute(
                    "INSERT INTO runner_assignments VALUES (?, ?)", (key, runner_id)
                )

    @staticmethod
    def _assigned_worker(db: sqlite3.Connection, key: str, worker_id: UUID) -> None:
        row = db.execute(
            "SELECT r.lease_expires_at FROM runner_assignments a JOIN runners r USING (runner_id) "
            "WHERE a.agent_key = ? AND r.worker_id = ?",
            (key, str(worker_id)),
        ).fetchone()
        if row is None or row[0] <= utc_now().isoformat():
            raise StorageError(
                "Agent run is not owned by this assigned runner worker", 409
            )

    @staticmethod
    def _assigned_runner_for_worker(
        db: sqlite3.Connection, key: str, worker_id: UUID
    ) -> str:
        row = db.execute(
            "SELECT a.runner_id, r.lease_expires_at FROM runner_assignments a "
            "JOIN runners r USING (runner_id) "
            "WHERE a.agent_key = ? AND r.worker_id = ?",
            (key, str(worker_id)),
        ).fetchone()
        if row is None or datetime.fromisoformat(row[1]).astimezone(UTC) <= utc_now():
            raise StorageError(
                "Routine run is not owned by this assigned runner worker", 409
            )
        return row[0]

    @staticmethod
    def _run(db: sqlite3.Connection, key: str, run_id: UUID) -> AgentRun:
        row = db.execute(
            "SELECT data FROM agent_runs WHERE agent_key = ? AND id = ?",
            (key, str(run_id)),
        ).fetchone()
        if row is None:
            raise StorageError("Agent run not found", 404)
        return AgentRun.model_validate_json(row[0])

    @staticmethod
    def _save_run(db: sqlite3.Connection, run: AgentRun) -> None:
        db.execute(
            """INSERT INTO agent_runs VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET status=excluded.status,
                updated_at=excluded.updated_at, data=excluded.data""",
            (
                str(run.id),
                run.agent_key,
                str(run.conversation_id),
                run.status,
                run.updated_at.isoformat(),
                run.model_dump_json(
                    exclude={
                        name
                        for name, empty in (
                            ("references", not run.references),
                            ("trigger_event", run.trigger_event is None),
                        )
                        if empty
                    }
                    or None
                ),
            ),
        )

    @staticmethod
    def _image_job(db: sqlite3.Connection, key: str, job_id: UUID) -> ImageJob:
        row = db.execute(
            "SELECT data FROM image_jobs WHERE agent_key = ? AND id = ?",
            (key, str(job_id)),
        ).fetchone()
        if row is None:
            raise StorageError("Image job not found", 404)
        return ImageJob.model_validate_json(row[0])

    @staticmethod
    def _save_image_job(db: sqlite3.Connection, job: ImageJob) -> None:
        db.execute(
            """INSERT INTO image_jobs VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET status=excluded.status,
                updated_at=excluded.updated_at, data=excluded.data""",
            (
                str(job.id),
                job.agent_key,
                str(job.run_id),
                str(job.conversation_id),
                str(job.request_id),
                job.status,
                job.updated_at.isoformat(),
                job.model_dump_json(),
            ),
        )

    @staticmethod
    def _require_active_conversation(
        db: sqlite3.Connection, key: str, conversation_id: UUID
    ) -> None:
        row = db.execute(
            "SELECT kind, deleted FROM resources WHERE agent_key = ? AND id = ?",
            (key, str(conversation_id)),
        ).fetchone()
        if row is None:
            raise StorageError("Resource not found in this namespace", 404)
        if row[1]:
            raise StorageError("Restore this item from trash before editing it", 409)
        if row[0] != ResourceKind.CONVERSATION.value:
            raise StorageError("Agent runs require an active conversation", 409)

    def _conversation(
        self, db: sqlite3.Connection, key: str, conversation_id: UUID
    ) -> Resource:
        conversation = self._resource(db, key, conversation_id)
        self._active(conversation)
        if conversation.kind != ResourceKind.CONVERSATION:
            raise StorageError("Agent runs require an active conversation", 409)
        return conversation

    def _append_run_message(
        self, db: sqlite3.Connection, key: str, conversation: Resource, message: Message
    ) -> Resource:
        for existing in conversation.messages:
            if existing.id == message.id:
                if existing.model_dump(exclude={"created_at"}) != message.model_dump(
                    exclude={"created_at"}
                ):
                    raise StorageError("This message ID is already in use", 409)
                return conversation
        value = resource_input_adapter.validate_python(
            {
                **conversation.model_dump(exclude=set(ResourceRecord.model_fields)),
                "messages": [*conversation.messages, message],
            }
        )
        return self._update_resource(
            db, key, conversation, value, conversation.version, "message_added"
        )

    @traced("kadan.storage.create_run")
    def create_run(
        self,
        key: str,
        conversation_id: UUID,
        message: Message,
        expected_version: int,
        persona_id: UUID | None = None,
        references: list[RequestReference] | None = None,
    ) -> AgentRun:
        references = references or []
        if len(references) > 3 or len({item.resource_id for item in references}) != len(
            references
        ):
            raise StorageError("Select up to three distinct references", 422)
        if message.role != "user":
            raise StorageError("An agent run must start with a user message", 409)
        with self.connect(write=True) as db:
            conversation = self._conversation(db, key, conversation_id)
            row = db.execute(
                "SELECT data FROM agent_runs WHERE id = ?", (str(message.id),)
            ).fetchone()
            if row is not None:
                existing = AgentRun.model_validate_json(row[0])
                if (
                    existing.agent_key == key
                    and existing.conversation_id == conversation_id
                    and existing.trigger_message_id == message.id
                    and existing.persona_id == persona_id
                    and [
                        (item.resource_id, item.version) for item in existing.references
                    ]
                    == [
                        (item.resource_id, item.expected_version) for item in references
                    ]
                    and any(
                        item.model_dump(exclude={"created_at"})
                        == message.model_dump(exclude={"created_at"})
                        for item in conversation.messages
                    )
                ):
                    return existing
                raise StorageError("This agent run ID is already in use", 409)
            self._check_version(conversation, expected_version)
            if persona_id is not None:
                persona = self._resource(db, key, persona_id)
                self._active(persona)
                if persona.kind != ResourceKind.PERSONA:
                    raise StorageError("Persona must be a persona resource", 409)
            snapshots = []
            for selected in references:
                resource = self._resource(db, key, selected.resource_id)
                self._active(resource)
                if resource.kind not in {ResourceKind.SPACE, ResourceKind.MEMORY}:
                    raise StorageError(
                        "References require Markdown spaces or memories", 409
                    )
                self._check_version(resource, selected.expected_version)
                if (
                    sum(len(item.markdown) for item in snapshots)
                    + len(resource.markdown)
                    > 12000
                ):
                    raise StorageError(
                        "Selected references exceed 12000 characters", 422
                    )
                snapshots.append(
                    ReferenceSnapshot(
                        resource_id=resource.id,
                        kind=resource.kind,
                        title=resource.title,
                        version=resource.version,
                        markdown=resource.markdown,
                    )
                )
            self._append_run_message(db, key, conversation, message)
            now = utc_now()
            run = AgentRun(
                id=message.id,
                trace_parent=carrier().get("traceparent"),
                agent_key=key,
                conversation_id=conversation_id,
                trigger_message_id=message.id,
                persona_id=persona_id,
                references=snapshots,
                version=1,
                created_at=now,
                updated_at=now,
            )
            self._save_run(db, run)
            return run

    @traced("kadan.storage.create_event_run")
    def create_event_run(
        self,
        key: str,
        conversation_id: UUID,
        run_id: UUID,
        origin_run_id: UUID | None,
        event: RunEvent,
    ) -> AgentRun:
        """Queue a run woken by an external event, idempotent by its run ID."""
        with self.connect(write=True) as db:
            row = db.execute(
                "SELECT data FROM agent_runs WHERE id = ?", (str(run_id),)
            ).fetchone()
            if row is not None:
                existing = AgentRun.model_validate_json(row[0])
                if (
                    existing.agent_key == key
                    and existing.conversation_id == conversation_id
                    and existing.trigger_event == event
                ):
                    return existing
                raise StorageError("This agent run ID is already in use", 409)
            self._require_active_conversation(db, key, conversation_id)
            if origin_run_id is not None:
                origin = self._run(db, key, origin_run_id)
                if origin.conversation_id != conversation_id:
                    raise StorageError("The event belongs to another conversation", 409)
                persona_id = origin.persona_id
                references = origin.references
            else:
                agent = self._agent(db, key)
                persona_id = agent.persona_id
                references = []
            now = utc_now()
            run = AgentRun(
                id=run_id,
                trace_parent=carrier().get("traceparent"),
                agent_key=key,
                conversation_id=conversation_id,
                trigger_event=event,
                persona_id=persona_id,
                references=references,
                version=1,
                created_at=now,
                updated_at=now,
            )
            self._save_run(db, run)
            return run

    def get_run(self, key: str, run_id: UUID) -> AgentRun:
        with self.connect() as db:
            return self._run(db, key, run_id)

    def active_runs(self) -> list[AgentRun]:
        with self.connect() as db:
            return sorted(
                (
                    AgentRun.model_validate_json(row[0])
                    for row in db.execute(
                        "SELECT r.data FROM agent_runs r JOIN resources c "
                        "ON c.id = r.conversation_id AND c.agent_key = r.agent_key "
                        "WHERE r.status IN ('queued', 'running') "
                        "AND c.kind = 'conversation' AND c.deleted = 0"
                    )
                ),
                key=lambda run: (run.created_at, run.id),
            )

    def conversation_runs(
        self,
        key: str,
        conversation_id: UUID,
        *,
        status: str | None = None,
    ) -> list[AgentRun]:
        with self.connect() as db:
            self._require_active_conversation(db, key, conversation_id)
            if status is not None:
                rows = db.execute(
                    "SELECT data FROM agent_runs WHERE agent_key = ? AND conversation_id = ? AND status = ? ORDER BY updated_at, id",
                    (key, str(conversation_id), status),
                )
            else:
                rows = db.execute(
                    "SELECT data FROM agent_runs WHERE agent_key = ? AND conversation_id = ? ORDER BY updated_at, id",
                    (key, str(conversation_id)),
                )
            return [AgentRun.model_validate_json(row[0]) for row in rows]

    def _owned_run(
        self, db: sqlite3.Connection, run: AgentRun, worker_id: UUID
    ) -> None:
        self._assigned_worker(db, run.agent_key, worker_id)
        if (
            run.status != "running"
            or run.owner_id != worker_id
            or run.lease_expires_at <= utc_now()
        ):
            raise StorageError("Agent run lease is not owned by this worker", 409)

    @traced("kadan.storage.update_run")
    def update_run(
        self,
        key: str,
        run_id: UUID,
        value: AgentRunState,
        expected_version: int,
        worker_id: UUID,
    ) -> AgentRun:
        with self.connect(write=True) as db:
            current = self._run(db, key, run_id)
            self._assigned_worker(db, key, worker_id)
            self._check_version(current, expected_version)
            if value.transcript[: len(current.transcript)] != current.transcript:
                raise StorageError("Persisted agent transcript is immutable", 409)
            now = utc_now()
            claiming = current.status == "queued" or (
                current.status == "running" and current.lease_expires_at <= now
            )
            if claiming:
                if value.status != "running":
                    raise StorageError("Claim the agent run before updating it", 409)
                if (
                    current.status == "running"
                    and value.transcript != current.transcript
                ):
                    raise StorageError(
                        "Recovering a run cannot change its transcript", 409
                    )
            else:
                self._owned_run(db, current, worker_id)
                if value.status not in {"running", "completed", "failed", "cancelled"}:
                    raise StorageError("Invalid agent run state transition", 409)
            if value.status == "running":
                if value.owner_id != worker_id:
                    raise StorageError("A worker must own its agent run lease", 409)
                if not now < value.lease_expires_at <= now + timedelta(minutes=5):
                    raise StorageError(
                        "Agent run lease must expire within five minutes", 409
                    )
                self._require_active_conversation(db, key, current.conversation_id)
                for row in db.execute(
                    "SELECT data FROM agent_runs WHERE agent_key = ? AND conversation_id = ? AND status IN ('queued', 'running') AND id != ?",
                    (key, str(current.conversation_id), str(run_id)),
                ):
                    other = AgentRun.model_validate_json(row[0])
                    if other.status == "running" and other.lease_expires_at > now:
                        raise StorageError("Another run owns this conversation", 409)
                    # Heartbeats change updated_at, but cannot move unfinished
                    # work behind a later message after a worker restart.
                    if claiming and (other.created_at, other.id) < (
                        current.created_at,
                        current.id,
                    ):
                        raise StorageError(
                            "An earlier run must finish before this run can claim the conversation",
                            409,
                        )
            updated = AgentRun.model_validate(
                {
                    **current.model_dump(),
                    **value.model_dump(),
                    "read_at": (
                        current.read_at
                        if current.read_at is not None
                        else value.read_at
                    ),
                    "version": current.version + 1,
                    "updated_at": now,
                }
            )
            self._save_run(db, updated)
            return updated

    def cancel_run(self, key: str, run_id: UUID) -> AgentRun:
        with self.connect(write=True) as db:
            current = self._run(db, key, run_id)
            if current.status in {"completed", "failed", "cancelled"}:
                return current
            updated = current.model_copy(
                update={
                    "status": "cancelled",
                    "owner_id": None,
                    "lease_expires_at": None,
                    "version": current.version + 1,
                    "updated_at": utc_now(),
                }
            )
            self._save_run(db, updated)
            return updated

    @traced("kadan.storage.deliver_run_message")
    def deliver_run_message(
        self,
        key: str,
        run_id: UUID,
        worker_id: UUID,
        message: Message,
        image_job_id: UUID | None = None,
        plugin_job_id: UUID | None = None,
    ) -> Resource:
        if message.role != "assistant":
            raise StorageError("The messaging tool delivers assistant messages", 409)
        if image_job_id is not None and plugin_job_id is not None:
            raise StorageError("Specify only one job to deliver with a message", 409)
        with self.connect(write=True) as db:
            run = self._run(db, key, run_id)
            conversation = self._conversation(db, key, run.conversation_id)
            job = None
            plugin_job = None
            if image_job_id is not None:
                job = self._image_job(db, key, image_job_id)
                if (
                    job.conversation_id != run.conversation_id
                    or job.status != "completed"
                ):
                    raise StorageError(
                        "Only completed images from this conversation can be delivered",
                        409,
                    )
                message = message.model_copy(
                    update={
                        "attachment_ids": list(
                            dict.fromkeys([*message.attachment_ids, job.asset_id])
                        )
                    }
                )
            elif plugin_job_id is not None:
                plugin_job = self._plugin_job(db, key, plugin_job_id)
                if (
                    plugin_job.conversation_id != run.conversation_id
                    or plugin_job.status != "completed"
                    or plugin_job.asset_id is None
                ):
                    raise StorageError(
                        "Only completed plugin assets from this conversation can be delivered",
                        409,
                    )
                message = message.model_copy(
                    update={
                        "attachment_ids": list(
                            dict.fromkeys(
                                [*message.attachment_ids, plugin_job.asset_id]
                            )
                        )
                    }
                )
            if message.id in run.delivered_message_ids:
                return self._append_run_message(db, key, conversation, message)
            self._owned_run(db, run, worker_id)
            if job is not None and job.delivered_message_id is not None:
                return conversation
            if plugin_job is not None and plugin_job.delivered_message_id is not None:
                return conversation
            conversation = self._append_run_message(db, key, conversation, message)
            now = utc_now()
            self._save_run(
                db,
                run.model_copy(
                    update={
                        "delivered_message_ids": [
                            *run.delivered_message_ids,
                            message.id,
                        ],
                        "version": run.version + 1,
                        "updated_at": now,
                    }
                ),
            )
            if job is not None:
                self._save_image_job(
                    db,
                    job.model_copy(
                        update={
                            "delivered_message_id": message.id,
                            "version": job.version + 1,
                            "updated_at": now,
                        }
                    ),
                )
            if plugin_job is not None:
                self._save_plugin_job(
                    db,
                    plugin_job.model_copy(
                        update={
                            "delivered_message_id": message.id,
                            "version": plugin_job.version + 1,
                            "updated_at": now,
                        }
                    ),
                )
            return conversation

    @traced("kadan.storage.create_image_job")
    def create_image_job(
        self,
        key: str,
        run_id: UUID,
        job_id: UUID,
        prompt: str,
        request_id: UUID,
        worker_id: UUID,
    ) -> ImageJob:
        if not prompt.strip():
            raise StorageError("Describe the image to create", 409)
        with self.connect(write=True) as db:
            run = self._run(db, key, run_id)
            row = db.execute(
                "SELECT data FROM image_jobs WHERE id = ?", (str(job_id),)
            ).fetchone()
            if row is not None:
                current = ImageJob.model_validate_json(row[0])
                if (
                    current.agent_key == key
                    and current.run_id == run_id
                    and current.prompt == prompt
                    and current.request_id == request_id
                ):
                    return current
                raise StorageError("This image job ID is already in use", 409)
            self._owned_run(db, run, worker_id)
            self._require_active_conversation(db, key, run.conversation_id)
            if db.execute(
                "SELECT 1 FROM image_jobs WHERE request_id = ?", (str(request_id),)
            ).fetchone():
                raise StorageError("This inference request ID is already in use", 409)
            now = utc_now()
            job = ImageJob(
                id=job_id,
                trace_parent=carrier().get("traceparent"),
                agent_key=key,
                run_id=run_id,
                conversation_id=run.conversation_id,
                prompt=prompt,
                request_id=request_id,
                event_run_id=uuid5(job_id, "event"),
                version=1,
                created_at=now,
                updated_at=now,
            )
            self._save_image_job(db, job)
            return job

    def get_image_job(self, key: str, job_id: UUID) -> ImageJob:
        with self.connect() as db:
            return self._image_job(db, key, job_id)

    def active_image_jobs(self) -> list[ImageJob]:
        with self.connect() as db:
            return [
                ImageJob.model_validate_json(row[0])
                for row in db.execute(
                    "SELECT data FROM image_jobs WHERE status IN ('queued', 'running', 'cancelling') ORDER BY updated_at, id"
                )
            ]

    def conversation_image_jobs(
        self, key: str, conversation_id: UUID
    ) -> list[ImageJob]:
        with self.connect() as db:
            self._require_active_conversation(db, key, conversation_id)
            return [
                ImageJob.model_validate_json(row[0])
                for row in db.execute(
                    "SELECT data FROM image_jobs WHERE agent_key = ? AND conversation_id = ? ORDER BY updated_at, id",
                    (key, str(conversation_id)),
                )
            ]

    @traced("kadan.storage.image_event")
    def _image_event(self, db: sqlite3.Connection, job: ImageJob) -> None:
        # The terminal result and its wake-up event share one transaction: a
        # restart can neither lose the event nor enqueue it a second time.
        origin = self._run(db, job.agent_key, job.run_id)
        if db.execute(
            "SELECT 1 FROM agent_runs WHERE id = ?", (str(job.event_run_id),)
        ).fetchone():
            raise StorageError("The image event run ID is already in use", 409)
        now = utc_now()
        self._save_run(
            db,
            AgentRun(
                id=job.event_run_id,
                trace_parent=carrier().get("traceparent") or job.trace_parent,
                agent_key=job.agent_key,
                conversation_id=job.conversation_id,
                trigger_job_id=job.id,
                persona_id=origin.persona_id,
                references=origin.references,
                version=1,
                created_at=now,
                updated_at=now,
            ),
        )

    @traced("kadan.storage.update_image_job")
    def update_image_job(
        self,
        key: str,
        job_id: UUID,
        value: ImageJobState,
        expected_version: int,
        worker_id: UUID,
    ) -> ImageJob:
        with self.connect(write=True) as db:
            current = self._image_job(db, key, job_id)
            terminal = {"completed", "failed", "cancelled"}
            if current.status in terminal:
                state = ImageJobState.model_validate(
                    current.model_dump(include=set(ImageJobState.model_fields))
                )
                if state == value:
                    return current
                raise StorageError("Completed image job state is immutable", 409)
            self._check_version(current, expected_version)
            now = utc_now()
            claiming = current.status == "queued" or current.lease_expires_at <= now
            if claiming:
                target = "cancelling" if current.status == "cancelling" else "running"
                if value.status != target:
                    raise StorageError("Claim the image job before updating it", 409)
            elif current.owner_id != worker_id:
                raise StorageError("Image job lease is not owned by this worker", 409)
            elif value.status not in (
                {"cancelling", "cancelled", "failed"}
                if current.status == "cancelling"
                else {"running", "completed", "failed", "cancelled"}
            ):
                raise StorageError("Invalid image job state transition", 409)
            if value.status in {"running", "cancelling"}:
                if value.owner_id != worker_id:
                    raise StorageError("A worker must own its image job lease", 409)
                if not now < value.lease_expires_at <= now + timedelta(minutes=5):
                    raise StorageError(
                        "Image job lease must expire within five minutes", 409
                    )
            if value.upload_status != current.upload_status and not (
                current.upload_status == "not_started"
                and value.upload_status == "pending"
                and current.status == value.status == "running"
                and not claiming
            ):
                raise StorageError("Only storage can settle an image upload", 409)
            if value.status == "completed":
                if value.asset_id != uuid5(job_id, "image"):
                    raise StorageError("Image artwork identity cannot change", 409)
                asset = self._asset(db, key, value.asset_id)
                if asset.deleted_at or not asset.is_image:
                    raise StorageError(
                        "Completed image jobs require an active image asset", 409
                    )
            updated = ImageJob.model_validate(
                {
                    **current.model_dump(),
                    **value.model_dump(),
                    "version": current.version + 1,
                    "updated_at": now,
                }
            )
            self._save_image_job(db, updated)
            if updated.status in terminal:
                self._image_event(db, updated)
            return updated

    def fail_image_upload(self, key: str, job_id: UUID) -> ImageJob:
        # FileStorage holds the upload's file lock: no old request may register
        # artwork after this transaction closes its persisted upload gate.
        with self.connect(write=True) as db:
            job = self._image_job(db, key, job_id)
            if job.upload_status != "pending":
                return job
            updated = job.model_copy(
                update={
                    "upload_status": "failed",
                    "version": job.version + 1,
                    "updated_at": utc_now(),
                }
            )
            self._save_image_job(db, updated)
            return updated

    def cancel_image_job(self, key: str, job_id: UUID) -> ImageJob:
        with self.connect(write=True) as db:
            current = self._image_job(db, key, job_id)
            if current.status in {"completed", "failed", "cancelled", "cancelling"}:
                return current
            updated = current.model_copy(
                update={
                    "status": "cancelled"
                    if current.status == "queued"
                    else "cancelling",
                    "version": current.version + 1,
                    "updated_at": utc_now(),
                }
            )
            self._save_image_job(db, updated)
            if updated.status == "cancelled":
                self._image_event(db, updated)
            return updated

    @staticmethod
    def _plugin_job(db: sqlite3.Connection, key: str, job_id: UUID) -> PluginJob:
        row = db.execute(
            "SELECT data FROM plugin_jobs WHERE agent_key = ? AND id = ?",
            (key, str(job_id)),
        ).fetchone()
        if row is None:
            raise StorageError("Plugin job not found in this namespace", 404)
        return PluginJob.model_validate_json(row[0])

    @staticmethod
    def _save_plugin_job(db: sqlite3.Connection, job: PluginJob) -> None:
        db.execute(
            """INSERT INTO plugin_jobs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                status = excluded.status,
                updated_at = excluded.updated_at,
                data = excluded.data""",
            (
                str(job.id),
                job.plugin_slug,
                job.job_kind,
                job.agent_key,
                str(job.run_id),
                str(job.conversation_id),
                str(job.request_id),
                job.status,
                job.updated_at.isoformat(),
                job.model_dump_json(),
            ),
        )

    @traced("kadan.storage.plugin_job_event")
    def _plugin_job_event(self, db: sqlite3.Connection, job: PluginJob) -> None:
        origin = self._run(db, job.agent_key, job.run_id)
        if db.execute(
            "SELECT 1 FROM agent_runs WHERE id = ?", (str(job.event_run_id),)
        ).fetchone():
            raise StorageError("The plugin event run ID is already in use", 409)
        payload = {
            "event_type": "job_settled",
            "plugin_slug": job.plugin_slug,
            "job_kind": job.job_kind,
            "label": job.label,
            "job_id": str(job.id),
            "status": job.status,
            "prompt": job.prompt,
            "asset_id": str(job.asset_id) if job.asset_id is not None else None,
            "result_metadata": job.result_metadata,
            "error": job.error,
            "delivered": job.delivered_message_id is not None,
            "hide_tools": list(job.hide_tools_on_wake),
            "silent_on_cancel": job.silent_on_cancel,
        }
        now = utc_now()
        self._save_run(
            db,
            AgentRun(
                id=job.event_run_id,
                trace_parent=carrier().get("traceparent") or job.trace_parent,
                agent_key=job.agent_key,
                conversation_id=job.conversation_id,
                trigger_event=RunEvent(
                    kind="plugin",
                    content=json.dumps(payload, ensure_ascii=False),
                ),
                persona_id=origin.persona_id,
                references=origin.references,
                version=1,
                created_at=now,
                updated_at=now,
            ),
        )

    @traced("kadan.storage.create_plugin_job")
    def create_plugin_job(
        self,
        key: str,
        run_id: UUID,
        *,
        job_id: UUID,
        plugin_slug: str,
        job_kind: str,
        label: str,
        prompt: str,
        input_payload: dict | None,
        expects_asset: bool,
        hide_tools_on_wake: list[str],
        silent_on_cancel: bool,
        request_id: UUID,
        worker_id: UUID,
    ) -> PluginJob:
        if not prompt.strip():
            raise StorageError(f"Describe the {label} to create", 409)
        normalized_input = dict(input_payload or {})
        with self.connect(write=True) as db:
            run = self._run(db, key, run_id)
            row = db.execute(
                "SELECT data FROM plugin_jobs WHERE id = ?", (str(job_id),)
            ).fetchone()
            if row is not None:
                current = PluginJob.model_validate_json(row[0])
                if (
                    current.agent_key == key
                    and current.run_id == run_id
                    and current.plugin_slug == plugin_slug
                    and current.job_kind == job_kind
                    and current.prompt == prompt
                    and current.request_id == request_id
                ):
                    return current
                raise StorageError("This plugin job ID is already in use", 409)
            self._owned_run(db, run, worker_id)
            self._require_active_conversation(db, key, run.conversation_id)
            if db.execute(
                "SELECT 1 FROM plugin_jobs WHERE request_id = ?", (str(request_id),)
            ).fetchone():
                raise StorageError("This inference request ID is already in use", 409)
            now = utc_now()
            job = PluginJob(
                id=job_id,
                trace_parent=carrier().get("traceparent"),
                plugin_slug=plugin_slug,
                job_kind=job_kind,
                label=label,
                agent_key=key,
                run_id=run_id,
                conversation_id=run.conversation_id,
                prompt=prompt,
                input_payload=normalized_input,
                expects_asset=expects_asset,
                hide_tools_on_wake=list(hide_tools_on_wake),
                silent_on_cancel=silent_on_cancel,
                request_id=request_id,
                event_run_id=uuid5(job_id, "plugin-event"),
                version=1,
                created_at=now,
                updated_at=now,
            )
            self._save_plugin_job(db, job)
            return job

    def get_plugin_job(self, key: str, job_id: UUID) -> PluginJob:
        with self.connect() as db:
            return self._plugin_job(db, key, job_id)

    def active_plugin_jobs(self) -> list[PluginJob]:
        with self.connect() as db:
            return [
                PluginJob.model_validate_json(row[0])
                for row in db.execute(
                    "SELECT data FROM plugin_jobs WHERE status IN ('queued', 'running', 'cancelling') ORDER BY updated_at, id"
                )
            ]

    def conversation_plugin_jobs(
        self, key: str, conversation_id: UUID
    ) -> list[PluginJob]:
        with self.connect() as db:
            self._require_active_conversation(db, key, conversation_id)
            return [
                PluginJob.model_validate_json(row[0])
                for row in db.execute(
                    "SELECT data FROM plugin_jobs WHERE agent_key = ? AND conversation_id = ? ORDER BY updated_at, id",
                    (key, str(conversation_id)),
                )
            ]

    @traced("kadan.storage.update_plugin_job")
    def update_plugin_job(
        self,
        key: str,
        job_id: UUID,
        value: PluginJobState,
        expected_version: int,
        worker_id: UUID,
    ) -> PluginJob:
        with self.connect(write=True) as db:
            current = self._plugin_job(db, key, job_id)
            terminal = {"completed", "failed", "cancelled"}
            if current.status in terminal:
                state = PluginJobState.model_validate(
                    current.model_dump(include=set(PluginJobState.model_fields))
                )
                if state == value:
                    return current
                raise StorageError("Completed plugin job state is immutable", 409)
            self._check_version(current, expected_version)
            now = utc_now()
            claiming = current.status == "queued" or current.lease_expires_at <= now
            if claiming:
                target = "cancelling" if current.status == "cancelling" else "running"
                if value.status != target:
                    raise StorageError("Claim the plugin job before updating it", 409)
            elif current.owner_id != worker_id:
                raise StorageError("Plugin job lease is not owned by this worker", 409)
            elif value.status not in (
                {"cancelling", "cancelled", "failed"}
                if current.status == "cancelling"
                else {"running", "completed", "failed", "cancelled"}
            ):
                raise StorageError("Invalid plugin job state transition", 409)
            if value.status in {"running", "cancelling"}:
                if value.owner_id != worker_id:
                    raise StorageError("A worker must own its plugin job lease", 409)
                if not now < value.lease_expires_at <= now + timedelta(minutes=5):
                    raise StorageError(
                        "Plugin job lease must expire within five minutes", 409
                    )
            if value.upload_status != current.upload_status and not (
                current.upload_status == "not_started"
                and value.upload_status == "pending"
                and current.status == value.status == "running"
                and not claiming
            ):
                raise StorageError("Only storage can settle a plugin upload", 409)
            if value.status == "completed":
                if current.expects_asset:
                    if value.asset_id != uuid5(job_id, "asset"):
                        raise StorageError("Plugin asset identity cannot change", 409)
                    asset = self._asset(db, key, value.asset_id)
                    if asset.deleted_at is not None:
                        raise StorageError(
                            "Completed plugin jobs require an active saved asset",
                            409,
                        )
                    if current.job_kind == "image" and not asset.is_image:
                        raise StorageError(
                            "Completed image jobs require an active image asset",
                            409,
                        )
                elif value.asset_id is not None:
                    asset = self._asset(db, key, value.asset_id)
                    if asset.deleted_at is not None:
                        raise StorageError(
                            "Completed plugin jobs require an active saved asset", 409
                        )
            updated = PluginJob.model_validate(
                {
                    **current.model_dump(),
                    **value.model_dump(),
                    "version": current.version + 1,
                    "updated_at": now,
                }
            )
            self._save_plugin_job(db, updated)
            if updated.status in terminal:
                self._plugin_job_event(db, updated)
            return updated

    def fail_plugin_upload(self, key: str, job_id: UUID) -> PluginJob:
        with self.connect(write=True) as db:
            job = self._plugin_job(db, key, job_id)
            if job.upload_status != "pending":
                return job
            updated = job.model_copy(
                update={
                    "upload_status": "failed",
                    "version": job.version + 1,
                    "updated_at": utc_now(),
                }
            )
            self._save_plugin_job(db, updated)
            return updated

    def cancel_plugin_job(self, key: str, job_id: UUID) -> PluginJob:
        with self.connect(write=True) as db:
            current = self._plugin_job(db, key, job_id)
            if current.status in {"completed", "failed", "cancelled", "cancelling"}:
                return current
            updated = current.model_copy(
                update={
                    "status": "cancelled"
                    if current.status == "queued"
                    else "cancelling",
                    "version": current.version + 1,
                    "updated_at": utc_now(),
                }
            )
            self._save_plugin_job(db, updated)
            if updated.status == "cancelled":
                self._plugin_job_event(db, updated)
            return updated

    def conversation_task_status(
        self, key: str, conversation_id: UUID, offset: int
    ) -> ConversationTaskPage:
        page_size = 5
        with self.connect() as db:
            self._require_active_conversation(db, key, conversation_id)
            rows = db.execute(
                """
                SELECT id, kind, status, updated_at, request_excerpt, outcome_excerpt
                FROM (
                    SELECT id, job_kind AS kind, status, updated_at,
                           substr(json_extract(data, '$.prompt'), 1, 500) AS request_excerpt,
                           substr(json_extract(data, '$.error'), 1, 1000) AS outcome_excerpt
                    FROM plugin_jobs WHERE agent_key = :key AND conversation_id = :conversation
                    UNION ALL
                    SELECT id, 'image' AS kind, status, updated_at,
                           substr(json_extract(data, '$.prompt'), 1, 500) AS request_excerpt,
                           substr(json_extract(data, '$.error'), 1, 1000) AS outcome_excerpt
                    FROM image_jobs WHERE agent_key = :key AND conversation_id = :conversation
                )
                ORDER BY updated_at DESC, id DESC
                LIMIT :limit OFFSET :offset
                """,
                {
                    "key": key,
                    "conversation": str(conversation_id),
                    "limit": page_size + 1,
                    "offset": offset,
                },
            ).fetchall()
        return ConversationTaskPage(
            tasks=[
                ConversationTaskStatus.model_validate(dict(row))
                for row in rows[:page_size]
            ],
            next_offset=offset + page_size if len(rows) > page_size else None,
        )

    @staticmethod
    def _agent(db: sqlite3.Connection, key: str) -> Agent:
        row = db.execute("SELECT * FROM agents WHERE key = ?", (key,)).fetchone()
        if row is None:
            raise StorageError("Agent namespace not found", 404)
        return Agent.model_validate(dict(row))

    def get_agent(self, key: str) -> Agent:
        with self.connect() as db:
            return self._agent(db, key)

    def _owned_persona(
        self, db: sqlite3.Connection, key: str
    ) -> MarkdownResource | None:
        agent = self._agent(db, key)
        if agent.persona_id is None:
            return None
        persona = self._resource(db, key, agent.persona_id)
        self._active(persona)
        if persona.kind != ResourceKind.PERSONA:
            raise StorageError(
                "The agent's owned persona must be a persona resource", 409
            )
        return persona

    def get_owned_persona(self, key: str) -> MarkdownResource | None:
        with self.connect() as db:
            return self._owned_persona(db, key)

    def save_owned_persona(
        self, key: str, value: OwnedPersonaUpdate
    ) -> MarkdownResource:
        with self.connect(write=True) as db:
            current = self._owned_persona(db, key)
            if current is None:
                if value.expected_version is not None:
                    raise StorageError(
                        "This agent has no saved persona. Reload before saving.", 409
                    )
                now = utc_now()
                persona = MarkdownResource(
                    kind=ResourceKind.PERSONA,
                    title=value.title,
                    markdown=value.markdown,
                    id=uuid4(),
                    agent_key=key,
                    version=1,
                    created_at=now,
                    updated_at=now,
                )
                self._save_resource(db, persona)
                db.execute(
                    "UPDATE agents SET persona_id = ? WHERE key = ?",
                    (str(persona.id), key),
                )
                self._activity(
                    db, key, "created", "resource", str(persona.id), persona.title
                )
                return persona
            if value.expected_version is None:
                raise StorageError(
                    "This agent already has a persona. Reload before saving.", 409
                )
            content = MarkdownContent.model_validate(
                {
                    **current.model_dump(exclude=set(ResourceRecord.model_fields)),
                    "title": value.title,
                    "markdown": value.markdown,
                }
            )
            return self._update_resource(
                db, key, current, content, value.expected_version, "updated"
            )

    def list_agents(self) -> list[Agent]:
        with self.connect() as db:
            return [
                Agent.model_validate(dict(row))
                for row in db.execute("SELECT * FROM agents ORDER BY name, key")
            ]

    def rename_agent(self, key: str, value: AgentRename) -> Agent:
        with self.connect(write=True) as db:
            current = self._agent(db, key)
            if current.name == value.name:
                return current
            if current.name != value.expected_name:
                raise StorageError("Agent name changed since it was loaded.", 409)
            db.execute("UPDATE agents SET name = ? WHERE key = ?", (value.name, key))
            self._activity(db, key, "updated", "agent", key, value.name)
            return current.model_copy(update={"name": value.name})

    def create_agent(self, value: AgentInput) -> Agent:
        agent = Agent(**value.model_dump(), created_at=utc_now())
        with self.connect(write=True) as db:
            if db.execute(
                "SELECT 1 FROM agents WHERE key = ?", (agent.key,)
            ).fetchone():
                raise StorageError("This agent key already exists", 409)
            db.execute(
                "INSERT INTO agents (key, name, created_at) VALUES (?, ?, ?)",
                (agent.key, agent.name, agent.created_at.isoformat()),
            )
            self._activity(db, agent.key, "created", "agent", agent.key, agent.name)
        return agent

    @traced("kadan.storage.delete_agent")
    def delete_agent(self, key: str) -> list[UUID]:
        with self.connect(write=True) as db:
            self._agent(db, key)
            asset_ids = [
                UUID(row[0])
                for row in db.execute(
                    "SELECT id FROM assets WHERE agent_key = ?", (key,)
                ).fetchall()
            ]
            site_ids = [
                UUID(row[0])
                for row in db.execute(
                    "SELECT id FROM sites WHERE agent_key = ?", (key,)
                ).fetchall()
            ]
            # Clear optional pointers on agents before removing referenced rows.
            db.execute(
                "UPDATE agents SET persona_id = NULL, selected_pet_id = NULL WHERE key = ?",
                (key,),
            )
            db.execute(
                "DELETE FROM site_state WHERE site_id IN (SELECT id FROM sites WHERE agent_key = ?)",
                (key,),
            )
            db.execute(
                "DELETE FROM site_versions WHERE site_id IN (SELECT id FROM sites WHERE agent_key = ?)",
                (key,),
            )
            db.execute("DELETE FROM sites WHERE agent_key = ?", (key,))
            db.execute("DELETE FROM image_jobs WHERE agent_key = ?", (key,))
            db.execute("DELETE FROM plugin_jobs WHERE agent_key = ?", (key,))
            db.execute("DELETE FROM agent_runs WHERE agent_key = ?", (key,))
            db.execute("DELETE FROM agent_routine_runs WHERE agent_key = ?", (key,))
            db.execute("DELETE FROM agent_routines WHERE agent_key = ?", (key,))
            db.execute("DELETE FROM agent_heartbeat_state WHERE agent_key = ?", (key,))
            db.execute("DELETE FROM chatgpt_import_jobs WHERE agent_key = ?", (key,))
            db.execute("DELETE FROM chatgpt_import_ledger WHERE agent_key = ?", (key,))
            db.execute("DELETE FROM regular_chat_search WHERE agent_key = ?", (key,))
            db.execute("DELETE FROM regular_chat_messages WHERE agent_key = ?", (key,))
            db.execute("DELETE FROM regular_chat_threads WHERE agent_key = ?", (key,))
            db.execute("DELETE FROM pet_jobs WHERE agent_key = ?", (key,))
            db.execute(
                "DELETE FROM t3_thread_watches WHERE json_extract(data, '$.origin_agent_key') = ?",
                (key,),
            )
            db.execute(
                "DELETE FROM plugin_watches WHERE json_extract(data, '$.origin_agent_key') = ?",
                (key,),
            )
            db.execute("DELETE FROM runner_assignments WHERE agent_key = ?", (key,))
            db.execute("DELETE FROM memory_observations WHERE agent_key = ?", (key,))
            db.execute("DELETE FROM memory_links WHERE agent_key = ?", (key,))
            db.execute("DELETE FROM memory_entities WHERE agent_key = ?", (key,))
            db.execute("DELETE FROM memory_vectors WHERE agent_key = ?", (key,))
            db.execute("DELETE FROM memory_fts WHERE agent_key = ?", (key,))
            db.execute("DELETE FROM resource_search WHERE agent_key = ?", (key,))
            db.execute("DELETE FROM revisions WHERE agent_key = ?", (key,))
            db.execute("DELETE FROM resources WHERE agent_key = ?", (key,))
            db.execute("DELETE FROM assets WHERE agent_key = ?", (key,))
            db.execute("DELETE FROM activity WHERE agent_key = ?", (key,))
            db.execute("DELETE FROM agents WHERE key = ?", (key,))
            return DeletedAgentAssets(asset_ids, site_ids)

    @staticmethod
    def _pet(db: sqlite3.Connection, key: str, pet_id: UUID) -> PetJob:
        row = db.execute(
            "SELECT data FROM pet_jobs WHERE agent_key = ? AND id = ?",
            (key, str(pet_id)),
        ).fetchone()
        if row is None:
            raise StorageError("Pet not found in this namespace", 404)
        return PetJob.model_validate_json(row[0])

    @classmethod
    def _ready_pet_ref(cls, db: sqlite3.Connection, ref: PetRef) -> PetRef:
        if cls._pet(db, ref.agent_key, ref.pet_id).status != "ready":
            raise StorageError("Only finished pets can be chosen", 409)
        return ref

    @staticmethod
    def _save_pet(db: sqlite3.Connection, pet: PetJob) -> None:
        db.execute(
            """INSERT INTO pet_jobs VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET status=excluded.status,
            updated_at=excluded.updated_at, data=excluded.data""",
            (
                str(pet.id),
                pet.agent_key,
                pet.status,
                pet.updated_at.isoformat(),
                pet.model_dump_json(),
            ),
        )

    @staticmethod
    def _require_no_other_active_pet(
        db: sqlite3.Connection, key: str, pet_id: UUID
    ) -> None:
        if db.execute(
            "SELECT 1 FROM pet_jobs WHERE agent_key = ? AND id != ? "
            "AND status IN ('queued', 'running', 'cancelling') LIMIT 1",
            (key, str(pet_id)),
        ).fetchone():
            raise StorageError(
                "Another pet creation or repair is active for this agent. "
                "Wait for it to finish or cancel it first.",
                409,
            )

    def create_pet(
        self,
        key: str,
        pet_id: UUID,
        prompt: str,
        reference_mode: PetReferenceMode = "template_strips",
    ) -> PetJob:
        now = utc_now()
        pet = PetJob(
            id=pet_id,
            trace_parent=carrier().get("traceparent"),
            agent_key=key,
            prompt=prompt,
            reference_mode=reference_mode,
            total_steps=30
            if reference_mode == "template_strips"
            else len(pet_step_order(reference_mode)),
            version=1,
            created_at=now,
            updated_at=now,
        )
        with self.connect(write=True) as db:
            self._agent(db, key)
            row = db.execute(
                "SELECT data FROM pet_jobs WHERE id = ?", (str(pet_id),)
            ).fetchone()
            if row is not None:
                current = PetJob.model_validate_json(row[0])
                if (
                    current.agent_key == key
                    and current.prompt == prompt
                    and current.origin == "generated"
                    and current.parent_pet_id is None
                    and current.reference_mode == reference_mode
                ):
                    return current
                raise StorageError("This pet job ID is already in use", 409)
            self._require_no_other_active_pet(db, key, pet_id)
            self._save_pet(db, pet)
        return pet

    def import_pet(
        self, key: str, pet_id: UUID, prompt: str, manifest: PetManifest
    ) -> PetJob:
        now = utc_now()
        pet = PetJob(
            id=pet_id,
            trace_parent=carrier().get("traceparent"),
            agent_key=key,
            prompt=prompt,
            origin="imported",
            status="ready",
            stage="Imported",
            manifest=manifest,
            version=1,
            created_at=now,
            updated_at=now,
        )
        with self.connect(write=True) as db:
            self._agent(db, key)
            row = db.execute(
                "SELECT data FROM pet_jobs WHERE id = ?", (str(pet_id),)
            ).fetchone()
            if row is not None:
                current = PetJob.model_validate_json(row[0])
                if (
                    current.agent_key == key
                    and current.origin == "imported"
                    and current.prompt == prompt
                    and current.manifest == manifest
                ):
                    return current
                raise StorageError("This pet job ID is already in use", 409)
            self._validate_pet_assets(db, key, pet)
            self._save_pet(db, pet)
        return pet

    def upgrade_pet(
        self, key: str, pet_id: UUID, upgrade_id: UUID, expected_version: int
    ) -> PetJob:
        with self.connect(write=True) as db:
            source = self._pet(db, key, pet_id)
            existing = db.execute(
                "SELECT data FROM pet_jobs WHERE id = ?", (str(upgrade_id),)
            ).fetchone()
            if existing is not None:
                current = PetJob.model_validate_json(existing[0])
                if (
                    current.agent_key == key
                    and current.parent_pet_id == pet_id
                    and current.preserved_atlas_id is not None
                    and not current.rejections
                    and not current.preserved_row_repairs
                ):
                    return current
                raise StorageError("This pet job ID is already in use", 409)
            self._check_version(source, expected_version)
            manifest = source.manifest
            if manifest and manifest.sprite_version == 3:
                raise StorageError("This pet already uses version 3.")
            if (
                source.origin != "generated"
                or source.status != "ready"
                or manifest is None
                or manifest.sprite_version != 2
                or manifest.base_asset_id is None
            ):
                raise StorageError(
                    "Only a finished version 2 pet with saved original artwork can be upgraded."
                )
            self._require_no_other_active_pet(db, key, upgrade_id)
            now = utc_now()
            upgrade = PetJob(
                id=upgrade_id,
                trace_parent=carrier().get("traceparent"),
                agent_key=key,
                prompt=source.prompt,
                reference_mode="template_strips",
                total_steps=19,
                completed_steps=1,
                steps=[step for step in source.steps if step.name == "base"],
                parent_pet_id=source.id,
                preserved_atlas_id=manifest.atlas_asset_id,
                version=1,
                created_at=now,
                updated_at=now,
            )
            self._validate_pet_assets(db, key, upgrade)
            self._save_pet(db, upgrade)
            return upgrade

    def revise_pet(
        self,
        key: str,
        pet_id: UUID,
        revision_id: UUID,
        expected_version: int,
        frame_names: list[str],
        reason: str,
    ) -> PetJob:
        reason = reason.strip()
        if not reason or len(reason) > 10000:
            raise StorageError("Describe why the frames need repair")
        if (
            not frame_names
            or len(set(frame_names)) != len(frame_names)
            or any(name in {"base", "character-sheet"} for name in frame_names)
        ):
            raise StorageError(
                "Choose distinct completed frames to repair; references cannot be replaced"
            )
        with self.connect(write=True) as db:
            self._agent(db, key)
            source = self._pet(db, key, pet_id)
            self._check_version(source, expected_version)
            if source.status in {"queued", "running", "cancelling"}:
                raise StorageError("Stop pet creation before repairing frames", 409)
            if source.reference_mode == "template_strips":
                rejected_names = {name.split("/", 1)[0] for name in frame_names}
                if rejected_names & {"base", "character-sheet"}:
                    raise StorageError(
                        "Choose distinct completed frames to repair; references cannot be replaced"
                    )
            else:
                rejected_names = set(frame_names)
            completed_names = {step.name for step in source.steps}
            preserved_repairs = source.preserved_row_repairs.copy()
            if source.preserved_atlas_id is not None:
                for name in rejected_names & PET_FRAME_COUNTS.keys() - completed_names:
                    if name not in preserved_repairs:
                        preserved_repairs[name] = reason
                        completed_names.add(name)
            if not rejected_names <= completed_names:
                raise StorageError("Only completed frames can be repaired")
            rejections = [
                *source.rejections,
                *(
                    PetRejection(step=step, reason=reason)
                    for step in source.steps
                    if step.name in rejected_names
                ),
            ]
            existing = db.execute(
                "SELECT data FROM pet_jobs WHERE id = ?", (str(revision_id),)
            ).fetchone()
            if existing is not None:
                current = PetJob.model_validate_json(existing[0])
                if (
                    current.agent_key == key
                    and current.parent_pet_id == source.id
                    and current.preserved_row_repairs == preserved_repairs
                    and current.rejections == rejections
                    and current.prompt == source.prompt
                ):
                    return current
                raise StorageError("This pet job ID is already in use", 409)
            self._require_no_other_active_pet(db, key, revision_id)
            now = utc_now()
            steps = [step for step in source.steps if step.name not in rejected_names]
            revision = PetJob(
                id=revision_id,
                trace_parent=carrier().get("traceparent"),
                agent_key=key,
                prompt=source.prompt,
                reference_mode=source.reference_mode,
                total_steps=source.total_steps
                + len(preserved_repairs)
                - len(source.preserved_row_repairs),
                preserved_atlas_id=source.preserved_atlas_id,
                preserved_row_repairs=preserved_repairs,
                parent_pet_id=source.id,
                rejections=rejections,
                steps=steps,
                completed_steps=len(steps),
                version=1,
                created_at=now,
                updated_at=now,
            )
            self._validate_pet_assets(db, key, revision)
            self._save_pet(db, revision)
            return revision

    def get_pet(self, key: str, pet_id: UUID) -> PetJob:
        with self.connect() as db:
            self._agent(db, key)
            return self._pet(db, key, pet_id)

    def list_pets(self, key: str) -> list[PetJob]:
        with self.connect() as db:
            self._agent(db, key)
            return [
                PetJob.model_validate_json(row[0])
                for row in db.execute(
                    "SELECT data FROM pet_jobs WHERE agent_key = ? ORDER BY updated_at DESC, id",
                    (key,),
                )
            ]

    def active_pet_jobs(self) -> list[PetJob]:
        with self.connect() as db:
            return [
                PetJob.model_validate_json(row[0])
                for row in db.execute(
                    "SELECT data FROM pet_jobs WHERE status IN ('queued', 'running', 'cancelling') ORDER BY updated_at, id"
                )
            ]

    def _validate_pet_assets(
        self, db: sqlite3.Connection, key: str, pet: PetState
    ) -> None:
        provenance_ids = {
            step.provenance_asset_id
            for step in [*pet.steps, *(rejection.step for rejection in pet.rejections)]
        }
        for asset_id in provenance_ids:
            asset = self._asset(db, key, asset_id)
            if asset.deleted_at or asset.media_type != "application/json":
                raise StorageError(
                    "Pet provenance must reference active JSON assets in this namespace"
                )
        for asset_id in pet.asset_references() - provenance_ids:
            asset = self._asset(db, key, asset_id)
            if asset.deleted_at or not asset.is_image:
                raise StorageError(
                    "Pet artwork must reference active raster images in this namespace"
                )

    def update_pet(
        self,
        key: str,
        pet_id: UUID,
        value: PetState,
        expected_version: int,
        worker_id: UUID | None = None,
    ) -> PetJob:
        with self.connect(write=True) as db:
            current = self._pet(db, key, pet_id)
            self._check_version(current, expected_version)
            now = utc_now()
            transitions = {
                "queued": {"running", "cancelled"},
                "running": {
                    "running",
                    "cancelling",
                    "cancelled",
                    "interrupted",
                    "failed",
                    "ready",
                },
                "cancelling": {"cancelling", "cancelled", "interrupted", "failed"},
                "interrupted": {"queued"},
                "failed": {"queued"},
                "cancelled": {"queued"},
                "ready": set(),
            }
            if value.status not in transitions[current.status]:
                raise StorageError("Invalid pet job state transition", 409)
            if value.status == "queued":
                self._require_no_other_active_pet(db, key, pet_id)
            updated_steps = {step.name: step for step in value.steps}
            if any(updated_steps.get(step.name) != step for step in current.steps):
                raise StorageError("Completed pet steps are immutable", 409)
            if (
                value.origin != current.origin
                or value.reference_mode != current.reference_mode
                or value.total_steps != current.total_steps
                or value.parent_pet_id != current.parent_pet_id
                or value.preserved_atlas_id != current.preserved_atlas_id
                or value.preserved_row_repairs != current.preserved_row_repairs
                or value.rejections != current.rejections
            ):
                raise StorageError("Pet revision history is immutable", 409)
            if len(value.steps) > len(current.steps) + 1:
                raise StorageError(
                    "Pet progress must persist one completed step at a time", 409
                )
            active = current.status in {"running", "cancelling"}
            expired = active and current.lease_expires_at <= now
            cancellation = (
                active
                and value.status == "cancelling"
                and value.cancel_requested
                and worker_id != current.owner_id
            )
            if cancellation:
                # A user can request cancellation, but cannot alter worker progress.
                unchanged = {
                    "steps",
                    "completed_steps",
                    "pending_step_name",
                    "pending_request_id",
                    "pending_seed",
                    "additional_pending_frames",
                    "owner_id",
                    "lease_expires_at",
                    "manifest",
                    "error",
                }
                if any(
                    getattr(current, field) != getattr(value, field)
                    for field in unchanged
                ):
                    raise StorageError(
                        "Cancellation cannot modify generation progress", 409
                    )
            elif expired and (
                value.status == "interrupted"
                or (value.status == "cancelled" and current.cancel_requested)
            ):
                if (
                    value.steps != current.steps
                    or value.pending_step_name != current.pending_step_name
                    or value.pending_request_id != current.pending_request_id
                    or value.pending_seed != current.pending_seed
                    or value.additional_pending_frames
                    != current.additional_pending_frames
                ):
                    raise StorageError(
                        "Recovery cannot modify completed or pending steps", 409
                    )
            elif active and (expired or worker_id != current.owner_id):
                raise StorageError("Pet job lease is not owned by this worker", 409)
            if (
                current.cancel_requested
                and value.status != "queued"
                and not value.cancel_requested
            ):
                raise StorageError(
                    "Cancellation requests cannot be cleared by worker updates", 409
                )
            if value.status in {"running", "cancelling"} and not cancellation:
                if worker_id is None or value.owner_id != worker_id:
                    raise StorageError("A worker must own its pet job lease", 409)
                if not now < value.lease_expires_at <= now + timedelta(minutes=5):
                    raise StorageError(
                        "Pet job lease must expire within five minutes", 409
                    )
            if (
                current.status in {"queued", "interrupted", "failed", "cancelled"}
                and value.steps != current.steps
            ):
                raise StorageError(
                    "Claiming or resuming a pet cannot alter completed steps", 409
                )
            # Validate new references only: cancellation and failure must still work
            # after someone has moved already completed artwork to trash.
            if len(value.steps) > len(current.steps) or value.status in {
                "ready",
                "queued",
            }:
                self._validate_pet_assets(db, key, value)
            updated = PetJob.model_validate(
                {
                    **current.model_dump(),
                    **value.model_dump(),
                    "version": current.version + 1,
                    "updated_at": now,
                }
            )
            self._save_pet(db, updated)
            return updated

    def selected_pet(self, key: str) -> PetJob | None:
        with self.connect() as db:
            agent = self._agent(db, key)
            return (
                self._pet(db, key, agent.selected_pet_id)
                if agent.selected_pet_id
                else None
            )

    def select_pet(self, key: str, pet_id: UUID | None) -> PetJob | None:
        with self.connect(write=True) as db:
            self._agent(db, key)
            pet = self._pet(db, key, pet_id) if pet_id is not None else None
            if pet:
                if pet.status != "ready":
                    raise StorageError("Only ready pets can be selected", 409)
                self._validate_pet_assets(db, key, pet)
            db.execute(
                "UPDATE agents SET selected_pet_id = ? WHERE key = ?",
                (str(pet_id) if pet_id else None, key),
            )
            return pet

    @staticmethod
    def _activity(
        db: sqlite3.Connection,
        key: str,
        action: str,
        entity_type: str,
        entity_id: str,
        title: str,
    ) -> None:
        activity = Activity(
            id=uuid4(),
            action=action,
            entity_type=entity_type,
            entity_id=entity_id,
            title=title,
            created_at=utc_now(),
        )
        db.execute(
            "INSERT INTO activity (agent_key, data) VALUES (?, ?)",
            (key, activity.model_dump_json()),
        )

    def activity(self, key: str, limit: int = 50) -> list[Activity]:
        with self.connect() as db:
            self._agent(db, key)
            return [
                Activity.model_validate_json(row[0])
                for row in db.execute(
                    "SELECT data FROM activity WHERE agent_key = ? ORDER BY sequence DESC LIMIT ?",
                    (key, limit),
                )
            ]

    @staticmethod
    def _resource(db: sqlite3.Connection, key: str, resource_id: UUID) -> Resource:
        row = db.execute(
            "SELECT data FROM resources WHERE agent_key = ? AND id = ?",
            (key, str(resource_id)),
        ).fetchone()
        if row is None:
            raise StorageError("Resource not found in this namespace", 404)
        return resource_adapter.validate_json(row[0])

    @staticmethod
    def _validate_resource_uncompacted_tail(raw_json: str) -> Resource:
        """Validate a conversation keeping only its compaction anchor and uncompacted tail.

        Preserves both the compaction anchor message (`compacted_through_message_id`)
        and, if the anchor itself is not a user/assistant message, the most recent
        preceding user/assistant message so episode-boundary planning matches a
        full conversation read without paying to validate or transfer thousands of
        already-compacted messages.
        """
        data = json.loads(raw_json)
        if (
            isinstance(data, dict)
            and data.get("kind") == ResourceKind.CONVERSATION.value
        ):
            summary = data.get("compacted_summary")
            anchor_id = data.get("compacted_through_message_id")
            messages = data.get("messages")
            if (
                isinstance(summary, str)
                and summary.strip()
                and isinstance(anchor_id, str)
                and isinstance(messages, list)
                and messages
            ):
                anchor_idx: int | None = None
                for idx in range(len(messages) - 1, -1, -1):
                    item = messages[idx]
                    if isinstance(item, dict) and item.get("id") == anchor_id:
                        anchor_idx = idx
                        break
                if anchor_idx is not None and anchor_idx > 0:
                    prev_ua_idx: int | None = None
                    for idx in range(anchor_idx, -1, -1):
                        item = messages[idx]
                        if isinstance(item, dict) and item.get("role") in {
                            "user",
                            "assistant",
                        }:
                            prev_ua_idx = idx
                            break
                    if prev_ua_idx is not None and prev_ua_idx < anchor_idx:
                        data["messages"] = [
                            messages[prev_ua_idx],
                            *messages[anchor_idx:],
                        ]
                    else:
                        data["messages"] = messages[anchor_idx:]
        return resource_adapter.validate_python(data)

    def get_resource(
        self,
        key: str,
        resource_id: UUID,
        *,
        uncompacted_only: bool = False,
    ) -> Resource:
        with self.connect() as db:
            self._agent(db, key)
            if not uncompacted_only:
                return self._resource(db, key, resource_id)
            row = db.execute(
                "SELECT kind, data FROM resources WHERE agent_key = ? AND id = ?",
                (key, str(resource_id)),
            ).fetchone()
            if row is None:
                raise StorageError("Resource not found in this namespace", 404)
            if row[0] != ResourceKind.CONVERSATION.value:
                return resource_adapter.validate_json(row[1])
            return self._validate_resource_uncompacted_tail(row[1])

    def list_resources(
        self,
        key: str,
        kind: ResourceKind | None = None,
        query: str = "",
        trash: bool = False,
        limit: int = 100,
        offset: int = 0,
        *,
        kinds: list[ResourceKind] | None = None,
        include_superseded: bool = False,
        memory_type: str | None = None,
        profile_slot: str | None = None,
        core_only: bool = False,
    ) -> list[Resource]:
        with self.connect() as db:
            self._agent(db, key)
            clauses, params = ["r.agent_key = ?", "r.deleted = ?"], [key, int(trash)]
            if kind:
                clauses.append("r.kind = ?")
                params.append(kind.value)
            if kinds is not None:
                if not kinds:
                    return []
                placeholders = ", ".join("?" for _ in kinds)
                clauses.append(f"r.kind IN ({placeholders})")
                params.extend(kind.value for kind in kinds)
            memory_query = kind == ResourceKind.MEMORY or (
                kinds is not None and kinds == [ResourceKind.MEMORY]
            )
            if memory_query and not trash and not include_superseded:
                clauses.append("json_extract(r.data, '$.valid_until') IS NULL")
            if memory_type is not None:
                clauses.append("json_extract(r.data, '$.memory_type') = ?")
                params.append(memory_type)
            if profile_slot is not None:
                clauses.append("json_extract(r.data, '$.profile_slot') = ?")
                params.append(profile_slot)
            if core_only:
                clauses.append(
                    "(json_extract(r.data, '$.profile_slot') IS NOT NULL "
                    "OR json_extract(r.data, '$.pinned') = 1 "
                    "OR EXISTS (SELECT 1 FROM json_each(COALESCE(json_extract(r.data, '$.tags'), '[]')) "
                    "WHERE lower(trim(value)) = 'core'))"
                )
            expression = search_expression(query)
            if query.strip() and not expression:
                return []
            if expression:
                clauses.append(
                    "r.id IN (SELECT id FROM resource_search WHERE resource_search MATCH ? AND agent_key = ?)"
                )
                params.extend([expression, key])
            params.extend([limit, offset])
            sql = (
                "SELECT r.data FROM resources r WHERE "
                + " AND ".join(clauses)
                + " ORDER BY r.updated_at DESC, r.id LIMIT ? OFFSET ?"
            )
            return [
                resource_adapter.validate_json(row[0])
                for row in db.execute(sql, params)
            ]

    @staticmethod
    def _check_version(
        current: Resource | Asset | PetJob | AgentRun | ImageJob,
        expected_version: int,
    ) -> None:
        if current.version != expected_version:
            raise StorageError("This item changed. Reload it before saving again.", 409)

    @staticmethod
    def _active(current: Resource | Asset) -> None:
        if current.deleted_at:
            raise StorageError("Restore this item from trash before editing it", 409)

    def _validate_links(
        self, db: sqlite3.Connection, key: str, value: ResourceInput, resource_id: UUID
    ) -> None:
        parent_id = value.parent_id
        allowed = parent_kinds(value.kind)
        visited = {resource_id}
        while parent_id:
            if parent_id in visited:
                raise StorageError(
                    "A folder or Space cannot contain itself or one of its ancestors"
                )
            visited.add(parent_id)
            parent = self._resource(db, key, parent_id)
            if parent.kind not in allowed or parent.deleted_at:
                raise StorageError(PARENT_ERRORS[allowed])
            # Each ancestor must itself sit where its own kind is allowed.
            allowed = parent_kinds(parent.kind)
            parent_id = parent.parent_id
        for asset_id in asset_references(value):
            asset = self._asset(db, key, asset_id)
            if asset.deleted_at:
                raise StorageError("Restore attached assets before linking them")
        if value.deck:
            for slide in value.deck.slides:
                if (
                    slide.image_asset_id
                    and not self._asset(db, key, slide.image_asset_id).is_image
                ):
                    raise StorageError(
                        "Slide images must reference a verified raster image"
                    )
        for message in value.messages:
            for target_id in message.resource_ids:
                if target_id != resource_id:
                    self._resource(db, key, target_id)

    @classmethod
    def _index_memory(cls, db: sqlite3.Connection, resource: Resource) -> None:
        if resource.kind != ResourceKind.MEMORY:
            return
        mid = str(resource.id)
        key = resource.agent_key
        db.execute("DELETE FROM memory_fts WHERE id = ? AND agent_key = ?", (mid, key))
        db.execute(
            "DELETE FROM memory_entities WHERE memory_id = ? AND agent_key = ?",
            (mid, key),
        )
        db.execute(
            "DELETE FROM memory_vectors WHERE memory_id = ? AND agent_key = ?",
            (mid, key),
        )
        db.execute(
            "DELETE FROM memory_links WHERE agent_key = ? AND (source_memory_id = ? OR target_memory_id = ?)",
            (key, mid, mid),
        )
        if resource.deleted_at is not None:
            return
        entities = list(getattr(resource, "entities", ()))
        cues = list(getattr(resource, "cues", ()))
        db.execute(
            "INSERT INTO memory_fts VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                mid,
                key,
                resource.title,
                " ".join(entities),
                " ".join(cues),
                " ".join(resource.tags),
                resource.markdown,
            ),
        )
        vec = compute_memory_vector(
            title=resource.title,
            markdown=resource.markdown,
            entities=entities,
            cues=cues,
            tags=resource.tags,
        )
        now_iso = resource.updated_at.isoformat()
        db.execute(
            """INSERT INTO memory_vectors VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(memory_id) DO UPDATE SET dim=excluded.dim, model=excluded.model,
            vec=excluded.vec, updated_at=excluded.updated_at""",
            (mid, key, VECTOR_DIM, VECTOR_MODEL_HASH, pack_vector(vec), now_iso),
        )
        norm_entities: list[tuple[str, str]] = []
        seen_ent: set[str] = set()
        for raw_ent in entities:
            norm = normalize_entity(raw_ent)
            if norm and norm not in seen_ent:
                seen_ent.add(norm)
                norm_entities.append((norm, raw_ent))
                db.execute(
                    """INSERT OR IGNORE INTO memory_entities VALUES (?, ?, ?, ?)""",
                    (key, norm, raw_ent, mid),
                )
        supersedes_id = getattr(resource, "supersedes_id", None)
        if supersedes_id is not None:
            exists = db.execute(
                "SELECT 1 FROM resources WHERE id = ? AND agent_key = ?",
                (str(supersedes_id), key),
            ).fetchone()
            if exists is not None:
                db.execute(
                    """INSERT OR REPLACE INTO memory_links VALUES (?, ?, ?, ?, ?, ?)""",
                    (key, mid, str(supersedes_id), "supersedes", 1.0, now_iso),
                )
        if norm_entities:
            placeholders = ", ".join("?" for _ in norm_entities)
            peer_rows = db.execute(
                f"""SELECT DISTINCT me.memory_id
                FROM memory_entities me
                JOIN resources r ON r.id = me.memory_id
                WHERE me.agent_key = ?
                  AND me.entity_norm IN ({placeholders})
                  AND me.memory_id != ?
                  AND r.deleted = 0
                  AND json_extract(r.data, '$.valid_until') IS NULL
                LIMIT 12""",
                [key, *(norm for norm, _ in norm_entities), mid],
            ).fetchall()
            for row in peer_rows:
                peer_id = str(row[0])
                db.execute(
                    """INSERT OR REPLACE INTO memory_links VALUES (?, ?, ?, ?, ?, ?)""",
                    (key, mid, peer_id, "shared_entity", 0.85, now_iso),
                )
                db.execute(
                    """INSERT OR REPLACE INTO memory_links VALUES (?, ?, ?, ?, ?, ?)""",
                    (key, peer_id, mid, "shared_entity", 0.85, now_iso),
                )

    @classmethod
    def _backfill_memory_index(cls, db: sqlite3.Connection) -> None:
        cursor = db.execute(
            """SELECT r.data FROM resources r
            LEFT JOIN memory_vectors mv ON mv.memory_id = r.id
            WHERE r.kind = 'memory' AND r.deleted = 0 AND mv.memory_id IS NULL"""
        )
        if cursor is None:
            return
        rows = cursor.fetchall()
        for row in rows:
            resource = resource_adapter.validate_json(row[0])
            cls._index_memory(db, resource)

    @classmethod
    def _save_resource(cls, db: sqlite3.Connection, resource: Resource) -> None:
        db.execute(
            """INSERT INTO resources VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET kind=excluded.kind, parent_id=excluded.parent_id,
            deleted=excluded.deleted, updated_at=excluded.updated_at, data=excluded.data""",
            (
                str(resource.id),
                resource.agent_key,
                resource.kind.value,
                str(resource.parent_id) if resource.parent_id else None,
                int(resource.deleted_at is not None),
                resource.updated_at.isoformat(),
                resource.model_dump_json(),
            ),
        )
        db.execute(
            "DELETE FROM resource_search WHERE id = ? AND agent_key = ?",
            (str(resource.id), resource.agent_key),
        )
        db.execute(
            "INSERT INTO resource_search VALUES (?, ?, ?)",
            (str(resource.id), resource.agent_key, resource_search_text(resource)),
        )
        if resource.kind == ResourceKind.MEMORY:
            cls._index_memory(db, resource)
        db.execute(
            "INSERT INTO revisions VALUES (?, ?, ?, ?, ?)",
            (
                resource.agent_key,
                str(resource.id),
                resource.version,
                resource.updated_at.isoformat(),
                resource.model_dump_json(),
            ),
        )

    def _clear_conversation_memory_snapshots(
        self, db: sqlite3.Connection, key: str
    ) -> None:
        rows = db.execute(
            "SELECT id, data FROM resources WHERE agent_key = ? AND kind = ? AND deleted = 0",
            (key, ResourceKind.CONVERSATION.value),
        ).fetchall()
        for row in rows:
            conv = resource_adapter.validate_json(row["data"])
            if (
                conv.core_memories_snapshot is not None
                or conv.core_memories_refreshed_at is not None
            ):
                cleared = conv.model_copy(
                    update={
                        "core_memories_snapshot": None,
                        "core_memories_refreshed_at": None,
                    }
                )
                db.execute(
                    "UPDATE resources SET data = ? WHERE id = ?",
                    (cleared.model_dump_json(), str(conv.id)),
                )

    def create_resource(
        self,
        key: str,
        value: ResourceInput,
        *,
        preserve_memory_snapshot: bool = False,
    ) -> Resource:
        now = utc_now()
        payload = value.model_dump()
        if value.kind == ResourceKind.MEMORY and payload.get("valid_from") is None:
            payload["valid_from"] = now
        resource = resource_adapter.validate_python(
            {
                **payload,
                "id": uuid4(),
                "agent_key": key,
                "version": 1,
                "created_at": now,
                "updated_at": now,
            }
        )
        with self.connect(write=True) as db:
            self._agent(db, key)
            self._validate_links(db, key, value, resource.id)
            self._save_resource(db, resource)
            if resource.kind == ResourceKind.MEMORY and not preserve_memory_snapshot:
                self._clear_conversation_memory_snapshots(db, key)
            self._activity(
                db, key, "created", "resource", str(resource.id), resource.title
            )
        return resource

    def save_chat_result(
        self, key: str, conversation_id: UUID, message_id: UUID, title: str
    ) -> Resource:
        """Keep one editable document per saved reply, including after a lost receipt."""
        document_id = uuid5(conversation_id, f"chat-result:{message_id}")
        with self.connect(write=True) as db:
            self._agent(db, key)
            conversation = self._resource(db, key, conversation_id)
            if (
                conversation.kind != ResourceKind.CONVERSATION
                or conversation.deleted_at
            ):
                raise StorageError("An active conversation is required", 409)
            message = next(
                (item for item in conversation.messages if item.id == message_id), None
            )
            if message is None:
                raise StorageError("Saved reply not found", 404)
            if message.role != "assistant" or not message.content.strip():
                raise StorageError(
                    "Choose a saved assistant reply containing text", 409
                )
            existing = db.execute(
                "SELECT data FROM resources WHERE agent_key = ? AND id = ?",
                (key, str(document_id)),
            ).fetchone()
            if existing:
                document = resource_adapter.validate_json(existing[0])
                if document.deleted_at:
                    raise StorageError(
                        "This result is in trash. Restore it in Tsuchi.", 409
                    )
                return document
            now = utc_now()
            document = resource_adapter.validate_python(
                {
                    "id": document_id,
                    "agent_key": key,
                    "kind": "space",
                    "title": title,
                    "markdown": message.content,
                    "attachment_ids": message.attachment_ids,
                    "sources": message.sources,
                    "tags": [
                        "chat-result",
                        f"conversation:{conversation_id}",
                        f"message:{message_id}",
                    ],
                    "version": 1,
                    "created_at": now,
                    "updated_at": now,
                }
            )
            self._validate_links(db, key, document, document_id)
            self._save_resource(db, document)
            self._activity(
                db, key, "created", "resource", str(document_id), document.title
            )
            return document

    def update_resource(
        self,
        key: str,
        resource_id: UUID,
        value: ResourceInput,
        expected_version: int,
        *,
        preserve_memory_snapshot: bool = False,
    ) -> Resource:
        with self.connect(write=True) as db:
            current = self._resource(db, key, resource_id)
            updated = self._update_resource(
                db, key, current, value, expected_version, "updated"
            )
            if updated.kind == ResourceKind.MEMORY and not preserve_memory_snapshot:
                self._clear_conversation_memory_snapshots(db, key)
            return updated

    def _update_resource(
        self,
        db: sqlite3.Connection,
        key: str,
        current: Resource,
        value: ResourceInput,
        expected_version: int,
        action: str,
    ) -> Resource:
        self._check_version(current, expected_version)
        self._active(current)
        if value.kind != current.kind:
            raise StorageError("Resource kind cannot change")
        self._validate_links(db, key, value, current.id)
        content = value.model_dump()
        if "pinned" not in value.model_fields_set:
            # Editors that predate pinning must not unpin a record.
            content["pinned"] = current.pinned
        if current.kind == ResourceKind.MEMORY:
            for field_name in (
                "memory_type",
                "profile_slot",
                "entities",
                "cues",
                "valid_from",
                "valid_until",
                "superseded_by_id",
                "supersedes_id",
                "confidence",
                "source_conversation_id",
                "source_message_id",
                "last_recalled_at",
                "recall_count",
            ):
                if field_name not in value.model_fields_set:
                    content[field_name] = getattr(current, field_name)
        if current.kind == ResourceKind.CONVERSATION:
            for field_name in (
                "compacted_summary",
                "compacted_through_message_id",
                "compacted_at",
                "memory_extracted_through_message_id",
                "core_memories_snapshot",
                "core_memories_refreshed_at",
            ):
                if field_name not in value.model_fields_set:
                    content[field_name] = getattr(current, field_name)
        updated = resource_adapter.validate_python(
            {
                **content,
                "id": current.id,
                "agent_key": key,
                "version": current.version + 1,
                "created_at": current.created_at,
                "updated_at": utc_now(),
            }
        )
        self._save_resource(db, updated)
        self._activity(db, key, action, "resource", str(current.id), updated.title)
        return updated

    def trash_resource(
        self,
        key: str,
        resource_id: UUID,
        expected_version: int,
        *,
        preserve_memory_snapshot: bool = False,
    ) -> Resource:
        with self.connect(write=True) as db:
            current = self._resource(db, key, resource_id)
            self._check_version(current, expected_version)
            self._active(current)
            if db.execute(
                "SELECT 1 FROM resources WHERE agent_key = ? AND parent_id = ? AND deleted = 0 LIMIT 1",
                (key, str(resource_id)),
            ).fetchone() or (
                current.kind == ResourceKind.FOLDER
                and db.execute(
                    "SELECT 1 FROM assets WHERE agent_key = ? AND deleted = 0 AND json_extract(data, '$.folder_id') = ? LIMIT 1",
                    (key, str(resource_id)),
                ).fetchone()
            ):
                raise StorageError(
                    "Move or trash this folder's contents first"
                    if current.kind == ResourceKind.FOLDER
                    else "Move or trash this Space's active children first",
                    409,
                )
            now = utc_now()
            updated = current.model_copy(
                update={
                    "deleted_at": now,
                    "updated_at": now,
                    "version": current.version + 1,
                }
            )
            self._save_resource(db, updated)
            if updated.kind == ResourceKind.MEMORY and not preserve_memory_snapshot:
                self._clear_conversation_memory_snapshots(db, key)
            self._activity(
                db, key, "trashed", "resource", str(resource_id), current.title
            )
            return updated

    def restore_resource(
        self,
        key: str,
        resource_id: UUID,
        expected_version: int,
        *,
        preserve_memory_snapshot: bool = False,
    ) -> Resource:
        with self.connect(write=True) as db:
            current = self._resource(db, key, resource_id)
            self._check_version(current, expected_version)
            if not current.deleted_at:
                raise StorageError("This resource is not in trash", 409)
            self._validate_links(db, key, current, resource_id)
            updated = current.model_copy(
                update={
                    "deleted_at": None,
                    "updated_at": utc_now(),
                    "version": current.version + 1,
                }
            )
            self._save_resource(db, updated)
            if updated.kind == ResourceKind.MEMORY and not preserve_memory_snapshot:
                self._clear_conversation_memory_snapshots(db, key)
            self._activity(
                db, key, "restored", "resource", str(resource_id), current.title
            )
            return updated

    def versions(self, key: str, resource_id: UUID) -> list[ResourceVersion]:
        with self.connect() as db:
            self._resource(db, key, resource_id)
            return [
                ResourceVersion(
                    version=row["version"],
                    created_at=row["created_at"],
                    snapshot=resource_adapter.validate_json(row["snapshot"]),
                )
                for row in db.execute(
                    "SELECT * FROM revisions WHERE agent_key = ? AND resource_id = ? ORDER BY version DESC",
                    (key, str(resource_id)),
                )
            ]

    def restore_version(
        self,
        key: str,
        resource_id: UUID,
        version: int,
        expected_version: int,
        *,
        preserve_memory_snapshot: bool = False,
    ) -> Resource:
        with self.connect(write=True) as db:
            current = self._resource(db, key, resource_id)
            row = db.execute(
                "SELECT snapshot FROM revisions WHERE agent_key = ? AND resource_id = ? AND version = ?",
                (key, str(resource_id), version),
            ).fetchone()
            if row is None:
                raise StorageError("Version not found", 404)
            snapshot = resource_adapter.validate_json(row[0])
            # Restoring text does not change whether the record is pinned.
            value = resource_input_adapter.validate_python(
                snapshot.model_dump(exclude={*ResourceRecord.model_fields, "pinned"})
            )
            updated = self._update_resource(
                db, key, current, value, expected_version, "version_restored"
            )
            if updated.kind == ResourceKind.MEMORY and not preserve_memory_snapshot:
                self._clear_conversation_memory_snapshots(db, key)
            return updated

    def append_message(
        self, key: str, resource_id: UUID, message: Message, expected_version: int
    ) -> Resource:
        with self.connect(write=True) as db:
            current = self._resource(db, key, resource_id)
            if current.kind != ResourceKind.CONVERSATION:
                raise StorageError("Messages can only be added to conversations")
            if any(existing.id == message.id for existing in current.messages):
                raise StorageError("This message ID already exists", 409)
            value = resource_input_adapter.validate_python(
                {
                    **current.model_dump(exclude=set(ResourceRecord.model_fields)),
                    "messages": [*current.messages, message],
                }
            )
            return self._update_resource(
                db, key, current, value, expected_version, "message_added"
            )

    def update_conversation_compaction(
        self,
        key: str,
        resource_id: UUID,
        value: ConversationCompactionUpdate,
    ) -> Resource:
        with self.connect(write=True) as db:
            current = self._resource(db, key, resource_id)
            self._active(current)
            if current.kind != ResourceKind.CONVERSATION:
                raise StorageError("Only conversations can be compacted", 409)
            self._check_version(current, value.expected_version)
            if (
                value.require_idle
                and db.execute(
                    "SELECT 1 FROM agent_runs WHERE agent_key = ? AND conversation_id = ? "
                    "AND status IN ('queued', 'running') LIMIT 1",
                    (key, str(resource_id)),
                ).fetchone()
            ):
                raise StorageError(
                    "Conversation has active work and cannot be idle-compacted", 409
                )
            message_indices = {
                message.id: index for index, message in enumerate(current.messages)
            }
            target_index = message_indices.get(value.compacted_through_message_id)
            if target_index is None:
                raise StorageError(
                    "Compaction anchor message was not found in this conversation", 409
                )
            if current.compacted_through_message_id is not None:
                current_index = message_indices.get(
                    current.compacted_through_message_id
                )
                if current_index is not None and target_index < current_index:
                    raise StorageError(
                        "Compaction cannot move backwards to an earlier message", 409
                    )
            now = utc_now()
            updates: dict[str, object] = {
                "compacted_summary": value.compacted_summary,
                "compacted_through_message_id": value.compacted_through_message_id,
                "compacted_at": value.compacted_at or now,
                "version": current.version + 1,
                "updated_at": now,
            }
            if "core_memories_snapshot" in value.model_fields_set:
                updates["core_memories_snapshot"] = value.core_memories_snapshot
                updates["core_memories_refreshed_at"] = (
                    (value.core_memories_refreshed_at or now)
                    if value.core_memories_snapshot is not None
                    else None
                )
            updated = current.model_copy(update=updates)
            self._save_resource(db, updated)
            self._activity(
                db, key, "compacted", "resource", str(resource_id), updated.title
            )
            return updated

    def update_conversation_memory_state(
        self,
        key: str,
        resource_id: UUID,
        value: ConversationMemoryStateUpdate,
    ) -> Resource:
        """Advance memory extraction cursor and/or epoch-frozen Core Memories snapshot in place."""
        with self.connect(write=True) as db:
            current = self._resource(db, key, resource_id)
            self._active(current)
            if current.kind != ResourceKind.CONVERSATION:
                raise StorageError("Memory state applies only to conversations", 409)
            if value.expected_version is not None:
                self._check_version(current, value.expected_version)
            if (
                value.require_idle
                and db.execute(
                    "SELECT 1 FROM agent_runs WHERE agent_key = ? AND conversation_id = ? "
                    "AND status IN ('queued', 'running') LIMIT 1",
                    (key, str(resource_id)),
                ).fetchone()
            ):
                raise StorageError(
                    "Conversation has active work and cannot update memory state",
                    409,
                )
            now = utc_now()
            updates: dict[str, object] = {}
            if (
                "memory_extracted_through_message_id" in value.model_fields_set
                and value.memory_extracted_through_message_id is not None
            ):
                message_indices = {
                    message.id: index for index, message in enumerate(current.messages)
                }
                target_index = message_indices.get(
                    value.memory_extracted_through_message_id
                )
                if target_index is None:
                    raise StorageError(
                        "Memory cursor message was not found in this conversation",
                        409,
                    )
                if current.memory_extracted_through_message_id is not None:
                    current_index = message_indices.get(
                        current.memory_extracted_through_message_id
                    )
                    if current_index is not None and target_index < current_index:
                        raise StorageError(
                            "Memory cursor cannot move backwards to an earlier message",
                            409,
                        )
                updates["memory_extracted_through_message_id"] = (
                    value.memory_extracted_through_message_id
                )
            if "core_memories_snapshot" in value.model_fields_set:
                if not (
                    value.only_if_snapshot_unset
                    and current.core_memories_snapshot is not None
                ):
                    updates["core_memories_snapshot"] = value.core_memories_snapshot
                    updates["core_memories_refreshed_at"] = (
                        (value.core_memories_refreshed_at or now)
                        if value.core_memories_snapshot is not None
                        else None
                    )
            if not updates:
                return current
            updated = current.model_copy(update=updates)
            # Update internal tracking metadata in place without bumping resource
            # version so concurrent user chat sends never hit spurious 409 conflicts.
            db.execute(
                "UPDATE resources SET data = ? WHERE id = ?",
                (updated.model_dump_json(), str(resource_id)),
            )
            return updated

    def recall_memories(
        self, key: str, request: MemoryRecallRequest
    ) -> MemoryRecallResponse:
        """Hybrid 3-signal local recall: Porter BM25 + SQLite vector cosine + 1-hop entity graph."""
        with self.connect(write=request.touch_recalled) as db:
            self._agent(db, key)
            clauses = ["r.agent_key = ?", "r.kind = ?", "r.deleted = 0"]
            params: list[object] = [key, ResourceKind.MEMORY.value]
            if not request.include_superseded:
                clauses.append("json_extract(r.data, '$.valid_until') IS NULL")
            if request.memory_types:
                placeholders = ", ".join("?" for _ in request.memory_types)
                clauses.append(
                    f"json_extract(r.data, '$.memory_type') IN ({placeholders})"
                )
                params.extend(request.memory_types)
            excluded = {str(item) for item in request.exclude_ids}
            # Lazy hydration: read only lightweight ranking scalars for every eligible memory
            # and hydrate full Pydantic records only for the final top-K hits.
            rows = db.execute(
                "SELECT r.id, "
                "COALESCE(json_extract(r.data, '$.confidence'), 0.8), "
                "COALESCE(json_extract(r.data, '$.recall_count'), 0), "
                "COALESCE(json_extract(r.data, '$.pinned'), 0), "
                "r.updated_at "
                "FROM resources r WHERE " + " AND ".join(clauses),
                params,
            ).fetchall()
            metadata_by_id: dict[str, dict[str, object]] = {}
            for row in rows:
                mid = str(row[0])
                if mid in excluded:
                    continue
                updated_raw = row[4]
                updated_at: datetime | None = None
                if isinstance(updated_raw, str) and updated_raw:
                    try:
                        parsed = datetime.fromisoformat(updated_raw)
                        updated_at = (
                            parsed.replace(tzinfo=UTC)
                            if parsed.tzinfo is None
                            else parsed
                        )
                    except ValueError:
                        updated_at = None
                metadata_by_id[mid] = {
                    "confidence": float(row[1]) if row[1] is not None else 0.8,
                    "recall_count": int(row[2]) if row[2] is not None else 0,
                    "pinned": bool(row[3]),
                    "updated_at": updated_at,
                }
            if not metadata_by_id:
                return MemoryRecallResponse(hits=[])

            primary_terms = extract_query_terms(request.query, max_terms=16)
            context_terms = (
                extract_query_terms(request.recent_context, max_terms=8)
                if request.recent_context
                else []
            )
            known_entity_rows = db.execute(
                "SELECT DISTINCT entity_norm FROM memory_entities WHERE agent_key = ?",
                (key,),
            ).fetchall()
            known_entities = [str(r[0]) for r in known_entity_rows]
            primary_entities = extract_entity_candidates(request.query, known_entities)
            context_entities = (
                [
                    ent
                    for ent in extract_entity_candidates(
                        request.recent_context, known_entities
                    )
                    if ent not in primary_entities
                ]
                if request.recent_context
                else []
            )
            primary_combined = list(dict.fromkeys([*primary_terms, *primary_entities]))
            context_only_terms = [
                t
                for t in dict.fromkeys([*context_terms, *context_entities])
                if t not in primary_combined
            ]
            # If the caller supplied a non-empty query that reduced purely to filler/stopwords
            # and matched no known entity, skip archival recall instead of letting prior-turn
            # recent_context drag unrelated memories into casual small talk.
            if request.query.strip() and not primary_combined:
                return MemoryRecallResponse(hits=[])
            if not primary_combined and not context_only_terms:
                return MemoryRecallResponse(hits=[])

            # Signal 1: Porter-stemmed multi-column BM25 FTS5 (title > entities > cues > tags > markdown).
            lexical_ids: list[str] = []
            lexical_bm25: dict[str, float] = {}
            fts_source_terms = primary_combined or context_only_terms
            fts_expr = build_fts_or_expression(fts_source_terms)
            if fts_expr:
                try:
                    fts_rows = db.execute(
                        """SELECT id, bm25(memory_fts, 0.0, 0.0, 5.0, 4.5, 3.5, 2.5, 1.0) AS rank
                        FROM memory_fts
                        WHERE memory_fts MATCH ? AND agent_key = ?
                        ORDER BY rank ASC
                        LIMIT 40""",
                        (fts_expr, key),
                    ).fetchall()
                    for r in fts_rows:
                        mid = str(r[0])
                        if mid in metadata_by_id:
                            lexical_ids.append(mid)
                            lexical_bm25[mid] = float(r[1])
                except sqlite3.OperationalError:
                    lexical_ids = []

            context_lexical_ids: list[str] = []
            if primary_combined and context_only_terms:
                ctx_fts_expr = build_fts_or_expression(context_only_terms)
                if ctx_fts_expr:
                    try:
                        ctx_rows = db.execute(
                            """SELECT id, bm25(memory_fts, 0.0, 0.0, 5.0, 4.5, 3.5, 2.5, 1.0) AS rank
                            FROM memory_fts
                            WHERE memory_fts MATCH ? AND agent_key = ?
                            ORDER BY rank ASC
                            LIMIT 25""",
                            (ctx_fts_expr, key),
                        ).fetchall()
                        context_lexical_ids = [
                            str(r[0]) for r in ctx_rows if str(r[0]) in metadata_by_id
                        ]
                    except sqlite3.OperationalError:
                        context_lexical_ids = []

            # Signal 2: Exact cosine similarity over local float32 SQLite vectors.
            # When the active message has no primary lexical/entity hit, score vectors against
            # the active message alone so prior-turn context cannot push unrelated memories over cutoff.
            vec_context = (
                request.recent_context if (lexical_ids or primary_entities) else ""
            )
            q_vec = compute_query_vector(request.query, vec_context)
            vec_rows = db.execute(
                "SELECT memory_id, vec FROM memory_vectors WHERE agent_key = ? AND model = ?",
                (key, VECTOR_MODEL_HASH),
            ).fetchall()
            vec_candidates = [
                (str(r[0]), bytes(r[1]))
                for r in vec_rows
                if str(r[0]) in metadata_by_id
            ]
            semantic_scores = score_vectors(q_vec, vec_candidates, min_score=0.22)[:40]

            # Signal 3: IDF-weighted entity lookup + 1-hop shared-entity graph expansion.
            def _lookup_entities(entities_list: list[str]) -> list[str]:
                if not entities_list:
                    return []
                placeholders = ", ".join("?" for _ in entities_list)
                ent_rows = db.execute(
                    f"""WITH ent_freq AS (
                        SELECT entity_norm, COUNT(*) AS doc_freq
                        FROM memory_entities
                        WHERE agent_key = ? AND entity_norm IN ({placeholders})
                        GROUP BY entity_norm
                    )
                    SELECT me.memory_id, SUM(1.0 / (1.0 + ef.doc_freq)) AS idf_score
                    FROM memory_entities me
                    JOIN ent_freq ef ON ef.entity_norm = me.entity_norm
                    WHERE me.agent_key = ? AND me.entity_norm IN ({placeholders})
                    GROUP BY me.memory_id
                    ORDER BY idf_score DESC, me.memory_id
                    LIMIT 40""",
                    [key, *entities_list, key, *entities_list],
                ).fetchall()
                return [str(r[0]) for r in ent_rows if str(r[0]) in metadata_by_id]

            entity_ids = _lookup_entities(
                primary_entities if primary_combined else context_entities
            )
            context_entity_ids = (
                _lookup_entities(context_entities)
                if primary_combined and context_entities
                else []
            )
            graph_neighbor_ids: list[str] = []
            if entity_ids:
                seed_placeholders = ", ".join("?" for _ in entity_ids[:10])
                neighbor_rows = db.execute(
                    f"""SELECT target_memory_id, SUM(weight) AS total_w
                    FROM memory_links
                    WHERE agent_key = ? AND source_memory_id IN ({seed_placeholders})
                      AND relation = 'shared_entity'
                    GROUP BY target_memory_id
                    ORDER BY total_w DESC, target_memory_id
                    LIMIT 20""",
                    [key, *entity_ids[:10]],
                ).fetchall()
                entity_set = set(entity_ids)
                graph_neighbor_ids = [
                    str(r[0])
                    for r in neighbor_rows
                    if str(r[0]) in metadata_by_id and str(r[0]) not in entity_set
                ]

            now = utc_now()
            fused = fuse_hybrid_rankings(
                lexical_ids=lexical_ids,
                semantic_scores=semantic_scores,
                entity_ids=entity_ids,
                graph_neighbor_ids=graph_neighbor_ids,
                metadata_by_id=metadata_by_id,
                now=now,
                lexical_bm25=lexical_bm25,
                context_lexical_ids=context_lexical_ids,
                context_entity_ids=context_entity_ids,
                corpus_size=len(metadata_by_id),
            )[: request.limit]

            if not fused:
                return MemoryRecallResponse(hits=[])

            hit_ids = [mid for mid, _, _ in fused]
            hit_placeholders = ", ".join("?" for _ in hit_ids)
            hydrated_rows = db.execute(
                f"SELECT id, data FROM resources WHERE agent_key = ? AND id IN ({hit_placeholders})",
                [key, *hit_ids],
            ).fetchall()
            hydrated_by_id: dict[str, MarkdownResource] = {}
            for row in hydrated_rows:
                res = resource_adapter.validate_json(row[1])
                if isinstance(res, MarkdownResource):
                    hydrated_by_id[str(row[0])] = res

            hits: list[MemoryRecallHit] = []
            for mid, score, reasons in fused:
                mem = hydrated_by_id.get(mid)
                if mem is None:
                    continue
                if request.touch_recalled:
                    mem = mem.model_copy(
                        update={
                            "last_recalled_at": now,
                            "recall_count": mem.recall_count + 1,
                        }
                    )
                    # Update reinforcement stats in place without bumping version or invalidating KV snapshots.
                    db.execute(
                        "UPDATE resources SET data = ? WHERE id = ?",
                        (mem.model_dump_json(), mid),
                    )
                hits.append(
                    MemoryRecallHit(
                        memory=mem, score=round(score, 6), match_reasons=reasons
                    )
                )
            return MemoryRecallResponse(hits=hits)

    def supersede_memory(
        self, key: str, resource_id: UUID, value: MemorySupersedeInput
    ) -> MemorySupersedeResult:
        """Mark an active memory superseded/resolved and optionally link a replacement."""
        with self.connect(write=True) as db:
            current = self._resource(db, key, resource_id)
            if current.kind != ResourceKind.MEMORY or not isinstance(
                current, MarkdownResource
            ):
                raise StorageError("Only memories can be superseded", 409)
            self._active(current)
            if value.expected_version is not None:
                self._check_version(current, value.expected_version)
            now = utc_now()
            valid_until = value.valid_until or now
            replacement: MarkdownResource | None = None
            if value.replacement is not None:
                rep_in = value.replacement
                rep_id = uuid4()
                replacement = MarkdownResource.model_validate(
                    {
                        "id": rep_id,
                        "agent_key": key,
                        "kind": ResourceKind.MEMORY,
                        "title": rep_in.title,
                        "markdown": rep_in.markdown,
                        "tags": rep_in.tags,
                        "memory_type": rep_in.memory_type,
                        "profile_slot": rep_in.profile_slot,
                        "entities": rep_in.entities,
                        "cues": rep_in.cues,
                        "valid_from": rep_in.valid_from or now,
                        "valid_until": None,
                        "supersedes_id": current.id,
                        "superseded_by_id": None,
                        "confidence": rep_in.confidence,
                        "pinned": rep_in.pinned,
                        "source_conversation_id": rep_in.source_conversation_id,
                        "source_message_id": rep_in.source_message_id,
                        "version": 1,
                        "created_at": now,
                        "updated_at": now,
                    }
                )
                self._save_resource(db, replacement)
                self._activity(
                    db,
                    key,
                    "created",
                    "resource",
                    str(replacement.id),
                    replacement.title,
                )
            superseded = current.model_copy(
                update={
                    "valid_until": valid_until,
                    "superseded_by_id": replacement.id if replacement else None,
                    "profile_slot": None,
                    "version": current.version + 1,
                    "updated_at": now,
                }
            )
            self._save_resource(db, superseded)
            self._activity(
                db, key, "superseded", "resource", str(superseded.id), superseded.title
            )
            if not value.preserve_memory_snapshot:
                self._clear_conversation_memory_snapshots(db, key)
            return MemorySupersedeResult(superseded=superseded, replacement=replacement)

    def find_memory_duplicates(
        self,
        key: str,
        *,
        min_similarity: float = 0.78,
        limit: int = 20,
    ) -> list[MemoryDuplicatePair]:
        """Find high-similarity active memory pairs for idle dreaming consolidation."""
        with self.connect() as db:
            self._agent(db, key)
            rows = db.execute(
                """SELECT r.id, r.data, mv.vec
                FROM resources r
                JOIN memory_vectors mv ON mv.memory_id = r.id
                WHERE r.agent_key = ?
                  AND r.kind = ?
                  AND r.deleted = 0
                  AND json_extract(r.data, '$.valid_until') IS NULL
                  AND mv.model = ?""",
                (key, ResourceKind.MEMORY.value, VECTOR_MODEL_HASH),
            ).fetchall()
            by_id: dict[str, MarkdownResource] = {}
            vectors: list[tuple[str, bytes]] = []
            for row in rows:
                mid = str(row[0])
                res = resource_adapter.validate_json(row[1])
                if isinstance(res, MarkdownResource):
                    by_id[mid] = res
                    vectors.append((mid, bytes(row[2])))
            pairs = find_similar_vector_pairs(
                vectors, min_similarity=min_similarity, limit=limit
            )
            return [
                MemoryDuplicatePair(
                    first=by_id[a], second=by_id[b], similarity=round(sim, 4)
                )
                for a, b, sim in pairs
                if a in by_id and b in by_id
            ]

    @staticmethod
    def _observation_from_row(row: sqlite3.Row) -> MemoryObservation:
        return MemoryObservation(
            id=UUID(str(row["id"])),
            agent_key=str(row["agent_key"]),
            conversation_id=(
                UUID(str(row["conversation_id"])) if row["conversation_id"] else None
            ),
            observed_date=str(row["observed_date"]),
            created_at=datetime.fromisoformat(str(row["created_at"])),
            content=str(row["content"]),
            entities=json.loads(str(row["entities_json"])),
            importance=float(row["importance"]),
            compacted=bool(row["compacted"]),
            source_through_message_id=(
                UUID(str(row["source_through_message_id"]))
                if row["source_through_message_id"]
                else None
            ),
        )

    def list_memory_observations(
        self,
        key: str,
        *,
        include_compacted: bool = False,
        limit: int = 50,
    ) -> list[MemoryObservation]:
        with self.connect() as db:
            self._agent(db, key)
            clause = "" if include_compacted else "AND compacted = 0"
            rows = db.execute(
                f"""SELECT * FROM memory_observations
                WHERE agent_key = ? {clause}
                ORDER BY observed_date DESC, created_at DESC, id DESC
                LIMIT ?""",
                (key, limit),
            ).fetchall()
            return [self._observation_from_row(row) for row in rows]

    def create_memory_observation(
        self, key: str, value: MemoryObservationInput
    ) -> MemoryObservation:
        now = utc_now()
        obs_id = uuid4()
        entities = list(
            dict.fromkeys(" ".join(e.split()) for e in value.entities if e.strip())
        )
        with self.connect(write=True) as db:
            self._agent(db, key)
            db.execute(
                """INSERT INTO memory_observations VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)""",
                (
                    str(obs_id),
                    key,
                    str(value.conversation_id) if value.conversation_id else None,
                    value.observed_date.strip(),
                    now.isoformat(),
                    value.content.strip(),
                    json.dumps(entities),
                    float(value.importance),
                    (
                        str(value.source_through_message_id)
                        if value.source_through_message_id
                        else None
                    ),
                ),
            )
        return MemoryObservation(
            id=obs_id,
            agent_key=key,
            conversation_id=value.conversation_id,
            observed_date=value.observed_date.strip(),
            created_at=now,
            content=value.content.strip(),
            entities=entities,
            importance=float(value.importance),
            compacted=False,
            source_through_message_id=value.source_through_message_id,
        )

    def reflect_memory_observations(
        self, key: str, value: MemoryObservationReflectInput
    ) -> list[MemoryObservation]:
        """Mark older observations compacted and append condensed milestone observations."""
        now = utc_now()
        created: list[MemoryObservation] = []
        with self.connect(write=True) as db:
            self._agent(db, key)
            placeholders = ", ".join("?" for _ in value.compacted_ids)
            db.execute(
                f"UPDATE memory_observations SET compacted = 1 WHERE agent_key = ? AND id IN ({placeholders})",
                [key, *(str(oid) for oid in value.compacted_ids)],
            )
            for item in value.summary_observations:
                obs_id = uuid4()
                entities = list(
                    dict.fromkeys(
                        " ".join(e.split()) for e in item.entities if e.strip()
                    )
                )
                db.execute(
                    """INSERT INTO memory_observations VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)""",
                    (
                        str(obs_id),
                        key,
                        str(item.conversation_id) if item.conversation_id else None,
                        item.observed_date.strip(),
                        now.isoformat(),
                        item.content.strip(),
                        json.dumps(entities),
                        float(item.importance),
                        (
                            str(item.source_through_message_id)
                            if item.source_through_message_id
                            else None
                        ),
                    ),
                )
                created.append(
                    MemoryObservation(
                        id=obs_id,
                        agent_key=key,
                        conversation_id=item.conversation_id,
                        observed_date=item.observed_date.strip(),
                        created_at=now,
                        content=item.content.strip(),
                        entities=entities,
                        importance=float(item.importance),
                        compacted=False,
                        source_through_message_id=item.source_through_message_id,
                    )
                )
        return created

    @staticmethod
    def _asset(db: sqlite3.Connection, key: str, asset_id: UUID) -> Asset:
        row = db.execute(
            "SELECT data FROM assets WHERE agent_key = ? AND id = ?",
            (key, str(asset_id)),
        ).fetchone()
        if row is None:
            raise StorageError("Asset not found in this namespace", 404)
        return Asset.model_validate_json(row[0])

    def _active_folder(
        self, db: sqlite3.Connection, key: str, folder_id: UUID
    ) -> Resource | None:
        row = db.execute(
            "SELECT data FROM resources WHERE agent_key = ? AND id = ?",
            (key, str(folder_id)),
        ).fetchone()
        if row is None:
            return None
        folder = resource_adapter.validate_json(row[0])
        if folder.kind != ResourceKind.FOLDER or folder.deleted_at:
            return None
        return folder

    def _require_folder(
        self, db: sqlite3.Connection, key: str, folder_id: UUID | None
    ) -> None:
        if folder_id is not None and self._active_folder(db, key, folder_id) is None:
            raise StorageError("Folder must be an active folder in this namespace")

    def get_asset(self, key: str, asset_id: UUID) -> Asset:
        with self.connect() as db:
            self._agent(db, key)
            return self._asset(db, key, asset_id)

    def list_assets(
        self,
        key: str,
        images: bool = False,
        trash: bool = False,
        query: str = "",
        limit: int | None = None,
        offset: int = 0,
    ) -> list[Asset]:
        with self.connect() as db:
            self._agent(db, key)
            rows = db.execute(
                "SELECT data FROM assets WHERE agent_key = ? AND deleted = ? AND (? = 0 OR is_image = 1) ORDER BY updated_at DESC, id",
                (key, int(trash), int(images)),
            )
            assets = (Asset.model_validate_json(row[0]) for row in rows)
            tokens = query.casefold().split()
            matches = (
                asset
                for asset in assets
                if all(
                    token
                    in " ".join(
                        [
                            asset.title,
                            asset.filename,
                            *asset.tags,
                            *(
                                f"{source.label} {source.url}"
                                for source in asset.sources
                            ),
                        ]
                    ).casefold()
                    for token in tokens
                )
            )
            return list(
                islice(matches, offset, None if limit is None else offset + limit)
            )

    @staticmethod
    def _save_asset(db: sqlite3.Connection, asset: Asset) -> None:
        db.execute(
            """INSERT INTO assets VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET deleted=excluded.deleted, updated_at=excluded.updated_at, data=excluded.data""",
            (
                str(asset.id),
                asset.agent_key,
                int(asset.deleted_at is not None),
                int(asset.is_image),
                asset.updated_at.isoformat(),
                asset.model_dump_json(),
            ),
        )

    def create_asset(
        self,
        asset: Asset,
        image_job_id: UUID | None = None,
        plugin_job_id: UUID | None = None,
    ) -> Asset:
        if image_job_id is not None and plugin_job_id is not None:
            raise StorageError("Asset upload cannot reference two jobs", 409)
        with self.connect(write=True) as db:
            self._agent(db, asset.agent_key)
            job = None
            plugin_job = None
            if image_job_id is not None:
                job = self._image_job(db, asset.agent_key, image_job_id)
                if job.upload_status not in {"pending", "completed"}:
                    raise StorageError("This image upload is closed", 409)
                if asset.id != uuid5(job.id, "image") or not asset.is_image:
                    raise StorageError(
                        "Image uploads require their reserved artwork", 409
                    )
            elif plugin_job_id is not None:
                plugin_job = self._plugin_job(db, asset.agent_key, plugin_job_id)
                if plugin_job.upload_status not in {"pending", "completed"}:
                    raise StorageError("This plugin upload is closed", 409)
                if asset.id != uuid5(plugin_job.id, "asset"):
                    raise StorageError(
                        "Plugin uploads require their reserved asset ID", 409
                    )
                if plugin_job.job_kind == "image" and not asset.is_image:
                    raise StorageError(
                        "Image uploads require their reserved artwork", 409
                    )
            row = db.execute(
                "SELECT data FROM assets WHERE id = ?", (str(asset.id),)
            ).fetchone()
            if row is not None:
                current = Asset.model_validate_json(row[0])
                replay_fields = {
                    "agent_key",
                    "filename",
                    "media_type",
                    "size_bytes",
                    "sha256",
                    "is_image",
                    "title",
                    "tags",
                    "sources",
                }
                if current.deleted_at is None and all(
                    getattr(current, field) == getattr(asset, field)
                    for field in replay_fields
                ):
                    asset = current
                else:
                    raise StorageError("This asset ID is already in use", 409)
            else:
                if job is not None and job.upload_status == "completed":
                    raise StorageError(
                        "Completed image artwork cannot be recreated", 409
                    )
                if plugin_job is not None and plugin_job.upload_status == "completed":
                    raise StorageError(
                        "Completed plugin asset cannot be recreated", 409
                    )
                self._require_folder(db, asset.agent_key, asset.folder_id)
                self._save_asset(db, asset)
                self._activity(
                    db, asset.agent_key, "uploaded", "asset", str(asset.id), asset.title
                )
            if job is not None and job.upload_status == "pending":
                self._save_image_job(
                    db,
                    job.model_copy(
                        update={
                            "upload_status": "completed",
                            "version": job.version + 1,
                            "updated_at": utc_now(),
                        }
                    ),
                )
            if plugin_job is not None and plugin_job.upload_status == "pending":
                self._save_plugin_job(
                    db,
                    plugin_job.model_copy(
                        update={
                            "upload_status": "completed",
                            "version": plugin_job.version + 1,
                            "updated_at": utc_now(),
                        }
                    ),
                )
        return asset

    def update_asset(
        self, key: str, asset_id: UUID, value: AssetMetadata, expected_version: int
    ) -> Asset:
        with self.connect(write=True) as db:
            current = self._asset(db, key, asset_id)
            self._check_version(current, expected_version)
            self._active(current)
            # Omitted pin and folder fields keep their saved values.
            kept = {"pinned", "folder_id"} - value.model_fields_set
            if "folder_id" not in kept:
                self._require_folder(db, key, value.folder_id)
            updated = Asset.model_validate(
                {
                    **current.model_dump(),
                    **value.model_dump(exclude=kept),
                    "version": current.version + 1,
                    "updated_at": utc_now(),
                }
            )
            self._save_asset(db, updated)
            self._activity(db, key, "updated", "asset", str(asset_id), updated.title)
            return updated

    def trash_asset(self, key: str, asset_id: UUID, expected_version: int) -> Asset:
        with self.connect(write=True) as db:
            current = self._asset(db, key, asset_id)
            self._check_version(current, expected_version)
            self._active(current)
            for row in db.execute(
                "SELECT data FROM resources WHERE agent_key = ? AND deleted = 0", (key,)
            ):
                if asset_id in asset_references(resource_adapter.validate_json(row[0])):
                    raise StorageError(
                        "Remove this asset from active resources before moving it to trash",
                        409,
                    )
            for row in db.execute(
                "SELECT data FROM regular_chat_messages WHERE agent_key = ? AND instr(data, ?) > 0",
                (key, str(asset_id)),
            ):
                if (
                    asset_id
                    in RegularChatMessage.model_validate_json(row[0]).attachment_ids
                ):
                    raise StorageError(
                        "Remove this asset from active chats before moving it to trash",
                        409,
                    )
            now = utc_now()
            updated = current.model_copy(
                update={
                    "deleted_at": now,
                    "updated_at": now,
                    "version": current.version + 1,
                }
            )
            self._save_asset(db, updated)
            agent = self._agent(db, key)
            if agent.selected_pet_id:
                pet = self._pet(db, key, agent.selected_pet_id)
                if asset_id in pet.asset_references():
                    db.execute(
                        "UPDATE agents SET selected_pet_id = NULL WHERE key = ?", (key,)
                    )
            self._activity(db, key, "trashed", "asset", str(asset_id), current.title)
            return updated

    def restore_asset(self, key: str, asset_id: UUID, expected_version: int) -> Asset:
        with self.connect(write=True) as db:
            current = self._asset(db, key, asset_id)
            self._check_version(current, expected_version)
            if not current.deleted_at:
                raise StorageError("This asset is not in trash", 409)
            folder_id = current.folder_id
            if folder_id and self._active_folder(db, key, folder_id) is None:
                # A file whose folder is gone comes back at the top level.
                folder_id = None
            updated = current.model_copy(
                update={
                    "folder_id": folder_id,
                    "deleted_at": None,
                    "updated_at": utc_now(),
                    "version": current.version + 1,
                }
            )
            self._save_asset(db, updated)
            self._activity(db, key, "restored", "asset", str(asset_id), current.title)
            return updated

    def stats(self, key: str) -> Stats:
        with self.connect() as db:
            self._agent(db, key)
            counts = {kind: 0 for kind in ResourceKind}
            for row in db.execute(
                "SELECT kind, count(*) AS total FROM resources WHERE agent_key = ? AND deleted = 0 GROUP BY kind",
                (key,),
            ):
                counts[ResourceKind(row["kind"])] = row["total"]
            assets = [
                Asset.model_validate_json(row[0])
                for row in db.execute(
                    "SELECT data FROM assets WHERE agent_key = ?", (key,)
                )
            ]
            return Stats(
                resources=counts,
                assets=sum(asset.deleted_at is None for asset in assets),
                images=sum(
                    asset.is_image and asset.deleted_at is None for asset in assets
                ),
                trashed_assets=sum(asset.deleted_at is not None for asset in assets),
                trashed_resources=db.execute(
                    "SELECT count(*) FROM resources WHERE agent_key = ? AND deleted = 1",
                    (key,),
                ).fetchone()[0],
                storage_bytes=sum(asset.size_bytes for asset in assets),
                database_bytes=sum(
                    path.stat().st_size
                    for path in [
                        self.database_path,
                        Path(str(self.database_path) + "-wal"),
                    ]
                    if path.exists()
                ),
                revisions=db.execute(
                    "SELECT count(*) FROM revisions WHERE agent_key = ?", (key,)
                ).fetchone()[0],
            )

    def export_manifest(self, db: sqlite3.Connection, key: str) -> ExportManifest:
        return ExportManifest(
            exported_at=utc_now(),
            agent=self._agent(db, key),
            resources=[
                resource_adapter.validate_json(row[0])
                for row in db.execute(
                    "SELECT data FROM resources WHERE agent_key = ? ORDER BY id", (key,)
                )
            ],
            versions=[
                ExportRevision(
                    resource_id=row["resource_id"],
                    version=row["version"],
                    created_at=row["created_at"],
                    snapshot=resource_adapter.validate_json(row["snapshot"]),
                )
                for row in db.execute(
                    "SELECT * FROM revisions WHERE agent_key = ? ORDER BY resource_id, version",
                    (key,),
                )
            ],
            assets=[
                Asset.model_validate_json(row[0])
                for row in db.execute(
                    "SELECT data FROM assets WHERE agent_key = ? ORDER BY id", (key,)
                )
            ],
            pet_jobs=[
                PetJob.model_validate_json(row[0])
                for row in db.execute(
                    "SELECT data FROM pet_jobs WHERE agent_key = ? ORDER BY id", (key,)
                )
            ],
            agent_runs=[
                AgentRun.model_validate_json(row[0])
                for row in db.execute(
                    "SELECT data FROM agent_runs WHERE agent_key = ? ORDER BY id",
                    (key,),
                )
            ],
            image_jobs=[
                ImageJob.model_validate_json(row[0])
                for row in db.execute(
                    "SELECT data FROM image_jobs WHERE agent_key = ? ORDER BY id",
                    (key,),
                )
            ],
            activity=[
                Activity.model_validate_json(row[0])
                for row in db.execute(
                    "SELECT data FROM activity WHERE agent_key = ? ORDER BY sequence DESC",
                    (key,),
                )
            ],
            agent_routines=[
                AgentRoutine.model_validate_json(row[0])
                for row in db.execute(
                    "SELECT data FROM agent_routines WHERE agent_key = ? ORDER BY next_run_at, id",
                    (key,),
                )
            ],
            agent_routine_runs=[
                RoutineRun.model_validate_json(row[0])
                for row in db.execute(
                    "SELECT data FROM agent_routine_runs WHERE agent_key = ? ORDER BY created_at, id",
                    (key,),
                )
            ],
            heartbeat_state=self._heartbeat_row(db, key),
            sites=self._export_sites(db, key),
            regular_chat_threads=[
                RegularChatThread.model_validate_json(row[0])
                for row in db.execute(
                    "SELECT data FROM regular_chat_threads WHERE agent_key = ? ORDER BY created_at, id",
                    (key,),
                )
            ],
            regular_chat_messages=[
                RegularChatMessage.model_validate_json(row[0])
                for row in db.execute(
                    "SELECT data FROM regular_chat_messages WHERE agent_key = ? ORDER BY thread_id, seq",
                    (key,),
                )
            ],
        )

    def list_mcp_servers(self) -> list[McpServer]:
        with self.connect() as db:
            return [
                McpServer.model_validate_json(row[0])
                for row in db.execute("SELECT data FROM mcp_servers ORDER BY slug")
            ]

    def get_mcp_server(self, server_id: UUID) -> McpServer:
        with self.connect() as db:
            row = db.execute(
                "SELECT data FROM mcp_servers WHERE id = ?", (str(server_id),)
            ).fetchone()
            if not row:
                raise StorageError("MCP server not found", 404)
            return McpServer.model_validate_json(row[0])

    def create_mcp_server(self, value: McpServerInput) -> McpServer:
        with self.connect(write=True) as db:
            if db.execute(
                "SELECT 1 FROM mcp_servers WHERE slug = ?", (value.slug,)
            ).fetchone():
                raise StorageError(
                    f"An integration with identifier '{value.slug}' already exists", 409
                )
            now = utc_now()
            server = McpServer(
                id=uuid4(),
                version=1,
                created_at=now,
                updated_at=now,
                **value.model_dump(),
            )
            db.execute(
                "INSERT INTO mcp_servers (id, slug, updated_at, data) VALUES (?, ?, ?, ?)",
                (
                    str(server.id),
                    server.slug,
                    now.isoformat(),
                    server.model_dump_json(),
                ),
            )
            return server

    def update_mcp_server(self, server_id: UUID, value: McpServerUpdate) -> McpServer:
        with self.connect(write=True) as db:
            row = db.execute(
                "SELECT data FROM mcp_servers WHERE id = ?", (str(server_id),)
            ).fetchone()
            if not row:
                raise StorageError("MCP server not found", 404)
            current = McpServer.model_validate_json(row[0])
            if current.version != value.expected_version:
                raise StorageError("MCP server changed; reload before saving", 409)
            if (
                value.slug != current.slug
                and db.execute(
                    "SELECT 1 FROM mcp_servers WHERE slug = ? AND id != ?",
                    (value.slug, str(server_id)),
                ).fetchone()
            ):
                raise StorageError(
                    f"An integration with identifier '{value.slug}' already exists", 409
                )
            now = utc_now()
            updated = McpServer(
                id=current.id,
                version=current.version + 1,
                created_at=current.created_at,
                updated_at=now,
                **value.model_dump(exclude={"expected_version"}),
            )
            db.execute(
                "UPDATE mcp_servers SET slug = ?, updated_at = ?, data = ? WHERE id = ?",
                (
                    updated.slug,
                    now.isoformat(),
                    updated.model_dump_json(),
                    str(server_id),
                ),
            )
            return updated

    def delete_mcp_server(self, server_id: UUID) -> None:
        with self.connect(write=True) as db:
            cursor = db.execute(
                "DELETE FROM mcp_servers WHERE id = ?", (str(server_id),)
            )
            if cursor.rowcount == 0:
                raise StorageError("MCP server not found", 404)
            db.execute(
                "DELETE FROM mcp_oauth_states WHERE server_id = ?", (str(server_id),)
            )
            db.execute(
                "DELETE FROM mcp_event_subscriptions WHERE server_id = ?",
                (str(server_id),),
            )
            db.execute(
                "DELETE FROM plugin_watches WHERE server_id = ?", (str(server_id),)
            )

    def save_mcp_oauth_state(self, value: McpOAuthState) -> McpOAuthState:
        with self.connect(write=True) as db:
            now = utc_now()
            db.execute(
                "DELETE FROM mcp_oauth_states WHERE expires_at <= ?", (now.isoformat(),)
            )
            db.execute(
                "INSERT OR REPLACE INTO mcp_oauth_states (state, server_id, expires_at, data) "
                "VALUES (?, ?, ?, ?)",
                (
                    value.state,
                    str(value.server_id),
                    value.expires_at.isoformat(),
                    value.model_dump_json(),
                ),
            )
            return value

    def consume_mcp_oauth_state(self, state: str) -> McpOAuthState:
        with self.connect(write=True) as db:
            row = db.execute(
                "SELECT data FROM mcp_oauth_states WHERE state = ?", (state,)
            ).fetchone()
            if not row:
                raise StorageError("Authorization session expired or not found", 404)
            db.execute("DELETE FROM mcp_oauth_states WHERE state = ?", (state,))
            saved = McpOAuthState.model_validate_json(row[0])
            if saved.expires_at <= utc_now():
                raise StorageError("Authorization session expired", 410)
            return saved

    def upsert_t3_watch(self, value: T3ThreadWatchInput) -> T3ThreadWatch:
        with self.connect(write=True) as db:
            row = db.execute(
                "SELECT data FROM t3_thread_watches WHERE id = ?", (str(value.id),)
            ).fetchone()
            if row:
                return T3ThreadWatch.model_validate_json(row[0])
            now = utc_now()
            watch = T3ThreadWatch(
                **value.model_dump(),
                status="watching",
                last_pending_request_id=None,
                version=1,
                created_at=now,
                updated_at=now,
            )
            db.execute(
                "INSERT INTO t3_thread_watches (id, status, updated_at, data) VALUES (?, ?, ?, ?)",
                (str(watch.id), watch.status, now.isoformat(), watch.model_dump_json()),
            )
            return watch

    def list_t3_watches(
        self, status: Literal["watching", "delivered", "dropped"] | None = None
    ) -> list[T3ThreadWatch]:
        with self.connect() as db:
            if status is None:
                rows = db.execute(
                    "SELECT data FROM t3_thread_watches ORDER BY updated_at"
                )
            else:
                rows = db.execute(
                    "SELECT data FROM t3_thread_watches WHERE status = ? ORDER BY updated_at",
                    (status,),
                )
            return [T3ThreadWatch.model_validate_json(row[0]) for row in rows]

    def update_t3_watch(
        self, watch_id: UUID, value: T3ThreadWatchUpdate
    ) -> T3ThreadWatch:
        with self.connect(write=True) as db:
            row = db.execute(
                "SELECT data FROM t3_thread_watches WHERE id = ?", (str(watch_id),)
            ).fetchone()
            if not row:
                raise StorageError("T3 thread watch not found", 404)
            current = T3ThreadWatch.model_validate_json(row[0])
            if current.version != value.expected_version:
                raise StorageError("T3 thread watch changed; reload before saving", 409)
            now = utc_now()
            updated = current.model_copy(
                update={
                    "status": value.status,
                    "run_id": value.run_id
                    if value.run_id is not None
                    else current.run_id,
                    "thread_link": value.thread_link
                    if value.thread_link is not None
                    else current.thread_link,
                    "thread_title": value.thread_title
                    if value.thread_title is not None
                    else current.thread_title,
                    "last_pending_request_id": value.last_pending_request_id,
                    "version": current.version + 1,
                    "updated_at": now,
                }
            )
            db.execute(
                "UPDATE t3_thread_watches SET status = ?, updated_at = ?, data = ? WHERE id = ?",
                (
                    updated.status,
                    now.isoformat(),
                    updated.model_dump_json(),
                    str(watch_id),
                ),
            )
            return updated

    def list_builtin_plugins(self) -> list[BuiltinPluginState]:
        with self.connect() as db:
            return [
                BuiltinPluginState.model_validate_json(row[0])
                for row in db.execute("SELECT data FROM builtin_plugins ORDER BY slug")
            ]

    def get_builtin_plugin(self, slug: str) -> BuiltinPluginState:
        with self.connect() as db:
            row = db.execute(
                "SELECT data FROM builtin_plugins WHERE slug = ?", (slug,)
            ).fetchone()
            if not row:
                raise StorageError("Built-in plugin state not found", 404)
            return BuiltinPluginState.model_validate_json(row[0])

    def upsert_builtin_plugin(
        self, slug: str, value: BuiltinPluginStateInput
    ) -> BuiltinPluginState:
        with self.connect(write=True) as db:
            row = db.execute(
                "SELECT data FROM builtin_plugins WHERE slug = ?", (slug,)
            ).fetchone()
            now = utc_now()
            if row is None:
                if value.expected_version is not None:
                    raise StorageError(
                        "Built-in plugin state not found; reload before saving", 409
                    )
                saved = BuiltinPluginState(
                    slug=slug,
                    enabled=value.enabled,
                    config=value.config,
                    version=1,
                    created_at=now,
                    updated_at=now,
                )
            else:
                current = BuiltinPluginState.model_validate_json(row[0])
                if (
                    value.expected_version is not None
                    and current.version != value.expected_version
                ):
                    raise StorageError(
                        "Built-in plugin changed; reload before saving", 409
                    )
                saved = current.model_copy(
                    update={
                        "enabled": value.enabled,
                        "config": value.config,
                        "version": current.version + 1,
                        "updated_at": now,
                    }
                )
            db.execute(
                """INSERT INTO builtin_plugins (slug, updated_at, data) VALUES (?, ?, ?)
                ON CONFLICT(slug) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    data = excluded.data""",
                (slug, now.isoformat(), saved.model_dump_json()),
            )
            return saved

    def list_mcp_event_subscriptions(
        self,
        *,
        server_id: UUID | None = None,
        status: McpEventSubscriptionStatus | None = None,
    ) -> list[McpEventSubscription]:
        clauses: list[str] = []
        params: list[str] = []
        if server_id is not None:
            clauses.append("server_id = ?")
            params.append(str(server_id))
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.connect() as db:
            rows = db.execute(
                f"SELECT data FROM mcp_event_subscriptions{where} ORDER BY updated_at",
                params,
            )
            return [McpEventSubscription.model_validate_json(row[0]) for row in rows]

    def get_mcp_event_subscription(self, subscription_id: UUID) -> McpEventSubscription:
        with self.connect() as db:
            row = db.execute(
                "SELECT data FROM mcp_event_subscriptions WHERE id = ?",
                (str(subscription_id),),
            ).fetchone()
            if not row:
                raise StorageError("MCP event subscription not found", 404)
            return McpEventSubscription.model_validate_json(row[0])

    def create_mcp_event_subscription(
        self, value: McpEventSubscriptionInput
    ) -> McpEventSubscription:
        with self.connect(write=True) as db:
            if not db.execute(
                "SELECT 1 FROM mcp_servers WHERE id = ?", (str(value.server_id),)
            ).fetchone():
                raise StorageError("MCP server not found", 404)
            row = db.execute(
                "SELECT data FROM mcp_event_subscriptions WHERE id = ?",
                (str(value.id),),
            ).fetchone()
            if row:
                return McpEventSubscription.model_validate_json(row[0])
            now = utc_now()
            sub = McpEventSubscription(
                **value.model_dump(),
                status="active",
                last_error=None,
                version=1,
                created_at=now,
                updated_at=now,
            )
            db.execute(
                """INSERT INTO mcp_event_subscriptions
                (id, server_id, event_name, status, updated_at, data)
                VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    str(sub.id),
                    str(sub.server_id),
                    sub.event_name,
                    sub.status,
                    now.isoformat(),
                    sub.model_dump_json(),
                ),
            )
            return sub

    def update_mcp_event_subscription(
        self, subscription_id: UUID, value: McpEventSubscriptionUpdate
    ) -> McpEventSubscription:
        with self.connect(write=True) as db:
            row = db.execute(
                "SELECT data FROM mcp_event_subscriptions WHERE id = ?",
                (str(subscription_id),),
            ).fetchone()
            if not row:
                raise StorageError("MCP event subscription not found", 404)
            current = McpEventSubscription.model_validate_json(row[0])
            if current.version != value.expected_version:
                raise StorageError(
                    "MCP event subscription changed; reload before saving", 409
                )
            now = utc_now()
            updates: dict[str, object] = {
                "version": current.version + 1,
                "updated_at": now,
            }
            if value.status is not None:
                updates["status"] = value.status
            if value.remote_subscription_id is not None:
                updates["remote_subscription_id"] = value.remote_subscription_id
            if value.expires_at is not None:
                updates["expires_at"] = value.expires_at
            if value.refresh_before is not None:
                updates["refresh_before"] = value.refresh_before
            if value.last_cursor is not None:
                updates["last_cursor"] = value.last_cursor
            if value.set_last_error:
                updates["last_error"] = value.last_error
            updated = current.model_copy(update=updates)
            db.execute(
                "UPDATE mcp_event_subscriptions SET status = ?, updated_at = ?, data = ? WHERE id = ?",
                (
                    updated.status,
                    now.isoformat(),
                    updated.model_dump_json(),
                    str(subscription_id),
                ),
            )
            return updated

    def delete_mcp_event_subscription(self, subscription_id: UUID) -> None:
        with self.connect(write=True) as db:
            cursor = db.execute(
                "DELETE FROM mcp_event_subscriptions WHERE id = ?",
                (str(subscription_id),),
            )
            if cursor.rowcount == 0:
                raise StorageError("MCP event subscription not found", 404)

    def upsert_plugin_watch(self, value: PluginWatchInput) -> PluginWatch:
        with self.connect(write=True) as db:
            row = db.execute(
                "SELECT data FROM plugin_watches WHERE id = ?", (str(value.id),)
            ).fetchone()
            if row:
                return PluginWatch.model_validate_json(row[0])
            now = utc_now()
            watch = PluginWatch(
                **value.model_dump(),
                status="watching",
                last_event_id=None,
                cursor=None,
                version=1,
                created_at=now,
                updated_at=now,
            )
            db.execute(
                "INSERT INTO plugin_watches (id, server_id, status, updated_at, data) VALUES (?, ?, ?, ?, ?)",
                (
                    str(watch.id),
                    str(watch.server_id),
                    watch.status,
                    now.isoformat(),
                    watch.model_dump_json(),
                ),
            )
            return watch

    def list_plugin_watches(
        self,
        *,
        status: PluginWatchStatus | None = None,
        server_id: UUID | None = None,
        mode: PluginWatchMode | None = None,
        subscription_id: UUID | None = None,
    ) -> list[PluginWatch]:
        clauses: list[str] = []
        params: list[str] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if server_id is not None:
            clauses.append("server_id = ?")
            params.append(str(server_id))
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.connect() as db:
            rows = db.execute(
                f"SELECT data FROM plugin_watches{where} ORDER BY updated_at",
                params,
            )
            watches = [PluginWatch.model_validate_json(row[0]) for row in rows]
        if mode is not None:
            watches = [w for w in watches if w.mode == mode]
        if subscription_id is not None:
            watches = [w for w in watches if w.subscription_id == subscription_id]
        return watches

    def update_plugin_watch(
        self, watch_id: UUID, value: PluginWatchUpdate
    ) -> PluginWatch:
        with self.connect(write=True) as db:
            row = db.execute(
                "SELECT data FROM plugin_watches WHERE id = ?", (str(watch_id),)
            ).fetchone()
            if not row:
                raise StorageError("Plugin watch not found", 404)
            current = PluginWatch.model_validate_json(row[0])
            if current.version != value.expected_version:
                raise StorageError("Plugin watch changed; reload before saving", 409)
            now = utc_now()
            updated = current.model_copy(
                update={
                    "status": value.status,
                    "last_event_id": value.last_event_id
                    if value.last_event_id is not None
                    else current.last_event_id,
                    "cursor": value.cursor
                    if value.cursor is not None
                    else current.cursor,
                    "metadata": value.metadata
                    if value.metadata is not None
                    else current.metadata,
                    "version": current.version + 1,
                    "updated_at": now,
                }
            )
            db.execute(
                "UPDATE plugin_watches SET status = ?, updated_at = ?, data = ? WHERE id = ?",
                (
                    updated.status,
                    now.isoformat(),
                    updated.model_dump_json(),
                    str(watch_id),
                ),
            )
            return updated

    # ---- Group Chat durable storage ----

    @staticmethod
    def _migrate_delivery_uniqueness(db: sqlite3.Connection) -> None:
        """One subscription now receives deliveries from several rooms whose seqs overlap."""
        row = db.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'group_chat_webhook_deliveries'"
        ).fetchone()
        if not row or "UNIQUE(subscription_id, seq)" not in row[0]:
            return
        db.execute(
            row[0]
            .replace(
                "group_chat_webhook_deliveries", "group_chat_webhook_deliveries_next", 1
            )
            .replace(
                "UNIQUE(subscription_id, seq)", "UNIQUE(subscription_id, room_id, seq)"
            )
        )
        db.execute(
            "INSERT INTO group_chat_webhook_deliveries_next SELECT * FROM group_chat_webhook_deliveries"
        )
        db.execute("DROP TABLE group_chat_webhook_deliveries")
        db.execute(
            "ALTER TABLE group_chat_webhook_deliveries_next RENAME TO group_chat_webhook_deliveries"
        )
        db.execute(
            "CREATE INDEX IF NOT EXISTS group_chat_deliveries_pending "
            "ON group_chat_webhook_deliveries(status, next_attempt_at)"
        )

    @classmethod
    def _room_participant(
        cls, db: sqlite3.Connection, room: GroupChatRoom, participant_id: UUID
    ) -> GroupChatParticipant:
        """Group rooms hold their own participants; a direct room holds its one external agent."""
        if room.kind != "direct":
            return cls._group_chat_participant(db, room.id, participant_id)
        if participant_id != room.direct_participant_id:
            raise StorageError("Group chat participant not found", 404)
        row = db.execute(
            "SELECT data FROM group_chat_participants WHERE id = ?",
            (str(participant_id),),
        ).fetchone()
        if not row:
            raise StorageError("Group chat participant not found", 404)
        return GroupChatParticipant.model_validate_json(row[0])

    @staticmethod
    def _group_chat_room(db: sqlite3.Connection, room_id: UUID) -> GroupChatRoom:
        row = db.execute(
            "SELECT data FROM group_chat_rooms WHERE id = ?", (str(room_id),)
        ).fetchone()
        if not row:
            raise StorageError("Group chat room not found", 404)
        return GroupChatRoom.model_validate_json(row[0])

    @staticmethod
    def _save_group_chat_room(db: sqlite3.Connection, room: GroupChatRoom) -> None:
        db.execute(
            """INSERT INTO group_chat_rooms (id, updated_at, data) VALUES (?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET updated_at=excluded.updated_at, data=excluded.data""",
            (str(room.id), room.updated_at.isoformat(), room.model_dump_json()),
        )

    @staticmethod
    def _group_chat_participant(
        db: sqlite3.Connection, room_id: UUID, participant_id: UUID
    ) -> GroupChatParticipant:
        row = db.execute(
            "SELECT data FROM group_chat_participants WHERE room_id = ? AND id = ?",
            (str(room_id), str(participant_id)),
        ).fetchone()
        if not row:
            raise StorageError("Group chat participant not found", 404)
        return GroupChatParticipant.model_validate_json(row[0])

    @staticmethod
    def _derive_group_chat_handle(
        db: sqlite3.Connection,
        room_id: UUID,
        display_name: str,
        exclude_id: UUID | None = None,
    ) -> str:
        raw = re.sub(r"[^a-z0-9_-]+", "-", display_name.strip().lower()).strip("-_")
        if not raw or not re.match(r"^[a-z0-9]", raw):
            raw = "agent"
        base = raw[:40]
        candidate = base
        suffix = 2
        while True:
            if exclude_id is None:
                taken = db.execute(
                    "SELECT 1 FROM group_chat_participants WHERE room_id = ? AND handle = ?",
                    (str(room_id), candidate),
                ).fetchone()
            else:
                taken = db.execute(
                    "SELECT 1 FROM group_chat_participants WHERE room_id = ? AND handle = ? AND id != ?",
                    (str(room_id), candidate, str(exclude_id)),
                ).fetchone()
            if not taken:
                return candidate
            candidate = f"{base[: 47 - len(str(suffix))]}-{suffix}"
            suffix += 1

    @staticmethod
    def _revoke_participant_subscriptions(
        db: sqlite3.Connection, participant_id: UUID, reason: str, now: datetime
    ) -> None:
        rows = db.execute(
            "SELECT data FROM group_chat_event_subscriptions WHERE participant_id = ? AND status = 'active'",
            (str(participant_id),),
        ).fetchall()
        for row in rows:
            sub = GroupChatEventSubscription.model_validate_json(row[0])
            revoked = sub.model_copy(
                update={
                    "status": "revoked",
                    "last_error": reason,
                    "version": sub.version + 1,
                    "updated_at": now,
                }
            )
            db.execute(
                "UPDATE group_chat_event_subscriptions SET status = ?, updated_at = ?, data = ? WHERE id = ?",
                (
                    revoked.status,
                    now.isoformat(),
                    revoked.model_dump_json(),
                    str(revoked.id),
                ),
            )
        pending_rows = db.execute(
            "SELECT data FROM group_chat_webhook_deliveries WHERE participant_id = ? AND status = 'pending'",
            (str(participant_id),),
        ).fetchall()
        for row in pending_rows:
            delivery = GroupChatWebhookDelivery.model_validate_json(row[0])
            dropped = delivery.model_copy(
                update={
                    "status": "dropped",
                    "last_error": reason,
                    "version": delivery.version + 1,
                    "updated_at": now,
                }
            )
            db.execute(
                "UPDATE group_chat_webhook_deliveries SET status = ?, updated_at = ?, data = ? WHERE id = ?",
                (
                    dropped.status,
                    now.isoformat(),
                    dropped.model_dump_json(),
                    str(dropped.id),
                ),
            )

    def get_or_create_default_group_chat_room(self) -> GroupChatRoom:
        with self.connect(write=True) as db:
            row = db.execute(
                "SELECT data FROM group_chat_rooms WHERE id = ?",
                (str(DEFAULT_GROUP_CHAT_ROOM_ID),),
            ).fetchone()
            if row:
                return GroupChatRoom.model_validate_json(row[0])
            now = utc_now()
            room = GroupChatRoom(
                id=DEFAULT_GROUP_CHAT_ROOM_ID,
                title="Group Chat",
                consecutive_agent_turns=0,
                version=1,
                created_at=now,
                updated_at=now,
            )
            self._save_group_chat_room(db, room)
            return room

    def get_or_create_direct_group_chat_room(
        self, participant_id: UUID
    ) -> GroupChatRoom:
        with self.connect(write=True) as db:
            row = db.execute(
                "SELECT data FROM group_chat_participants WHERE id = ?",
                (str(participant_id),),
            ).fetchone()
            if not row:
                raise StorageError("Group chat participant not found", 404)
            participant = GroupChatParticipant.model_validate_json(row[0])
            if participant.kind != "external_agent":
                raise StorageError("Only external agents have direct chats", 409)
            room_id = uuid5(participant_id, "kadan-direct-room")
            existing = db.execute(
                "SELECT data FROM group_chat_rooms WHERE id = ?", (str(room_id),)
            ).fetchone()
            if existing:
                return GroupChatRoom.model_validate_json(existing[0])
            if participant.revoked_at is not None:
                raise StorageError("This agent's access has been revoked", 409)
            now = utc_now()
            room = GroupChatRoom(
                id=room_id,
                title=participant.display_name,
                kind="direct",
                direct_participant_id=participant_id,
                version=1,
                created_at=now,
                updated_at=now,
            )
            self._save_group_chat_room(db, room)
            return room

    def list_direct_group_chat_rooms(self) -> list[GroupChatDirectRoomSummary]:
        with self.connect() as db:
            rows = db.execute(
                """SELECT r.data, MAX(m.seq), MAX(m.created_at) FROM group_chat_rooms r
                LEFT JOIN group_chat_messages m ON m.room_id = r.id
                WHERE json_extract(r.data, '$.kind') = 'direct'
                GROUP BY r.id"""
            ).fetchall()
            return [
                GroupChatDirectRoomSummary(
                    room=GroupChatRoom.model_validate_json(data),
                    latest_seq=latest or 0,
                    last_message_at=last_at,
                )
                for data, latest, last_at in rows
            ]

    def get_group_chat_room(self, room_id: UUID) -> GroupChatRoom:
        with self.connect() as db:
            return self._group_chat_room(db, room_id)

    def update_group_chat_room(
        self, room_id: UUID, value: GroupChatRoomUpdate
    ) -> GroupChatRoom:
        with self.connect(write=True) as db:
            current = self._group_chat_room(db, room_id)
            if current.version != value.expected_version:
                raise StorageError("Group chat room changed; reload before saving", 409)
            now = utc_now()
            updated = current.model_copy(
                update={
                    "title": value.title if value.title is not None else current.title,
                    "max_consecutive_agent_turns": (
                        value.max_consecutive_agent_turns
                        if value.max_consecutive_agent_turns is not None
                        else current.max_consecutive_agent_turns
                    ),
                    "version": current.version + 1,
                    "updated_at": now,
                }
            )
            self._save_group_chat_room(db, updated)
            return updated

    def list_group_chat_participants(self, room_id: UUID) -> list[GroupChatParticipant]:
        with self.connect() as db:
            self._group_chat_room(db, room_id)
            rows = db.execute(
                "SELECT data FROM group_chat_participants WHERE room_id = ? "
                "ORDER BY CASE kind WHEN 'kadan_agent' THEN 0 ELSE 1 END, handle",
                (str(room_id),),
            ).fetchall()
            return [GroupChatParticipant.model_validate_json(row[0]) for row in rows]

    def create_group_chat_participant(
        self, room_id: UUID, value: GroupChatParticipantInput
    ) -> GroupChatParticipant:
        with self.connect(write=True) as db:
            self._group_chat_room(db, room_id)
            now = utc_now()
            target_machine_id = value.machine_id
            effective_enabled = value.enabled
            if value.kind == "kadan_agent":
                host_agent = (
                    self._find_host_network_agent_tx(db)
                    if value.agent_key in (None, "kadan")
                    else None
                )
                if target_machine_id is None and host_agent is not None:
                    target_machine_id = host_agent.machine_id
                    effective_enabled = host_agent.agent_enabled
                is_host_target = (
                    host_agent is not None
                    and target_machine_id == host_agent.machine_id
                ) or (
                    host_agent is None
                    and target_machine_id is not None
                    and value.agent_key in (None, "kadan")
                    and not self._is_remote_network_agent_tx(db, target_machine_id)
                )
                existing_rows = db.execute(
                    "SELECT data FROM group_chat_participants WHERE room_id = ? AND kind = 'kadan_agent'",
                    (str(room_id),),
                ).fetchall()
                kadan_participants = [
                    GroupChatParticipant.model_validate_json(row[0])
                    for row in existing_rows
                ]
                matched: GroupChatParticipant | None = None
                if target_machine_id is not None:
                    for existing in kadan_participants:
                        if (
                            existing.revoked_at is None
                            and existing.machine_id == target_machine_id
                        ):
                            matched = existing
                            break
                if matched is None and (target_machine_id is None or is_host_target):
                    for existing in kadan_participants:
                        if (
                            existing.revoked_at is None
                            and existing.machine_id is None
                            and existing.agent_key == value.agent_key
                        ):
                            matched = existing
                            break
                if matched is not None:
                    next_machine_id = matched.machine_id or target_machine_id
                    if (
                        matched.machine_id != next_machine_id
                        or matched.display_name != value.display_name
                        or matched.enabled != effective_enabled
                        or (
                            value.description
                            and matched.description != value.description
                        )
                    ):
                        updated = matched.model_copy(
                            update={
                                "machine_id": next_machine_id,
                                "display_name": value.display_name,
                                "description": value.description or matched.description,
                                "enabled": effective_enabled,
                                "version": matched.version + 1,
                                "updated_at": now,
                            }
                        )
                        db.execute(
                            "UPDATE group_chat_participants SET updated_at = ?, data = ? WHERE id = ?",
                            (
                                now.isoformat(),
                                updated.model_dump_json(),
                                str(updated.id),
                            ),
                        )
                        matched = updated
                    if target_machine_id is not None:
                        self._reconcile_duplicate_kadan_participants_tx(
                            db,
                            room_id,
                            canonical_id=matched.id,
                            machine_id=target_machine_id,
                            is_host=is_host_target,
                            agent_key=matched.agent_key or value.agent_key,
                            now=now,
                        )
                    return matched

            if (
                value.token_hash is not None
                and db.execute(
                    "SELECT 1 FROM group_chat_participants WHERE token_hash = ?",
                    (value.token_hash,),
                ).fetchone()
            ):
                raise StorageError("This participant token is already in use", 409)

            handle = value.handle
            if handle is not None:
                if db.execute(
                    "SELECT 1 FROM group_chat_participants WHERE room_id = ? AND handle = ?",
                    (str(room_id), handle),
                ).fetchone():
                    raise StorageError(
                        f"A participant with handle '@{handle}' already exists", 409
                    )
            else:
                handle = self._derive_group_chat_handle(db, room_id, value.display_name)

            participant = GroupChatParticipant(
                id=value.id or uuid4(),
                room_id=room_id,
                handle=handle,
                display_name=value.display_name,
                kind=value.kind,
                agent_key=value.agent_key,
                machine_id=target_machine_id,
                description=value.description,
                enabled=effective_enabled,
                revoked_at=None,
                last_seen_at=None,
                cursor_seq=0,
                version=1,
                created_at=now,
                updated_at=now,
            )
            db.execute(
                """INSERT INTO group_chat_participants
                (id, room_id, handle, kind, token_hash, updated_at, data)
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    str(participant.id),
                    str(room_id),
                    participant.handle,
                    participant.kind,
                    value.token_hash,
                    now.isoformat(),
                    participant.model_dump_json(),
                ),
            )
            return participant

    def update_group_chat_participant(
        self,
        room_id: UUID,
        participant_id: UUID,
        value: GroupChatParticipantUpdate,
    ) -> GroupChatParticipant:
        with self.connect(write=True) as db:
            self._group_chat_room(db, room_id)
            current = self._group_chat_participant(db, room_id, participant_id)
            if current.version != value.expected_version:
                raise StorageError("Participant changed; reload before saving", 409)
            if current.revoked_at is not None:
                raise StorageError("Revoked participants cannot be modified", 409)
            if value.revoke and current.kind == "kadan_agent":
                raise StorageError("Kadan's built-in agent cannot be revoked", 409)
            if value.token_hash is not None and current.kind != "external_agent":
                raise StorageError("Only external agents use bearer tokens", 409)

            now = utc_now()
            next_handle = current.handle
            if value.handle is not None and value.handle != current.handle:
                if db.execute(
                    "SELECT 1 FROM group_chat_participants WHERE room_id = ? AND handle = ? AND id != ?",
                    (str(room_id), value.handle, str(participant_id)),
                ).fetchone():
                    raise StorageError(
                        f"A participant with handle '@{value.handle}' already exists",
                        409,
                    )
                next_handle = value.handle

            if (
                value.token_hash is not None
                and db.execute(
                    "SELECT 1 FROM group_chat_participants WHERE token_hash = ? AND id != ?",
                    (value.token_hash, str(participant_id)),
                ).fetchone()
            ):
                raise StorageError("This participant token is already in use", 409)

            next_enabled = (
                False
                if value.revoke
                else (value.enabled if value.enabled is not None else current.enabled)
            )
            next_revoked_at = now if value.revoke else current.revoked_at
            next_pet = (
                None
                if value.clear_pet
                else (
                    self._ready_pet_ref(db, value.pet)
                    if value.pet is not None
                    else current.pet
                )
            )
            updated = current.model_copy(
                update={
                    "pet": next_pet,
                    "display_name": (
                        value.display_name
                        if value.display_name is not None
                        else current.display_name
                    ),
                    "handle": next_handle,
                    "description": (
                        value.description
                        if value.description is not None
                        else current.description
                    ),
                    "enabled": next_enabled,
                    "revoked_at": next_revoked_at,
                    "version": current.version + 1,
                    "updated_at": now,
                }
            )
            if value.revoke:
                db.execute(
                    "UPDATE group_chat_participants SET handle = ?, token_hash = NULL, updated_at = ?, data = ? WHERE id = ?",
                    (
                        updated.handle,
                        now.isoformat(),
                        updated.model_dump_json(),
                        str(participant_id),
                    ),
                )
                self._revoke_participant_subscriptions(
                    db, participant_id, "Participant was revoked", now
                )
                self._revoke_participant_oauth_tokens(db, participant_id, now)
                self._delete_participant_oauth_codes(db, participant_id)
            elif value.token_hash is not None:
                db.execute(
                    "UPDATE group_chat_participants SET handle = ?, token_hash = ?, updated_at = ?, data = ? WHERE id = ?",
                    (
                        updated.handle,
                        value.token_hash,
                        now.isoformat(),
                        updated.model_dump_json(),
                        str(participant_id),
                    ),
                )
                self._revoke_participant_oauth_tokens(db, participant_id, now)
                self._delete_participant_oauth_codes(db, participant_id)
            else:
                db.execute(
                    "UPDATE group_chat_participants SET handle = ?, updated_at = ?, data = ? WHERE id = ?",
                    (
                        updated.handle,
                        now.isoformat(),
                        updated.model_dump_json(),
                        str(participant_id),
                    ),
                )
            if not value.revoke and current.enabled and not updated.enabled:
                self._revoke_participant_subscriptions(
                    db, participant_id, "Participant was paused", now
                )
                self._delete_participant_oauth_codes(db, participant_id)
            return updated

    def touch_group_chat_participant(
        self,
        room_id: UUID,
        participant_id: UUID,
        value: GroupChatParticipantTouch,
    ) -> GroupChatParticipant:
        with self.connect(write=True) as db:
            self._group_chat_room(db, room_id)
            current = self._group_chat_participant(db, room_id, participant_id)
            updates: dict[str, object] = {}
            if value.last_seen_at is not None:
                updates["last_seen_at"] = value.last_seen_at
            if value.cursor_seq is not None and value.cursor_seq > current.cursor_seq:
                updates["cursor_seq"] = value.cursor_seq
            if not updates:
                return current
            updated = current.model_copy(update=updates)
            db.execute(
                "UPDATE group_chat_participants SET data = ? WHERE id = ?",
                (updated.model_dump_json(), str(participant_id)),
            )
            return updated

    def authenticate_group_chat_token(self, token_hash: str) -> GroupChatParticipant:
        with self.connect(write=True) as db:
            now = utc_now()
            participant: GroupChatParticipant | None = None
            row = db.execute(
                "SELECT token_hash, data FROM group_chat_participants WHERE token_hash = ?",
                (token_hash,),
            ).fetchone()
            if row and row[0] and hmac.compare_digest(str(row[0]), token_hash):
                participant = GroupChatParticipant.model_validate_json(row[1])
            else:
                token_row = db.execute(
                    "SELECT access_token_hash, data, revoked_at FROM group_chat_oauth_tokens WHERE access_token_hash = ?",
                    (token_hash,),
                ).fetchone()
                if (
                    token_row
                    and token_row[0]
                    and hmac.compare_digest(str(token_row[0]), token_hash)
                ):
                    token_rec = GroupChatOAuthToken.model_validate_json(token_row[1])
                    if token_row[2] is not None or token_rec.revoked_at is not None:
                        raise StorageError(
                            "This OAuth access token has been revoked",
                            401,
                            code="token_revoked",
                        )
                    if token_rec.access_expires_at <= now:
                        raise StorageError(
                            "This OAuth access token has expired",
                            401,
                            code="token_expired",
                        )
                    part_row = db.execute(
                        "SELECT data FROM group_chat_participants WHERE id = ?",
                        (str(token_rec.participant_id),),
                    ).fetchone()
                    if part_row:
                        participant = GroupChatParticipant.model_validate_json(
                            part_row[0]
                        )
            if participant is None:
                raise StorageError(
                    "Invalid group chat bearer token", 401, code="invalid_token"
                )
            if participant.revoked_at is not None:
                raise StorageError(
                    "This agent's access has been revoked",
                    403,
                    code="participant_revoked",
                )
            if not participant.enabled:
                raise StorageError(
                    "This agent is currently paused", 403, code="participant_paused"
                )
            updated = participant.model_copy(update={"last_seen_at": now})
            db.execute(
                "UPDATE group_chat_participants SET data = ? WHERE id = ?",
                (updated.model_dump_json(), str(participant.id)),
            )
            return updated

    def list_group_chat_messages(
        self,
        room_id: UUID,
        *,
        after_seq: int | None = None,
        before_seq: int | None = None,
        limit: int = 50,
    ) -> GroupChatMessagesPage:
        with self.connect() as db:
            room = self._group_chat_room(db, room_id)
            latest_row = db.execute(
                "SELECT COALESCE(MAX(seq), 0) FROM group_chat_messages WHERE room_id = ?",
                (str(room_id),),
            ).fetchone()
            latest_seq = int(latest_row[0]) if latest_row else 0
            fetch_limit = limit + 1
            if after_seq is not None and before_seq is not None:
                rows = db.execute(
                    "SELECT data FROM group_chat_messages WHERE room_id = ? AND seq > ? AND seq < ? ORDER BY seq ASC LIMIT ?",
                    (str(room_id), after_seq, before_seq, fetch_limit),
                ).fetchall()
                has_more = len(rows) > limit
                messages = [
                    GroupChatMessage.model_validate_json(row[0]) for row in rows[:limit]
                ]
            elif after_seq is not None:
                rows = db.execute(
                    "SELECT data FROM group_chat_messages WHERE room_id = ? AND seq > ? ORDER BY seq ASC LIMIT ?",
                    (str(room_id), after_seq, fetch_limit),
                ).fetchall()
                has_more = len(rows) > limit
                messages = [
                    GroupChatMessage.model_validate_json(row[0]) for row in rows[:limit]
                ]
            elif before_seq is not None:
                rows = db.execute(
                    "SELECT data FROM group_chat_messages WHERE room_id = ? AND seq < ? ORDER BY seq DESC LIMIT ?",
                    (str(room_id), before_seq, fetch_limit),
                ).fetchall()
                has_more = len(rows) > limit
                messages = [
                    GroupChatMessage.model_validate_json(row[0])
                    for row in reversed(rows[:limit])
                ]
            else:
                rows = db.execute(
                    "SELECT data FROM group_chat_messages WHERE room_id = ? ORDER BY seq DESC LIMIT ?",
                    (str(room_id), fetch_limit),
                ).fetchall()
                has_more = len(rows) > limit
                messages = [
                    GroupChatMessage.model_validate_json(row[0])
                    for row in reversed(rows[:limit])
                ]
            return GroupChatMessagesPage(
                room=room,
                messages=messages,
                latest_seq=latest_seq,
                has_more=has_more,
            )

    def create_group_chat_message(
        self, room_id: UUID, value: GroupChatMessageInput
    ) -> GroupChatMessageWriteResult:
        with self.connect(write=True) as db:
            room = self._group_chat_room(db, room_id)
            sender_scope = (
                "user" if value.sender_kind == "user" else str(value.participant_id)
            )
            if value.client_request_id is not None:
                existing_row = db.execute(
                    "SELECT data FROM group_chat_messages WHERE room_id = ? AND sender_scope = ? AND client_request_id = ?",
                    (str(room_id), sender_scope, value.client_request_id),
                ).fetchone()
                if existing_row is not None:
                    existing = GroupChatMessage.model_validate_json(existing_row[0])
                    if (
                        existing.content != value.content
                        or existing.reply_to_message_id != value.reply_to_message_id
                        or existing.sender_kind != value.sender_kind
                        or existing.participant_id != value.participant_id
                    ):
                        raise StorageError(
                            "This client_request_id was already used for a different message",
                            409,
                            code="idempotency_conflict",
                        )
                    return GroupChatMessageWriteResult(
                        message=existing,
                        room=room,
                        effective_handoff_to_participant_ids=list(
                            existing.handoff_to_participant_ids
                        ),
                        turn_cap_reached=room.consecutive_agent_turns
                        >= room.max_consecutive_agent_turns,
                        handoff_suppressed=existing.handoff_suppressed,
                        idempotent_replay=True,
                        enqueued_delivery_ids=[],
                    )

            sender_participant: GroupChatParticipant | None = None
            if value.sender_kind != "user":
                assert value.participant_id is not None
                sender_participant = self._room_participant(
                    db, room, value.participant_id
                )
                if sender_participant.kind != value.sender_kind:
                    raise StorageError(
                        "Sender kind does not match participant record", 409
                    )
                if sender_participant.revoked_at is not None:
                    raise StorageError(
                        "This agent's access has been revoked",
                        403,
                        code="participant_revoked",
                    )
                if not sender_participant.enabled:
                    raise StorageError(
                        "This agent is currently paused",
                        403,
                        code="participant_paused",
                    )
                if room.consecutive_agent_turns >= room.max_consecutive_agent_turns:
                    raise StorageError(
                        "Agents reached the consecutive turn limit. Waiting for the user to send a message.",
                        409,
                        code="agent_turn_cap_reached",
                    )

            if (
                value.reply_to_message_id is not None
                and not db.execute(
                    "SELECT 1 FROM group_chat_messages WHERE room_id = ? AND id = ?",
                    (str(room_id), str(value.reply_to_message_id)),
                ).fetchone()
            ):
                raise StorageError("Reply target message was not found", 404)

            requested_handoff = list(dict.fromkeys(value.handoff_to_participant_ids))
            if (
                value.participant_id is not None
                and value.participant_id in requested_handoff
            ):
                raise StorageError(
                    "An agent cannot hand off a turn to itself",
                    422,
                    code="self_handoff_not_allowed",
                )
            targets_by_id: dict[UUID, GroupChatParticipant] = {}
            for target_id in requested_handoff:
                target = self._room_participant(db, room, target_id)
                targets_by_id[target_id] = target
                if target.revoked_at is not None or not target.enabled:
                    raise StorageError(
                        f"Participant '@{target.handle}' is not active",
                        409,
                        code="participant_inactive",
                    )

            new_turns = (
                0 if value.sender_kind == "user" else room.consecutive_agent_turns + 1
            )
            turn_cap_reached = new_turns >= room.max_consecutive_agent_turns
            if turn_cap_reached:
                effective_handoff: list[UUID] = []
                handoff_suppressed = bool(requested_handoff)
            else:
                effective_handoff = requested_handoff
                handoff_suppressed = False

            next_seq_row = db.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM group_chat_messages WHERE room_id = ?",
                (str(room_id),),
            ).fetchone()
            seq = int(next_seq_row[0])
            now = utc_now()
            message = GroupChatMessage(
                id=value.id or uuid4(),
                room_id=room_id,
                seq=seq,
                sender_kind=value.sender_kind,
                participant_id=value.participant_id,
                sender_name=value.sender_name,
                content=value.content,
                handoff_to_participant_ids=effective_handoff,
                handoff_suppressed=handoff_suppressed,
                reply_to_message_id=value.reply_to_message_id,
                client_request_id=value.client_request_id,
                created_at=now,
            )
            db.execute(
                """INSERT INTO group_chat_messages
                (id, room_id, seq, sender_scope, client_request_id, created_at, data)
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    str(message.id),
                    str(room_id),
                    seq,
                    sender_scope,
                    value.client_request_id,
                    now.isoformat(),
                    message.model_dump_json(),
                ),
            )
            updated_room = room.model_copy(
                update={
                    "consecutive_agent_turns": new_turns,
                    "version": room.version + 1,
                    "updated_at": now,
                }
            )
            self._save_group_chat_room(db, updated_room)

            if sender_participant is not None:
                touched = sender_participant.model_copy(update={"last_seen_at": now})
                db.execute(
                    "UPDATE group_chat_participants SET data = ? WHERE id = ?",
                    (touched.model_dump_json(), str(sender_participant.id)),
                )

            enqueued_delivery_ids: list[UUID] = []
            if effective_handoff:
                recent_rows = db.execute(
                    "SELECT data FROM group_chat_messages WHERE room_id = ? AND seq <= ? ORDER BY seq DESC LIMIT 10",
                    (str(room_id), seq),
                ).fetchall()
                recent_messages = [
                    GroupChatMessage.model_validate_json(row[0])
                    for row in reversed(recent_rows)
                ]
                recent_context = [
                    {
                        "seq": item.seq,
                        "id": str(item.id),
                        "sender_kind": item.sender_kind,
                        "sender_name": item.sender_name,
                        "content": item.content[:2000],
                        "created_at": item.created_at.isoformat(),
                    }
                    for item in recent_messages
                ]
                for target_id in effective_handoff:
                    # Subscriptions live in the agent's home room and also cover its direct room.
                    home_room_id = targets_by_id[target_id].room_id
                    sub_rows = db.execute(
                        "SELECT data FROM group_chat_event_subscriptions "
                        "WHERE room_id = ? AND participant_id = ? AND event_name = 'group_chat.turn_requested' AND status = 'active'",
                        (str(home_room_id), str(target_id)),
                    ).fetchall()
                    for sub_row in sub_rows:
                        sub = GroupChatEventSubscription.model_validate_json(sub_row[0])
                        if sub.expires_at <= now:
                            continue
                        room_filter = sub.filters.get("room_id")
                        if room_filter is not None and str(room_filter) not in {
                            str(room_id),
                            str(home_room_id),
                        }:
                            continue
                        event_id = uuid5(sub.id, f"group-chat:{room_id}:{seq}")
                        delivery = GroupChatWebhookDelivery(
                            id=event_id,
                            subscription_id=sub.id,
                            room_id=room_id,
                            participant_id=target_id,
                            seq=seq,
                            message_id=message.id,
                            payload={
                                "room_id": str(room_id),
                                "room_title": updated_room.title,
                                "room_kind": updated_room.kind,
                                "seq": seq,
                                "message": {
                                    "id": str(message.id),
                                    "seq": seq,
                                    "sender_kind": message.sender_kind,
                                    "participant_id": (
                                        str(message.participant_id)
                                        if message.participant_id
                                        else None
                                    ),
                                    "sender_name": message.sender_name,
                                    "content": message.content[:8000],
                                    "handoff_to_participant_ids": [
                                        str(pid) for pid in effective_handoff
                                    ],
                                    "reply_to_message_id": (
                                        str(message.reply_to_message_id)
                                        if message.reply_to_message_id
                                        else None
                                    ),
                                    "created_at": message.created_at.isoformat(),
                                },
                                "recent_messages": recent_context,
                                "consecutive_agent_turns": updated_room.consecutive_agent_turns,
                                "max_consecutive_agent_turns": updated_room.max_consecutive_agent_turns,
                                "turn_cap_reached": turn_cap_reached,
                            },
                            attempts=0,
                            next_attempt_at=now,
                            status="pending",
                            last_error=None,
                            version=1,
                            created_at=now,
                            updated_at=now,
                        )
                        if self._enqueue_group_chat_webhook(db, delivery):
                            enqueued_delivery_ids.append(delivery.id)

            return GroupChatMessageWriteResult(
                message=message,
                room=updated_room,
                effective_handoff_to_participant_ids=effective_handoff,
                turn_cap_reached=turn_cap_reached,
                handoff_suppressed=handoff_suppressed,
                idempotent_replay=False,
                enqueued_delivery_ids=enqueued_delivery_ids,
            )

    def list_group_chat_subscriptions(
        self,
        room_id: UUID,
        *,
        participant_id: UUID | None = None,
        status: GroupChatSubscriptionStatus | None = None,
    ) -> list[GroupChatEventSubscription]:
        with self.connect() as db:
            self._group_chat_room(db, room_id)
            clauses = ["room_id = ?"]
            params: list[object] = [str(room_id)]
            if participant_id is not None:
                clauses.append("participant_id = ?")
                params.append(str(participant_id))
            if status is not None:
                clauses.append("status = ?")
                params.append(status)
            rows = db.execute(
                f"SELECT data FROM group_chat_event_subscriptions WHERE {' AND '.join(clauses)} ORDER BY updated_at DESC",
                tuple(params),
            ).fetchall()
            return [
                GroupChatEventSubscription.model_validate_json(row[0]) for row in rows
            ]

    def get_group_chat_subscription(
        self, subscription_id: UUID
    ) -> GroupChatEventSubscription:
        with self.connect() as db:
            row = db.execute(
                "SELECT data FROM group_chat_event_subscriptions WHERE id = ?",
                (str(subscription_id),),
            ).fetchone()
            if not row:
                raise StorageError("Group chat event subscription not found", 404)
            return GroupChatEventSubscription.model_validate_json(row[0])

    def create_group_chat_subscription(
        self, room_id: UUID, value: GroupChatEventSubscriptionInput
    ) -> GroupChatEventSubscription:
        with self.connect(write=True) as db:
            self._group_chat_room(db, room_id)
            participant = self._group_chat_participant(
                db, room_id, value.participant_id
            )
            if participant.kind != "external_agent":
                raise StorageError(
                    "Only external agents can register webhook event subscriptions", 409
                )
            if participant.revoked_at is not None or not participant.enabled:
                raise StorageError(
                    "Paused or revoked participants cannot subscribe to events", 403
                )
            now = utc_now()
            existing_row = db.execute(
                "SELECT data FROM group_chat_event_subscriptions "
                "WHERE room_id = ? AND participant_id = ? AND event_name = ? "
                "ORDER BY updated_at DESC LIMIT 1",
                (str(room_id), str(value.participant_id), value.event_name),
            ).fetchone()
            if existing_row is not None:
                existing = GroupChatEventSubscription.model_validate_json(
                    existing_row[0]
                )
                renewed = existing.model_copy(
                    update={
                        "filters": value.filters,
                        "callback_url": value.callback_url,
                        "signing_secret": value.signing_secret,
                        "status": "active",
                        "expires_at": value.expires_at,
                        "last_error": None,
                        "version": existing.version + 1,
                        "updated_at": now,
                    }
                )
                db.execute(
                    "UPDATE group_chat_event_subscriptions "
                    "SET status = ?, expires_at = ?, updated_at = ?, data = ? WHERE id = ?",
                    (
                        renewed.status,
                        renewed.expires_at.isoformat(),
                        now.isoformat(),
                        renewed.model_dump_json(),
                        str(renewed.id),
                    ),
                )
                return renewed

            sub = GroupChatEventSubscription(
                id=value.id or uuid4(),
                room_id=room_id,
                participant_id=value.participant_id,
                event_name=value.event_name,
                filters=value.filters,
                callback_url=value.callback_url,
                signing_secret=value.signing_secret,
                status="active",
                expires_at=value.expires_at,
                last_delivered_seq=0,
                last_error=None,
                version=1,
                created_at=now,
                updated_at=now,
            )
            db.execute(
                """INSERT INTO group_chat_event_subscriptions
                (id, room_id, participant_id, event_name, status, expires_at, updated_at, data)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    str(sub.id),
                    str(room_id),
                    str(sub.participant_id),
                    sub.event_name,
                    sub.status,
                    sub.expires_at.isoformat(),
                    now.isoformat(),
                    sub.model_dump_json(),
                ),
            )
            return sub

    def update_group_chat_subscription(
        self, subscription_id: UUID, value: GroupChatEventSubscriptionUpdate
    ) -> GroupChatEventSubscription:
        with self.connect(write=True) as db:
            row = db.execute(
                "SELECT data FROM group_chat_event_subscriptions WHERE id = ?",
                (str(subscription_id),),
            ).fetchone()
            if not row:
                raise StorageError("Group chat event subscription not found", 404)
            current = GroupChatEventSubscription.model_validate_json(row[0])
            if current.version != value.expected_version:
                raise StorageError(
                    "Group chat event subscription changed; reload before saving", 409
                )
            now = utc_now()
            updates: dict[str, object] = {
                "version": current.version + 1,
                "updated_at": now,
            }
            if value.status is not None:
                updates["status"] = value.status
            if value.expires_at is not None:
                updates["expires_at"] = value.expires_at
            if value.last_delivered_seq is not None:
                updates["last_delivered_seq"] = max(
                    current.last_delivered_seq, value.last_delivered_seq
                )
            if "last_error" in value.model_fields_set:
                updates["last_error"] = value.last_error
            updated = current.model_copy(update=updates)
            db.execute(
                "UPDATE group_chat_event_subscriptions SET status = ?, expires_at = ?, updated_at = ?, data = ? WHERE id = ?",
                (
                    updated.status,
                    updated.expires_at.isoformat(),
                    now.isoformat(),
                    updated.model_dump_json(),
                    str(subscription_id),
                ),
            )
            return updated

    def revoke_group_chat_subscription(
        self, subscription_id: UUID, *, participant_id: UUID | None = None
    ) -> GroupChatEventSubscription | None:
        with self.connect(write=True) as db:
            row = db.execute(
                "SELECT data FROM group_chat_event_subscriptions WHERE id = ?",
                (str(subscription_id),),
            ).fetchone()
            if not row:
                return None
            current = GroupChatEventSubscription.model_validate_json(row[0])
            if participant_id is not None and current.participant_id != participant_id:
                raise StorageError("Subscription belongs to another participant", 403)
            now = utc_now()
            if current.status != "revoked":
                updated = current.model_copy(
                    update={
                        "status": "revoked",
                        "version": current.version + 1,
                        "updated_at": now,
                    }
                )
                db.execute(
                    "UPDATE group_chat_event_subscriptions SET status = ?, updated_at = ?, data = ? WHERE id = ?",
                    (
                        updated.status,
                        now.isoformat(),
                        updated.model_dump_json(),
                        str(subscription_id),
                    ),
                )
            else:
                updated = current
            pending_rows = db.execute(
                "SELECT data FROM group_chat_webhook_deliveries WHERE subscription_id = ? AND status = 'pending'",
                (str(subscription_id),),
            ).fetchall()
            for prow in pending_rows:
                delivery = GroupChatWebhookDelivery.model_validate_json(prow[0])
                dropped = delivery.model_copy(
                    update={
                        "status": "dropped",
                        "last_error": "Subscription unsubscribed",
                        "version": delivery.version + 1,
                        "updated_at": now,
                    }
                )
                db.execute(
                    "UPDATE group_chat_webhook_deliveries SET status = ?, updated_at = ?, data = ? WHERE id = ?",
                    (
                        dropped.status,
                        now.isoformat(),
                        dropped.model_dump_json(),
                        str(dropped.id),
                    ),
                )
            return updated

    @staticmethod
    def _enqueue_group_chat_webhook(
        db: sqlite3.Connection, delivery: GroupChatWebhookDelivery
    ) -> bool:
        cursor = db.execute(
            """INSERT INTO group_chat_webhook_deliveries
            (id, subscription_id, room_id, participant_id, seq, status, next_attempt_at, updated_at, data)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO NOTHING""",
            (
                str(delivery.id),
                str(delivery.subscription_id),
                str(delivery.room_id),
                str(delivery.participant_id),
                delivery.seq,
                delivery.status,
                delivery.next_attempt_at.isoformat(),
                delivery.updated_at.isoformat(),
                delivery.model_dump_json(),
            ),
        )
        return cursor.rowcount > 0

    def _enqueue_work_thread_updated(
        self,
        db: sqlite3.Connection,
        thread: WorkThread,
        *,
        event_id: UUID,
        trigger: Literal["pending_request", "completed", "failed", "cancelled"],
        run_status: WorkRunStatus,
        now: datetime,
        message: str = "",
        error: str | None = None,
    ) -> None:
        rows = db.execute(
            """SELECT data FROM group_chat_event_subscriptions
            WHERE room_id = ? AND event_name = 'work.thread_updated'
            AND status = 'active' AND expires_at > ?""",
            (str(DEFAULT_GROUP_CHAT_ROOM_ID), now.isoformat()),
        )
        thread_id = str(thread.id)
        for row in rows:
            sub = GroupChatEventSubscription.model_validate_json(row[0])
            thread_filter = sub.filters.get("thread_id")
            if thread_filter is not None and thread_filter != thread_id:
                continue
            if (
                sub.filters.get("origin_only", True)
                and thread.origin_participant_id != sub.participant_id
            ):
                continue

            # Work subscriptions have their own cursor, independent of room messages.
            next_seq = db.execute(
                """SELECT COALESCE(MAX(seq), 0) + 1 FROM group_chat_webhook_deliveries
                WHERE subscription_id = ? AND room_id = ?""",
                (str(sub.id), str(sub.room_id)),
            ).fetchone()[0]
            title = thread.title.replace("[", "(").replace("]", ")")
            url = f"#work/{thread_id}"
            pending_requests = [
                request
                for request in thread.pending_requests
                if request.status == "pending"
            ]
            # Retain a small preview so a subscriber can read the full request in Work.
            payload = {
                "event_type": sub.event_name,
                "trigger": trigger,
                "thread_id": thread_id,
                "thread_title": thread.title,
                "thread_url": url,
                "thread_link": f"[{title}]({url})",
                "project_id": str(thread.project_id),
                "machine_id": str(thread.machine_id),
                "machine_name": thread.machine_name,
                "harness": thread.harness,
                "run_status": run_status,
                "origin_participant_id": (
                    str(thread.origin_participant_id)
                    if thread.origin_participant_id
                    else None
                ),
                "pending_requests": [
                    {
                        "id": request.id,
                        "kind": request.kind,
                        "title": request.title,
                        "prompt": request.prompt[:1000],
                        "tool_name": request.tool_name,
                        "status": request.status,
                    }
                    for request in pending_requests[-5:]
                ],
                "message": message[:4000],
                "error": error[:2000] if error else None,
            }
            self._enqueue_group_chat_webhook(
                db,
                GroupChatWebhookDelivery(
                    id=uuid5(sub.id, str(event_id)),
                    subscription_id=sub.id,
                    room_id=sub.room_id,
                    participant_id=sub.participant_id,
                    seq=next_seq,
                    payload=payload,
                    next_attempt_at=now,
                    version=1,
                    created_at=now,
                    updated_at=now,
                ),
            )

    def list_group_chat_webhook_deliveries(
        self,
        *,
        status: GroupChatDeliveryStatus | None = None,
        due_before: datetime | None = None,
        room_id: UUID | None = None,
        participant_id: UUID | None = None,
        limit: int = 100,
    ) -> list[GroupChatWebhookDelivery]:
        with self.connect() as db:
            clauses: list[str] = []
            params: list[object] = []
            if status is not None:
                clauses.append("status = ?")
                params.append(status)
            if due_before is not None:
                due_utc = (
                    due_before.replace(tzinfo=UTC)
                    if due_before.tzinfo is None
                    else due_before.astimezone(UTC)
                )
                clauses.append("next_attempt_at <= ?")
                params.append(due_utc.isoformat())
            if room_id is not None:
                clauses.append("room_id = ?")
                params.append(str(room_id))
            if participant_id is not None:
                clauses.append("participant_id = ?")
                params.append(str(participant_id))
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            params.append(limit)
            rows = db.execute(
                f"SELECT data FROM group_chat_webhook_deliveries {where} ORDER BY next_attempt_at ASC, seq ASC LIMIT ?",
                tuple(params),
            ).fetchall()
            return [
                GroupChatWebhookDelivery.model_validate_json(row[0]) for row in rows
            ]

    def update_group_chat_webhook_delivery(
        self, delivery_id: UUID, value: GroupChatWebhookDeliveryUpdate
    ) -> GroupChatWebhookDelivery:
        with self.connect(write=True) as db:
            row = db.execute(
                "SELECT data FROM group_chat_webhook_deliveries WHERE id = ?",
                (str(delivery_id),),
            ).fetchone()
            if not row:
                raise StorageError("Webhook delivery not found", 404)
            current = GroupChatWebhookDelivery.model_validate_json(row[0])
            if current.version != value.expected_version:
                raise StorageError(
                    "Webhook delivery changed; reload before saving", 409
                )
            now = utc_now()
            updated = current.model_copy(
                update={
                    "status": value.status,
                    "attempts": value.attempts,
                    "next_attempt_at": (
                        value.next_attempt_at
                        if value.next_attempt_at is not None
                        else current.next_attempt_at
                    ),
                    "last_error": value.last_error,
                    "version": current.version + 1,
                    "updated_at": now,
                }
            )
            db.execute(
                "UPDATE group_chat_webhook_deliveries SET status = ?, next_attempt_at = ?, updated_at = ?, data = ? WHERE id = ?",
                (
                    updated.status,
                    updated.next_attempt_at.isoformat(),
                    now.isoformat(),
                    updated.model_dump_json(),
                    str(delivery_id),
                ),
            )
            if updated.status == "delivered":
                sub_row = db.execute(
                    "SELECT data FROM group_chat_event_subscriptions WHERE id = ?",
                    (str(updated.subscription_id),),
                ).fetchone()
                if sub_row:
                    sub = GroupChatEventSubscription.model_validate_json(sub_row[0])
                    sub_updated = sub.model_copy(
                        update={
                            "last_delivered_seq": max(
                                sub.last_delivered_seq, updated.seq
                            ),
                            "last_error": None,
                            "version": sub.version + 1,
                            "updated_at": now,
                        }
                    )
                    db.execute(
                        "UPDATE group_chat_event_subscriptions SET updated_at = ?, data = ? WHERE id = ?",
                        (
                            now.isoformat(),
                            sub_updated.model_dump_json(),
                            str(sub.id),
                        ),
                    )
            return updated

    @staticmethod
    def _revoke_participant_oauth_tokens(
        db: sqlite3.Connection, participant_id: UUID, now: datetime
    ) -> None:
        rows = db.execute(
            "SELECT id, data FROM group_chat_oauth_tokens WHERE participant_id = ? AND revoked_at IS NULL",
            (str(participant_id),),
        ).fetchall()
        for token_id, raw in rows:
            token = GroupChatOAuthToken.model_validate_json(raw)
            revoked = token.model_copy(update={"revoked_at": now, "updated_at": now})
            db.execute(
                "UPDATE group_chat_oauth_tokens SET revoked_at = ?, updated_at = ?, data = ? WHERE id = ?",
                (now.isoformat(), now.isoformat(), revoked.model_dump_json(), token_id),
            )

    @staticmethod
    def _revoke_participant_client_oauth_tokens(
        db: sqlite3.Connection,
        participant_id: UUID,
        client_id: str,
        now: datetime,
    ) -> None:
        rows = db.execute(
            "SELECT id, data FROM group_chat_oauth_tokens WHERE participant_id = ? AND revoked_at IS NULL",
            (str(participant_id),),
        ).fetchall()
        for token_id, raw in rows:
            token = GroupChatOAuthToken.model_validate_json(raw)
            if token.client_id != client_id:
                continue
            revoked = token.model_copy(update={"revoked_at": now, "updated_at": now})
            db.execute(
                "UPDATE group_chat_oauth_tokens SET revoked_at = ?, updated_at = ?, data = ? WHERE id = ?",
                (now.isoformat(), now.isoformat(), revoked.model_dump_json(), token_id),
            )

    @staticmethod
    def _delete_participant_oauth_codes(
        db: sqlite3.Connection, participant_id: UUID
    ) -> None:
        db.execute(
            "DELETE FROM group_chat_oauth_codes WHERE participant_id = ?",
            (str(participant_id),),
        )

    @staticmethod
    def _active_oauth_client_ids(db: sqlite3.Connection, now: datetime) -> set[str]:
        active: set[str] = set()
        for (raw,) in db.execute(
            "SELECT data FROM group_chat_oauth_tokens WHERE revoked_at IS NULL"
        ).fetchall():
            token = GroupChatOAuthToken.model_validate_json(raw)
            if token.refresh_expires_at > now:
                active.add(token.client_id)
        for (raw,) in db.execute(
            "SELECT data FROM group_chat_oauth_codes WHERE consumed_at IS NULL AND expires_at > ?",
            (now.isoformat(),),
        ).fetchall():
            code = GroupChatOAuthCode.model_validate_json(raw)
            active.add(code.client_id)
        return active

    def save_group_chat_oauth_client(
        self, value: GroupChatOAuthClientInput
    ) -> GroupChatOAuthClient:
        with self.connect(write=True) as db:
            now = utc_now()
            existing = db.execute(
                "SELECT 1 FROM group_chat_oauth_clients WHERE client_id = ?",
                (value.client_id,),
            ).fetchone()
            if not existing:
                active_ids = self._active_oauth_client_ids(db, now)
                stale_cutoff = (now - STALE_OAUTH_CLIENT_MAX_AGE).isoformat()
                rows = db.execute(
                    "SELECT client_id, created_at FROM group_chat_oauth_clients ORDER BY created_at ASC"
                ).fetchall()
                stale_ids = [
                    cid
                    for cid, created_at in rows
                    if cid not in active_ids and str(created_at) < stale_cutoff
                ]
                for cid in stale_ids:
                    db.execute(
                        "DELETE FROM group_chat_oauth_clients WHERE client_id = ?",
                        (cid,),
                    )
                remaining = [
                    (cid, created_at)
                    for cid, created_at in rows
                    if cid not in set(stale_ids)
                ]
                cap = max(1, self.max_group_chat_oauth_clients)
                if len(remaining) >= cap:
                    needed = len(remaining) - cap + 1
                    evictable = [cid for cid, _ in remaining if cid not in active_ids][
                        :needed
                    ]
                    for cid in evictable:
                        db.execute(
                            "DELETE FROM group_chat_oauth_clients WHERE client_id = ?",
                            (cid,),
                        )
                    if len(remaining) - len(evictable) >= cap:
                        raise StorageError(
                            "Too many OAuth clients are currently registered.",
                            429,
                            code="too_many_clients",
                        )

            client = GroupChatOAuthClient(
                client_id=value.client_id,
                client_name=value.client_name,
                redirect_uris=list(value.redirect_uris),
                token_endpoint_auth_method=value.token_endpoint_auth_method,
                created_at=now,
            )
            db.execute(
                """INSERT INTO group_chat_oauth_clients (client_id, created_at, data)
                   VALUES (?, ?, ?)
                   ON CONFLICT(client_id) DO UPDATE SET data = excluded.data""",
                (client.client_id, now.isoformat(), client.model_dump_json()),
            )
            return client

    def get_group_chat_oauth_client(self, client_id: str) -> GroupChatOAuthClient:
        with self.connect() as db:
            row = db.execute(
                "SELECT data FROM group_chat_oauth_clients WHERE client_id = ?",
                (client_id,),
            ).fetchone()
            if not row:
                raise StorageError("OAuth client not found", 404, code="invalid_client")
            return GroupChatOAuthClient.model_validate_json(row[0])

    def save_group_chat_oauth_code(
        self, value: GroupChatOAuthCodeInput
    ) -> GroupChatOAuthCode:
        with self.connect(write=True) as db:
            self._group_chat_room(db, value.room_id)
            participant = self._group_chat_participant(
                db, value.room_id, value.participant_id
            )
            if participant.kind != "external_agent":
                raise StorageError(
                    "Only external agents can be connected via OAuth",
                    422,
                    code="external_only",
                )
            if participant.revoked_at is not None or not participant.enabled:
                raise StorageError(
                    "Selected external agent is not active",
                    409,
                    code="participant_inactive",
                )
            now = utc_now()
            consumed_cutoff = (now - CONSUMED_OAUTH_CODE_RETENTION).isoformat()
            db.execute(
                "DELETE FROM group_chat_oauth_codes WHERE (consumed_at IS NULL AND expires_at < ?) "
                "OR (consumed_at IS NOT NULL AND consumed_at < ?)",
                (now.isoformat(), consumed_cutoff),
            )
            record = GroupChatOAuthCode(
                code_hash=value.code_hash,
                room_id=value.room_id,
                participant_id=value.participant_id,
                client_id=value.client_id,
                redirect_uri=value.redirect_uri,
                code_challenge=value.code_challenge,
                code_challenge_method=value.code_challenge_method,
                scope=value.scope,
                resource=value.resource,
                expires_at=value.expires_at,
                consumed_at=None,
                created_at=now,
            )
            db.execute(
                """INSERT INTO group_chat_oauth_codes
                   (code_hash, participant_id, expires_at, consumed_at, data)
                   VALUES (?, ?, ?, NULL, ?)""",
                (
                    record.code_hash,
                    str(record.participant_id),
                    record.expires_at.isoformat(),
                    record.model_dump_json(),
                ),
            )
            return record

    def consume_group_chat_oauth_code(self, code_hash: str) -> GroupChatOAuthCode:
        replayed = False
        with self.connect(write=True) as db:
            row = db.execute(
                "SELECT code_hash, data, consumed_at FROM group_chat_oauth_codes WHERE code_hash = ?",
                (code_hash,),
            ).fetchone()
            if not row or not hmac.compare_digest(str(row[0]), code_hash):
                raise StorageError(
                    "Authorization code is invalid or expired",
                    400,
                    code="invalid_grant",
                )
            record = GroupChatOAuthCode.model_validate_json(row[1])
            now = utc_now()
            if row[2] is not None or record.consumed_at is not None:
                # OAuth 2.1 §4.1.2: revoke active tokens issued to this client/participant on replay.
                self._revoke_participant_client_oauth_tokens(
                    db, record.participant_id, record.client_id, now
                )
                replayed = True
            else:
                if record.expires_at <= now:
                    raise StorageError(
                        "Authorization code has expired", 400, code="invalid_grant"
                    )
                consumed = record.model_copy(update={"consumed_at": now})
                db.execute(
                    "UPDATE group_chat_oauth_codes SET consumed_at = ?, data = ? WHERE code_hash = ?",
                    (now.isoformat(), consumed.model_dump_json(), code_hash),
                )
                return consumed
        if replayed:
            raise StorageError(
                "Authorization code has already been used",
                400,
                code="invalid_grant",
            )
        raise StorageError(
            "Authorization code is invalid or expired", 400, code="invalid_grant"
        )

    def create_group_chat_oauth_token(
        self, value: GroupChatOAuthTokenInput
    ) -> GroupChatOAuthToken:
        with self.connect(write=True) as db:
            self._group_chat_room(db, value.room_id)
            participant = self._group_chat_participant(
                db, value.room_id, value.participant_id
            )
            if participant.revoked_at is not None or not participant.enabled:
                raise StorageError(
                    "Participant is not active", 403, code="participant_inactive"
                )
            now = utc_now()
            revoked_cutoff = (now - REVOKED_OAUTH_TOKEN_RETENTION).isoformat()
            db.execute(
                "DELETE FROM group_chat_oauth_tokens WHERE revoked_at IS NOT NULL AND revoked_at < ?",
                (revoked_cutoff,),
            )
            token = GroupChatOAuthToken(
                id=uuid4(),
                room_id=value.room_id,
                participant_id=value.participant_id,
                client_id=value.client_id,
                scope=value.scope,
                resource=value.resource,
                access_expires_at=value.access_expires_at,
                refresh_expires_at=value.refresh_expires_at,
                revoked_at=None,
                created_at=now,
                updated_at=now,
            )
            db.execute(
                """INSERT INTO group_chat_oauth_tokens
                   (id, room_id, participant_id, access_token_hash, refresh_token_hash, revoked_at, updated_at, data)
                   VALUES (?, ?, ?, ?, ?, NULL, ?, ?)""",
                (
                    str(token.id),
                    str(token.room_id),
                    str(token.participant_id),
                    value.access_token_hash,
                    value.refresh_token_hash,
                    now.isoformat(),
                    token.model_dump_json(),
                ),
            )
            return token

    def refresh_group_chat_oauth_token(
        self, value: GroupChatOAuthTokenRefresh
    ) -> GroupChatOAuthToken:
        with self.connect(write=True) as db:
            row = db.execute(
                "SELECT id, refresh_token_hash, data, revoked_at FROM group_chat_oauth_tokens WHERE refresh_token_hash = ?",
                (value.refresh_token_hash,),
            ).fetchone()
            if not row or not hmac.compare_digest(
                str(row[1]), value.refresh_token_hash
            ):
                raise StorageError(
                    "Refresh token is invalid", 400, code="invalid_grant"
                )
            current = GroupChatOAuthToken.model_validate_json(row[2])
            now = utc_now()
            if row[3] is not None or current.revoked_at is not None:
                raise StorageError(
                    "Refresh token has been revoked", 400, code="invalid_grant"
                )
            if current.refresh_expires_at <= now:
                raise StorageError(
                    "Refresh token has expired", 400, code="invalid_grant"
                )
            if value.client_id is not None and not hmac.compare_digest(
                value.client_id, current.client_id
            ):
                raise StorageError(
                    "client_id does not match refresh token",
                    400,
                    code="invalid_grant",
                )
            participant = self._group_chat_participant(
                db, current.room_id, current.participant_id
            )
            if participant.revoked_at is not None or not participant.enabled:
                raise StorageError(
                    "Participant is not active", 400, code="invalid_grant"
                )
            updated = current.model_copy(
                update={
                    "access_expires_at": value.access_expires_at,
                    "refresh_expires_at": value.refresh_expires_at,
                    "updated_at": now,
                }
            )
            db.execute(
                """UPDATE group_chat_oauth_tokens
                   SET access_token_hash = ?, refresh_token_hash = ?, updated_at = ?, data = ?
                   WHERE id = ?""",
                (
                    value.new_access_token_hash,
                    value.new_refresh_token_hash,
                    now.isoformat(),
                    updated.model_dump_json(),
                    str(current.id),
                ),
            )
            return updated

    # ── Native Work projects, threads, runs, activity & harness configs ────────

    @staticmethod
    def _read_work_machine(row: sqlite3.Row) -> WorkMachine:
        return WorkMachine.model_validate(
            {**row, "harnesses": json.loads(row["harnesses"])}
        )

    @classmethod
    def _work_machine(cls, db: sqlite3.Connection, machine_id: UUID) -> WorkMachine:
        row = db.execute(
            "SELECT * FROM work_machines WHERE id = ?", (str(machine_id),)
        ).fetchone()
        if row is None:
            raise StorageError("Computer not found", 404)
        return cls._read_work_machine(row)

    @staticmethod
    def _save_work_machine(db: sqlite3.Connection, machine: WorkMachine) -> None:
        fields = machine.model_dump(mode="json", exclude={"online"})
        fields["harnesses"] = json.dumps(fields["harnesses"])
        db.execute(
            """INSERT INTO work_machines (
                id, display_name, role, os, hostname, app_version, status, harnesses,
                last_seen_at, created_at, updated_at, version
            ) VALUES (
                :id, :display_name, :role, :os, :hostname, :app_version, :status, :harnesses,
                :last_seen_at, :created_at, :updated_at, :version
            ) ON CONFLICT(id) DO UPDATE SET
                display_name=excluded.display_name, role=excluded.role, os=excluded.os,
                hostname=excluded.hostname, app_version=excluded.app_version,
                status=excluded.status, harnesses=excluded.harnesses,
                last_seen_at=excluded.last_seen_at, updated_at=excluded.updated_at,
                version=excluded.version""",
            fields,
        )

    def list_work_machines(self) -> list[WorkMachine]:
        with self.connect() as db:
            now = utc_now()
            return [
                self._read_work_machine(row).with_effective_status(now)
                for row in db.execute(
                    "SELECT * FROM work_machines ORDER BY display_name COLLATE NOCASE, id"
                )
            ]

    def get_work_machine(self, machine_id: UUID) -> WorkMachine:
        with self.connect() as db:
            return self._work_machine(db, machine_id).with_effective_status(utc_now())

    def register_work_machine(self, value: WorkMachineRegister) -> WorkMachine:
        with self.connect(write=True) as db:
            now = utc_now()
            row = db.execute(
                "SELECT * FROM work_machines WHERE id = ?", (str(value.id),)
            ).fetchone()
            fields = value.model_dump(exclude_none=True)
            if row is None:
                fields.setdefault("display_name", value.hostname)
                machine = WorkMachine(
                    **fields,
                    status="online",
                    last_seen_at=now,
                    created_at=now,
                    updated_at=now,
                    version=1,
                )
            else:
                current = self._read_work_machine(row)
                machine = current.model_copy(
                    update={
                        **fields,
                        "status": "online",
                        "last_seen_at": now,
                        "updated_at": now,
                        "version": current.version + 1,
                    }
                )
            self._save_work_machine(db, machine)
            if value.role == "host" and value.id != LEGACY_HOST_MACHINE_ID:
                self._adopt_legacy_work(db, value.id)
            return machine.with_effective_status(now)

    @staticmethod
    def _adopt_legacy_work(db: sqlite3.Connection, machine_id: UUID) -> None:
        placeholder = str(LEGACY_HOST_MACHINE_ID)
        if not db.execute(
            "SELECT 1 FROM work_machines WHERE id = ?", (placeholder,)
        ).fetchone():
            return
        target = str(machine_id)
        duplicate = db.execute(
            """SELECT 1 FROM work_projects AS legacy
            JOIN work_projects AS current ON current.root_path = legacy.root_path
            WHERE legacy.machine_id = ? AND current.machine_id = ?""",
            (placeholder, target),
        ).fetchone()
        if duplicate:
            raise StorageError(
                "This computer already has a project for a host folder", 409
            )
        # Activity points to the same threads and runs after the ownership transfer.
        for table in ("work_projects", "work_threads", "work_runs"):
            db.execute(
                f"UPDATE {table} SET machine_id = ?, data = json_set(data, '$.machine_id', ?) "
                "WHERE machine_id = ?",
                (target, target, placeholder),
            )
        db.execute(
            "UPDATE owner_sessions SET machine_id = ? WHERE machine_id = ?",
            (target, placeholder),
        )
        db.execute("DELETE FROM work_machines WHERE id = ?", (placeholder,))

    def heartbeat_work_machine(
        self, machine_id: UUID, value: WorkMachineHeartbeat
    ) -> WorkMachine:
        with self.connect(write=True) as db:
            current = self._work_machine(db, machine_id)
            now = utc_now()
            updated = current.model_copy(
                update={
                    **value.model_dump(exclude_none=True),
                    "status": "online",
                    "last_seen_at": now,
                    "updated_at": now,
                    "version": current.version + 1,
                }
            )
            self._save_work_machine(db, updated)
            return updated.with_effective_status(now)

    def mark_work_machine_offline(self, machine_id: UUID) -> WorkMachine:
        with self.connect(write=True) as db:
            current = self._work_machine(db, machine_id)
            now = utc_now()
            updated = current.model_copy(
                update={
                    "status": "offline",
                    "updated_at": now,
                    "version": current.version + 1,
                }
            )
            self._save_work_machine(db, updated)
            self._mark_network_agent_offline_tx(db, machine_id, now)
            return updated.with_effective_status(now)

    def update_work_machine(
        self, machine_id: UUID, value: WorkMachineUpdate
    ) -> WorkMachine:
        with self.connect(write=True) as db:
            current = self._work_machine(db, machine_id)
            if current.version != value.expected_version:
                raise StorageError("Computer changed; reload before saving", 409)
            now = utc_now()
            updated = current.model_copy(
                update={
                    "display_name": value.display_name,
                    "updated_at": now,
                    "version": current.version + 1,
                }
            )
            self._save_work_machine(db, updated)
            return updated.with_effective_status(now)

    def delete_work_machine(self, machine_id: UUID) -> None:
        with self.connect(write=True) as db:
            now = utc_now()
            if self._work_machine(db, machine_id).with_effective_status(now).online:
                raise StorageError("Take the computer offline before removing it", 409)
            self._revoke_owner_sessions(
                db,
                now,
                "AND kind = 'work_device' AND machine_id = ?",
                (str(machine_id),),
            )
            self._delete_network_agent_tx(db, machine_id, now)
            db.execute("DELETE FROM work_machines WHERE id = ?", (str(machine_id),))

    @staticmethod
    def _work_item_with_machine[T: (WorkProject, WorkThread)](
        model: type[T], row: sqlite3.Row, now: datetime
    ) -> T:
        updates: dict[str, object] = {
            "machine_name": row["display_name"],
            "machine_online": work_machine_online(
                row["status"], datetime.fromisoformat(row["last_seen_at"]), now
            ),
        }
        keys = row.keys()
        if "subagent_count" in keys:
            updates["subagent_count"] = int(row["subagent_count"] or 0)
        if "active_subagent_count" in keys:
            updates["active_subagent_count"] = int(row["active_subagent_count"] or 0)
        return model.model_validate_json(row["data"]).model_copy(update=updates)

    def list_work_projects(self, machine_id: UUID | None = None) -> list[WorkProject]:
        with self.connect() as db:
            where = "WHERE p.machine_id = ?" if machine_id is not None else ""
            params = (str(machine_id),) if machine_id is not None else ()
            now = utc_now()
            return [
                self._work_item_with_machine(WorkProject, row, now)
                for row in db.execute(
                    f"""SELECT p.data, m.display_name, m.status, m.last_seen_at
                    FROM work_projects AS p JOIN work_machines AS m ON m.id = p.machine_id
                    {where} ORDER BY p.updated_at DESC, p.id""",
                    params,
                )
            ]

    @classmethod
    def _work_project(cls, db: sqlite3.Connection, project_id: UUID) -> WorkProject:
        row = db.execute(
            """SELECT p.data, m.display_name, m.status, m.last_seen_at
            FROM work_projects AS p JOIN work_machines AS m ON m.id = p.machine_id
            WHERE p.id = ?""",
            (str(project_id),),
        ).fetchone()
        if row is None:
            raise StorageError("Work project not found", 404)
        return cls._work_item_with_machine(WorkProject, row, utc_now())

    def get_work_project(self, project_id: UUID) -> WorkProject:
        with self.connect() as db:
            return self._work_project(db, project_id)

    def create_work_project(self, value: WorkProjectInput) -> WorkProject:
        with self.connect(write=True) as db:
            now = utc_now()
            machine_id = value.machine_id
            if machine_id is None:
                host = db.execute(
                    """SELECT id FROM work_machines WHERE role = 'host'
                    ORDER BY id = ?, created_at, id LIMIT 1""",
                    (str(LEGACY_HOST_MACHINE_ID),),
                ).fetchone()
                machine_id = (
                    UUID(host[0]) if host else ensure_legacy_host_machine(db, now)
                )
            self._work_machine(db, machine_id)
            if db.execute(
                "SELECT 1 FROM work_projects WHERE machine_id = ? AND root_path = ?",
                (str(machine_id), value.root_path),
            ).fetchone():
                raise StorageError(
                    "A project for this folder is already registered", 409
                )
            project = WorkProject(
                id=uuid4(),
                machine_id=machine_id,
                version=1,
                created_at=now,
                updated_at=now,
                **value.model_dump(exclude={"machine_id"}),
            )
            db.execute(
                "INSERT INTO work_projects (id, machine_id, root_path, updated_at, data) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    str(project.id),
                    str(machine_id),
                    project.root_path,
                    now.isoformat(),
                    project.model_dump_json(exclude={"machine_name", "machine_online"}),
                ),
            )
            return self._work_project(db, project.id)

    def update_work_project(
        self, project_id: UUID, value: WorkProjectUpdate
    ) -> WorkProject:
        with self.connect(write=True) as db:
            current = self._work_project(db, project_id)
            if current.version != value.expected_version:
                raise StorageError("Work project changed; reload before saving", 409)
            if value.machine_id is not None and value.machine_id != current.machine_id:
                raise StorageError("Work projects cannot move to another computer", 409)
            if (
                value.root_path != current.root_path
                and db.execute(
                    "SELECT 1 FROM work_projects WHERE machine_id = ? AND root_path = ? AND id != ?",
                    (str(current.machine_id), value.root_path, str(project_id)),
                ).fetchone()
            ):
                raise StorageError(
                    "A project for this folder is already registered", 409
                )
            now = utc_now()
            updated = current.model_copy(
                update={
                    "title": value.title,
                    "root_path": value.root_path,
                    "version": current.version + 1,
                    "updated_at": now,
                }
            )
            db.execute(
                "UPDATE work_projects SET root_path = ?, updated_at = ?, data = ? WHERE id = ?",
                (
                    updated.root_path,
                    now.isoformat(),
                    updated.model_dump_json(exclude={"machine_name", "machine_online"}),
                    str(project_id),
                ),
            )
            return updated

    def delete_work_project(self, project_id: UUID, *, force: bool = False) -> None:
        with self.connect(write=True) as db:
            row = db.execute(
                "SELECT 1 FROM work_projects WHERE id = ?", (str(project_id),)
            ).fetchone()
            if not row:
                raise StorageError("Work project not found", 404)
            thread_count = db.execute(
                "SELECT count(*) FROM work_threads WHERE project_id = ?",
                (str(project_id),),
            ).fetchone()[0]
            if thread_count > 0 and not force:
                raise StorageError(
                    "Delete or move this project's Work threads before removing the project",
                    409,
                )
            if force:
                db.execute(
                    "DELETE FROM work_threads WHERE project_id = ?", (str(project_id),)
                )
            db.execute("DELETE FROM work_projects WHERE id = ?", (str(project_id),))

    _WORK_THREAD_SELECT = """SELECT t.data, m.display_name, m.status, m.last_seen_at,
                (SELECT count(*) FROM work_threads AS c WHERE c.parent_thread_id = t.id) AS subagent_count,
                (SELECT count(*) FROM work_threads AS c
                 WHERE c.parent_thread_id = t.id
                   AND c.run_status IN ('preparing', 'queued', 'running', 'waiting')) AS active_subagent_count
            FROM work_threads AS t JOIN work_machines AS m ON m.id = t.machine_id"""

    @staticmethod
    def _save_work_thread(db: sqlite3.Connection, thread: WorkThread) -> None:
        db.execute(
            """INSERT INTO work_threads (
                id, machine_id, project_id, parent_thread_id, client_request_id, bucket, run_status, snoozed_until, updated_at, data
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                project_id=excluded.project_id,
                parent_thread_id=excluded.parent_thread_id,
                bucket=excluded.bucket,
                run_status=excluded.run_status,
                snoozed_until=excluded.snoozed_until,
                updated_at=excluded.updated_at,
                data=excluded.data""",
            (
                str(thread.id),
                str(thread.machine_id),
                str(thread.project_id),
                str(thread.parent_thread_id) if thread.parent_thread_id else None,
                thread.client_request_id,
                thread.bucket,
                thread.run_status,
                thread.snoozed_until.isoformat() if thread.snoozed_until else None,
                thread.updated_at.isoformat(),
                thread.model_dump_json(
                    exclude={
                        "machine_name",
                        "machine_online",
                        "subagent_count",
                        "active_subagent_count",
                    }
                ),
            ),
        )

    @classmethod
    def _work_thread(cls, db: sqlite3.Connection, thread_id: UUID) -> WorkThread:
        row = db.execute(
            f"{cls._WORK_THREAD_SELECT} WHERE t.id = ?",
            (str(thread_id),),
        ).fetchone()
        if not row:
            raise StorageError("Work thread not found", 404)
        return cls._work_item_with_machine(WorkThread, row, utc_now())

    def list_work_threads(
        self,
        *,
        bucket: WorkBucket | None = None,
        project_id: UUID | None = None,
        machine_id: UUID | None = None,
        parent_thread_id: UUID | None = None,
        include_subagents: bool = False,
        query: str = "",
        limit: int = 200,
    ) -> list[WorkThread]:
        with self.connect() as db:
            clauses: list[str] = []
            params: list[object] = []
            if bucket is not None:
                clauses.append("t.bucket = ?")
                params.append(bucket)
            if project_id is not None:
                clauses.append("t.project_id = ?")
                params.append(str(project_id))
            if machine_id is not None:
                clauses.append("t.machine_id = ?")
                params.append(str(machine_id))
            if parent_thread_id is not None:
                clauses.append("t.parent_thread_id = ?")
                params.append(str(parent_thread_id))
                order_by = "ORDER BY json_extract(t.data, '$.created_at') ASC, t.id"
            else:
                if not include_subagents:
                    clauses.append("t.parent_thread_id IS NULL")
                order_by = "ORDER BY t.updated_at DESC, t.id"
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            now = utc_now()
            rows = db.execute(
                f"""{self._WORK_THREAD_SELECT}
                {where} {order_by}""",
                params,
            )
            threads = (
                self._work_item_with_machine(WorkThread, row, now) for row in rows
            )
            tokens = query.casefold().split()
            if tokens:
                threads = (
                    t
                    for t in threads
                    if all(
                        tok
                        in f"{t.title} {t.harness} {t.model or ''} {t.machine_name or ''}".casefold()
                        for tok in tokens
                    )
                )
            return list(islice(threads, 0, limit))

    def get_work_thread(self, thread_id: UUID) -> WorkThread:
        with self.connect() as db:
            return self._work_thread(db, thread_id)

    def create_work_thread(self, value: WorkThreadInput) -> WorkThread:
        with self.connect(write=True) as db:
            if value.client_request_id:
                existing_row = db.execute(
                    "SELECT id FROM work_threads WHERE client_request_id = ?",
                    (value.client_request_id,),
                ).fetchone()
                if existing_row:
                    return self._work_thread(db, UUID(existing_row[0]))
            project = self._work_project(db, value.project_id)
            now = utc_now()
            thread_id = value.id or uuid4()
            existing_by_id = db.execute(
                "SELECT client_request_id FROM work_threads WHERE id = ?",
                (str(thread_id),),
            ).fetchone()
            if existing_by_id:
                if (
                    value.client_request_id
                    and existing_by_id[0] == value.client_request_id
                ):
                    return self._work_thread(db, thread_id)
                raise StorageError("Work thread ID already exists", 409)
            thread = WorkThread(
                **value.model_dump(exclude={"id"}),
                id=thread_id,
                machine_id=project.machine_id,
                machine_name=project.machine_name,
                machine_online=project.machine_online,
                version=1,
                created_at=now,
                updated_at=now,
            )
            self._save_work_thread(db, thread)
            return thread

    def update_work_thread(
        self, thread_id: UUID, value: WorkThreadUpdate
    ) -> WorkThread:
        with self.connect(write=True) as db:
            current = self._work_thread(db, thread_id)
            if current.version != value.expected_version:
                raise StorageError("Work thread changed; reload before saving", 409)
            changes = value.model_dump(exclude={"expected_version"}, exclude_unset=True)
            next_bucket = changes.get("bucket", current.bucket)
            next_snoozed = (
                changes["snoozed_until"]
                if "snoozed_until" in changes
                else current.snoozed_until
            )
            if next_bucket != "snoozed":
                changes["snoozed_until"] = None
            elif next_snoozed is None:
                raise StorageError("Snoozed threads require snoozed_until", 422)
            now = utc_now()
            updated = current.model_copy(
                update={
                    **changes,
                    "version": current.version + 1,
                    "updated_at": now,
                }
            )
            self._save_work_thread(db, updated)
            return updated

    def organize_work_thread(
        self, thread_id: UUID, value: WorkThreadOrganize
    ) -> WorkThread:
        with self.connect(write=True) as db:
            current = self._work_thread(db, thread_id)
            if (
                value.expected_version is not None
                and current.version != value.expected_version
            ):
                raise StorageError("Work thread changed; reload before saving", 409)
            now = utc_now()
            updated = current.model_copy(
                update={
                    "bucket": value.bucket,
                    "snoozed_until": value.snoozed_until
                    if value.bucket == "snoozed"
                    else None,
                    "version": current.version + 1,
                    "updated_at": now,
                }
            )
            self._save_work_thread(db, updated)
            return updated

    def wake_snoozed_work_threads(self) -> list[WorkThread]:
        with self.connect(write=True) as db:
            now = utc_now()
            rows = db.execute(
                """SELECT t.data, m.display_name, m.status, m.last_seen_at
                FROM work_threads AS t JOIN work_machines AS m ON m.id = t.machine_id
                WHERE t.bucket = 'snoozed' AND t.snoozed_until IS NOT NULL ORDER BY t.snoozed_until"""
            ).fetchall()
            woken: list[WorkThread] = []
            for row in rows:
                thread = self._work_item_with_machine(WorkThread, row, now)
                if thread.snoozed_until is not None and thread.snoozed_until <= now:
                    next_bucket: WorkBucket = (
                        "working"
                        if thread.run_status in {"preparing", "queued", "running"}
                        else "default"
                    )
                    updated = thread.model_copy(
                        update={
                            "bucket": next_bucket,
                            "snoozed_until": None,
                            "version": thread.version + 1,
                            "updated_at": now,
                        }
                    )
                    self._save_work_thread(db, updated)
                    woken.append(updated)
            return woken

    def delete_work_thread(self, thread_id: UUID) -> None:
        with self.connect(write=True) as db:
            target = str(thread_id)
            exists = db.execute(
                "SELECT 1 FROM work_threads WHERE id = ?", (target,)
            ).fetchone()
            if not exists:
                raise StorageError("Work thread not found", 404)
            to_delete: list[str] = [target]
            frontier: list[str] = [target]
            while frontier:
                placeholders = ",".join("?" for _ in frontier)
                rows = db.execute(
                    f"SELECT id FROM work_threads WHERE parent_thread_id IN ({placeholders})",
                    frontier,
                ).fetchall()
                next_frontier = [r[0] for r in rows if r[0] not in to_delete]
                to_delete.extend(next_frontier)
                frontier = next_frontier
            placeholders = ",".join("?" for _ in to_delete)
            db.execute(
                f"DELETE FROM work_threads WHERE id IN ({placeholders})", to_delete
            )

    def upsert_work_pending_request(
        self, thread_id: UUID, pending: WorkPendingRequest
    ) -> WorkThread:
        with self.connect(write=True) as db:
            current = self._work_thread(db, thread_id)
            requests = list(current.pending_requests)
            for idx, item in enumerate(requests):
                if item.id == pending.id:
                    requests[idx] = pending
                    break
            else:
                requests.append(pending)
            now = utc_now()
            next_bucket: WorkBucket = (
                "default" if pending.status == "pending" else current.bucket
            )
            updated = current.model_copy(
                update={
                    "pending_requests": requests,
                    "run_status": "waiting"
                    if pending.status == "pending"
                    else current.run_status,
                    "bucket": next_bucket,
                    "snoozed_until": None
                    if next_bucket != "snoozed"
                    else current.snoozed_until,
                    "version": current.version + 1,
                    "updated_at": now,
                }
            )
            self._save_work_thread(db, updated)
            if pending.status == "pending":
                self._enqueue_work_thread_updated(
                    db,
                    updated,
                    event_id=uuid5(
                        pending.run_id or thread_id, f"work-pending:{pending.id}"
                    ),
                    trigger="pending_request",
                    run_status="waiting",
                    now=now,
                    message=pending.prompt,
                )
            return updated

    def respond_work_pending_request(
        self,
        thread_id: UUID,
        request_id: str,
        value: WorkPendingRequestResponse,
    ) -> WorkThread:
        with self.connect(write=True) as db:
            current = self._work_thread(db, thread_id)
            if (
                value.expected_version is not None
                and current.version != value.expected_version
            ):
                raise StorageError("Work thread changed; reload before saving", 409)
            now = utc_now()
            found = False
            requests: list[WorkPendingRequest] = []
            for item in current.pending_requests:
                if item.id == request_id:
                    found = True
                    if item.status == "answered":
                        return current
                    if item.status == "cancelled":
                        raise StorageError(
                            "This request is no longer waiting for an answer", 409
                        )
                    requests.append(
                        item.model_copy(
                            update={
                                "status": "answered",
                                "response": value.response,
                                "resolved_at": now,
                            }
                        )
                    )
                else:
                    requests.append(item)
            if not found:
                raise StorageError("Pending request not found", 404)
            still_pending = any(item.status == "pending" for item in requests)
            next_status: WorkRunStatus = (
                "waiting"
                if still_pending
                else (
                    "running" if current.run_status == "waiting" else current.run_status
                )
            )
            next_bucket: WorkBucket = (
                "working" if next_status == "running" else current.bucket
            )
            updated = current.model_copy(
                update={
                    "pending_requests": requests,
                    "run_status": next_status,
                    "bucket": next_bucket,
                    "snoozed_until": None
                    if next_bucket != "snoozed"
                    else current.snoozed_until,
                    "version": current.version + 1,
                    "updated_at": now,
                }
            )
            self._save_work_thread(db, updated)
            return updated

    @staticmethod
    def _save_work_run(db: sqlite3.Connection, run: WorkRun) -> None:
        db.execute(
            """INSERT INTO work_runs (
                id, machine_id, thread_id, client_request_id, ordinal, status, updated_at, data
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                status=excluded.status,
                updated_at=excluded.updated_at,
                data=excluded.data""",
            (
                str(run.id),
                str(run.machine_id),
                str(run.thread_id),
                run.client_request_id,
                run.ordinal,
                run.status,
                run.updated_at.isoformat(),
                run.model_dump_json(),
            ),
        )

    def list_work_runs(
        self,
        *,
        thread_id: UUID | None = None,
        active_only: bool = False,
        machine_id: UUID | None = None,
    ) -> list[WorkRun]:
        with self.connect() as db:
            clauses: list[str] = []
            params: list[str] = []
            if machine_id is not None:
                clauses.append("machine_id = ?")
                params.append(str(machine_id))
            if thread_id is not None:
                clauses.append("thread_id = ?")
                params.append(str(thread_id))
                order = "ordinal ASC"
            elif active_only:
                clauses.append(
                    "status IN ('queued', 'preparing', 'running', 'waiting')"
                )
                order = "updated_at ASC, ordinal ASC"
            else:
                order = "updated_at DESC"
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = db.execute(
                f"SELECT data FROM work_runs {where} ORDER BY {order}", params
            )
            return [WorkRun.model_validate_json(row[0]) for row in rows]

    def get_work_run(self, run_id: UUID) -> WorkRun:
        with self.connect() as db:
            row = db.execute(
                "SELECT data FROM work_runs WHERE id = ?", (str(run_id),)
            ).fetchone()
            if not row:
                raise StorageError("Work run not found", 404)
            return WorkRun.model_validate_json(row[0])

    def create_work_run(self, thread_id: UUID, value: WorkRunInput) -> WorkRun:
        with self.connect(write=True) as db:
            thread = self._work_thread(db, thread_id)
            if value.client_request_id:
                existing_row = db.execute(
                    "SELECT data FROM work_runs WHERE client_request_id = ?",
                    (value.client_request_id,),
                ).fetchone()
                if existing_row:
                    existing = WorkRun.model_validate_json(existing_row[0])
                    if existing.thread_id != thread_id:
                        raise StorageError(
                            "This request ID belongs to another Work thread", 409
                        )
                    return existing
            max_ord = db.execute(
                "SELECT COALESCE(MAX(ordinal), 0) FROM work_runs WHERE thread_id = ?",
                (str(thread_id),),
            ).fetchone()[0]
            now = utc_now()
            run_id = value.id or uuid4()
            if db.execute(
                "SELECT 1 FROM work_runs WHERE id = ?", (str(run_id),)
            ).fetchone():
                raise StorageError("Work run ID already exists", 409)
            run = WorkRun(
                id=run_id,
                thread_id=thread_id,
                machine_id=thread.machine_id,
                ordinal=int(max_ord) + 1,
                client_request_id=value.client_request_id,
                mode=value.mode,
                prompt=value.prompt,
                images=value.images,
                status="queued",
                version=1,
                created_at=now,
                updated_at=now,
            )
            self._save_work_run(db, run)
            # Sending a new turn moves a thread into Working unless it is already active.
            next_status = (
                thread.run_status
                if thread.run_status in {"preparing", "running", "waiting"}
                else "queued"
            )
            updated_thread = thread.model_copy(
                update={
                    "run_status": next_status,
                    "bucket": "working",
                    "snoozed_until": None,
                    "error": None,
                    "version": thread.version + 1,
                    "updated_at": now,
                }
            )
            self._save_work_thread(db, updated_thread)
            return run

    def _set_work_thread_active(
        self,
        db: sqlite3.Connection,
        thread: WorkThread,
        status: Literal["preparing", "running"],
        now: datetime,
    ) -> None:
        bucket = "working" if thread.bucket == "default" else thread.bucket
        self._save_work_thread(
            db,
            thread.model_copy(
                update={
                    "run_status": status,
                    "bucket": bucket,
                    "snoozed_until": thread.snoozed_until
                    if bucket == "snoozed"
                    else None,
                    "error": None,
                    "version": thread.version + 1,
                    "updated_at": now,
                }
            ),
        )

    def claim_work_run(self, value: WorkRunClaimInput) -> WorkRun | None:
        with self.connect(write=True) as db:
            now = utc_now()
            if value.lease_expires_at <= now:
                raise StorageError("The Work run lease must expire in the future", 422)
            cutoff = min(value.stale_before or now, now)
            # A thread must finish or reclaim its active turn before taking a follow-up.
            rows = db.execute(
                """WITH candidates AS (
                    SELECT id, ordinal, updated_at,
                        row_number() OVER (
                            PARTITION BY thread_id ORDER BY status = 'queued', ordinal, id
                        ) AS position
                    FROM work_runs
                    WHERE machine_id = ? AND status IN ('queued', 'preparing', 'running', 'waiting')
                )
                SELECT r.data FROM candidates AS c JOIN work_runs AS r ON r.id = c.id
                WHERE c.position = 1 ORDER BY c.ordinal, c.updated_at, c.id""",
                (str(value.machine_id),),
            )
            for row in rows:
                run = WorkRun.model_validate_json(row[0])
                if run.status == "queued" or (
                    run.lease_expires_at is not None and run.lease_expires_at <= cutoff
                ):
                    claimed = run.model_copy(
                        update={
                            "status": "preparing",
                            "owner_id": value.owner_id,
                            "lease_expires_at": value.lease_expires_at,
                            "version": run.version + 1,
                            "updated_at": now,
                        }
                    )
                    self._save_work_run(db, claimed)
                    thread = self._work_thread(db, run.thread_id)
                    self._set_work_thread_active(db, thread, "preparing", now)
                    return claimed
            return None

    def update_work_run(self, run_id: UUID, value: WorkRunUpdate) -> WorkRun:
        with self.connect(write=True) as db:
            row = db.execute(
                "SELECT data FROM work_runs WHERE id = ?", (str(run_id),)
            ).fetchone()
            if not row:
                raise StorageError("Work run not found", 404)
            current = WorkRun.model_validate_json(row[0])
            if value.machine_id is not None and current.machine_id != value.machine_id:
                raise StorageError("This Work run belongs to another computer", 409)
            if current.version != value.expected_version:
                raise StorageError("Work run changed; reload before saving", 409)
            now = utc_now()
            updates: dict[str, object] = {
                "status": value.status,
                "owner_id": value.owner_id,
                "lease_expires_at": value.lease_expires_at,
                "version": current.version + 1,
                "updated_at": now,
            }
            if "error" in value.model_fields_set:
                updates["error"] = value.error
            if "final_message" in value.model_fields_set:
                updates["final_message"] = value.final_message
            if value.wakeup_delivered is not None:
                updates["wakeup_delivered"] = value.wakeup_delivered
            updated = current.model_copy(update=updates)
            self._save_work_run(db, updated)
            if current.status != updated.status:
                thread = self._work_thread(db, updated.thread_id)
                if updated.status in {
                    "completed",
                    "failed",
                    "interrupted",
                    "cancelled",
                }:
                    has_other_active = db.execute(
                        "SELECT 1 FROM work_runs WHERE thread_id = ? AND id != ? "
                        "AND status IN ('queued', 'preparing', 'running', 'waiting') LIMIT 1",
                        (str(updated.thread_id), str(run_id)),
                    ).fetchone()
                    if not has_other_active:
                        keep_working = (
                            updated.status == "completed"
                            and thread.active_subagent_count > 0
                        )
                        next_bucket: WorkBucket = (
                            "working"
                            if keep_working
                            else (
                                "default"
                                if thread.bucket == "working"
                                else thread.bucket
                            )
                        )
                        updated_thread = thread.model_copy(
                            update={
                                "run_status": updated.status,
                                "bucket": next_bucket,
                                "snoozed_until": (
                                    None
                                    if next_bucket != "snoozed"
                                    else thread.snoozed_until
                                ),
                                "error": updated.error,
                                "version": thread.version + 1,
                                "updated_at": now,
                            }
                        )
                        self._save_work_thread(db, updated_thread)
                        thread = updated_thread
                    if not (
                        current.status == "queued"
                        and updated.mode == "steer"
                        and updated.status == "completed"
                    ):
                        self._enqueue_work_thread_updated(
                            db,
                            thread,
                            event_id=uuid5(run_id, "work-done"),
                            trigger="cancelled"
                            if updated.status == "interrupted"
                            else updated.status,
                            run_status=updated.status,
                            now=now,
                            message=updated.final_message or "",
                            error=updated.error,
                        )
                elif updated.status in {"preparing", "running"}:
                    self._set_work_thread_active(db, thread, updated.status, now)
            return updated

    def cancel_work_run(self, run_id: UUID) -> WorkRun:
        with self.connect(write=True) as db:
            row = db.execute(
                "SELECT data FROM work_runs WHERE id = ?", (str(run_id),)
            ).fetchone()
            if not row:
                raise StorageError("Work run not found", 404)
            current = WorkRun.model_validate_json(row[0])
            if current.status in {"completed", "failed", "interrupted", "cancelled"}:
                return current
            now = utc_now()
            updated = current.model_copy(
                update={
                    "status": "cancelled",
                    "owner_id": None,
                    "lease_expires_at": None,
                    "version": current.version + 1,
                    "updated_at": now,
                }
            )
            self._save_work_run(db, updated)
            thread = self._work_thread(db, current.thread_id)
            cancelled_pending = [
                req.model_copy(update={"status": "cancelled", "resolved_at": now})
                if req.status == "pending"
                else req
                for req in thread.pending_requests
            ]
            has_other_active = db.execute(
                "SELECT 1 FROM work_runs WHERE thread_id = ? AND id != ? "
                "AND status IN ('queued', 'preparing', 'running', 'waiting') LIMIT 1",
                (str(current.thread_id), str(run_id)),
            ).fetchone()
            next_bucket: WorkBucket = (
                "working"
                if has_other_active
                else ("default" if thread.bucket == "working" else thread.bucket)
            )
            updated_thread = thread.model_copy(
                update={
                    "run_status": thread.run_status
                    if has_other_active
                    else "cancelled",
                    "bucket": next_bucket,
                    "snoozed_until": None
                    if next_bucket != "snoozed"
                    else thread.snoozed_until,
                    "pending_requests": cancelled_pending,
                    "version": thread.version + 1,
                    "updated_at": now,
                }
            )
            self._save_work_thread(db, updated_thread)
            self._enqueue_work_thread_updated(
                db,
                updated_thread,
                event_id=uuid5(run_id, "work-done"),
                trigger="cancelled",
                run_status="cancelled",
                now=now,
            )
            return updated

    def append_work_activity(
        self, thread_id: UUID, items: list[WorkActivityInput]
    ) -> list[WorkActivityItem]:
        with self.connect(write=True) as db:
            self._work_thread(db, thread_id)
            saved: list[WorkActivityItem] = []
            max_pos_row = db.execute(
                "SELECT COALESCE(MAX(position), -1) FROM work_activity WHERE thread_id = ?",
                (str(thread_id),),
            ).fetchone()
            next_pos = int(max_pos_row[0]) + 1
            for item in items:
                existing = db.execute(
                    "SELECT data FROM work_activity WHERE id = ?", (item.id,)
                ).fetchone()
                if existing:
                    record = WorkActivityItem.model_validate_json(existing[0])
                    if record.thread_id != thread_id:
                        raise StorageError(
                            "Activity item ID belongs to another Work thread", 409
                        )
                    if (
                        record.kind == item.kind
                        and record.data.get("streaming") is True
                        and (record.text != item.text or record.data != item.data)
                    ):
                        record = record.model_copy(
                            update={"text": item.text, "data": item.data}
                        )
                        db.execute(
                            "UPDATE work_activity SET data = ? WHERE id = ?",
                            (record.model_dump_json(), record.id),
                        )
                    saved.append(record)
                    continue
                record = WorkActivityItem(
                    **item.model_dump(),
                    thread_id=thread_id,
                    position=next_pos,
                )
                next_pos += 1
                db.execute(
                    "INSERT INTO work_activity (id, thread_id, position, run_id, created_at, data) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        record.id,
                        str(thread_id),
                        record.position,
                        str(record.run_id) if record.run_id else None,
                        record.created_at.isoformat(),
                        record.model_dump_json(),
                    ),
                )
                saved.append(record)
            return saved

    def list_work_activity(
        self,
        thread_id: UUID,
        *,
        after_position: int = -1,
        before_position: int | None = None,
        tail: bool = False,
        limit: int = 200,
    ) -> list[WorkActivityItem]:
        with self.connect() as db:
            self._work_thread(db, thread_id)
            if before_position is not None:
                rows = db.execute(
                    "SELECT data FROM ("
                    "  SELECT position, data FROM work_activity "
                    "  WHERE thread_id = ? AND position < ? "
                    "  ORDER BY position DESC LIMIT ?"
                    ") ORDER BY position ASC",
                    (str(thread_id), before_position, limit),
                )
            elif tail and after_position < 0:
                rows = db.execute(
                    "SELECT data FROM ("
                    "  SELECT position, data FROM work_activity "
                    "  WHERE thread_id = ? "
                    "  ORDER BY position DESC LIMIT ?"
                    ") ORDER BY position ASC",
                    (str(thread_id), limit),
                )
            else:
                rows = db.execute(
                    "SELECT data FROM work_activity WHERE thread_id = ? AND position > ? "
                    "ORDER BY position ASC LIMIT ?",
                    (str(thread_id), after_position, limit),
                )
            return [WorkActivityItem.model_validate_json(row[0]) for row in rows]

    def list_work_harnesses(self) -> list[WorkHarnessConfig]:
        with self.connect() as db:
            return [
                WorkHarnessConfig.model_validate_json(row[0])
                for row in db.execute(
                    "SELECT data FROM work_harnesses ORDER BY harness"
                )
            ]

    def get_work_harness(self, harness: str) -> WorkHarnessConfig | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT data FROM work_harnesses WHERE harness = ?", (harness,)
            ).fetchone()
            return WorkHarnessConfig.model_validate_json(row[0]) if row else None

    def put_work_harness(
        self, harness: str, value: WorkHarnessConfigInput
    ) -> WorkHarnessConfig:
        with self.connect(write=True) as db:
            row = db.execute(
                "SELECT data FROM work_harnesses WHERE harness = ?", (harness,)
            ).fetchone()
            now = utc_now()
            if row:
                current = WorkHarnessConfig.model_validate_json(row[0])
                updated = WorkHarnessConfig(
                    harness=harness,
                    version=current.version + 1,
                    created_at=current.created_at,
                    updated_at=now,
                    **value.model_dump(),
                )
                db.execute(
                    "UPDATE work_harnesses SET updated_at = ?, data = ? WHERE harness = ?",
                    (now.isoformat(), updated.model_dump_json(), harness),
                )
                return updated
            created = WorkHarnessConfig(
                harness=harness,
                version=1,
                created_at=now,
                updated_at=now,
                **value.model_dump(),
            )
            db.execute(
                "INSERT INTO work_harnesses (harness, updated_at, data) VALUES (?, ?, ?)",
                (harness, now.isoformat(), created.model_dump_json()),
            )
            return created

    def delete_work_harness(self, harness: str) -> None:
        with self.connect(write=True) as db:
            db.execute("DELETE FROM work_harnesses WHERE harness = ?", (harness,))

    def get_work_settings(self) -> WorkSettings:
        with self.connect() as db:
            row = db.execute("SELECT data FROM work_settings WHERE id = 1").fetchone()
            return WorkSettings.model_validate_json(row[0]) if row else WorkSettings()

    def update_work_settings(self, value: WorkSettingsUpdate) -> WorkSettings:
        with self.connect(write=True) as db:
            row = db.execute("SELECT data FROM work_settings WHERE id = 1").fetchone()
            current = (
                WorkSettings.model_validate_json(row[0]) if row else WorkSettings()
            )
            now = utc_now()
            changes = value.model_dump(exclude_unset=True)
            changes = {k: v for k, v in changes.items() if v is not None}
            updated = current.model_copy(update={**changes, "updated_at": now})
            db.execute(
                """INSERT INTO work_settings (id, updated_at, data)
                VALUES (1, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    data = excluded.data""",
                (now.isoformat(), updated.model_dump_json()),
            )
            return updated

    def _read_work_sync_snapshot(
        self,
        db: sqlite3.Connection,
        machine_id: UUID,
        *,
        include_activity: bool = True,
    ) -> WorkSyncSnapshot:
        now = utc_now()
        machine_row = db.execute(
            "SELECT * FROM work_machines WHERE id = ?", (str(machine_id),)
        ).fetchone()
        machine = (
            self._read_work_machine(machine_row).with_effective_status(now)
            if machine_row
            else None
        )
        projects = [
            self._work_item_with_machine(WorkProject, row, now)
            for row in db.execute(
                """SELECT p.data, m.display_name, m.status, m.last_seen_at
                FROM work_projects AS p JOIN work_machines AS m ON m.id = p.machine_id
                WHERE p.machine_id = ? ORDER BY p.updated_at DESC, p.id""",
                (str(machine_id),),
            )
        ]
        threads = [
            self._work_item_with_machine(WorkThread, row, now)
            for row in db.execute(
                """SELECT t.data, m.display_name, m.status, m.last_seen_at
                FROM work_threads AS t JOIN work_machines AS m ON m.id = t.machine_id
                WHERE t.machine_id = ? ORDER BY t.updated_at DESC, t.id""",
                (str(machine_id),),
            )
        ]
        runs = [
            WorkRun.model_validate_json(row[0])
            for row in db.execute(
                "SELECT data FROM work_runs WHERE machine_id = ? "
                "ORDER BY thread_id, ordinal ASC, id",
                (str(machine_id),),
            )
        ]
        activity: list[WorkActivityItem] = []
        if include_activity and threads:
            activity = [
                WorkActivityItem.model_validate_json(row[0])
                for row in db.execute(
                    """SELECT a.data
                    FROM work_activity AS a
                    JOIN work_threads AS t ON t.id = a.thread_id
                    WHERE t.machine_id = ?
                    ORDER BY a.thread_id, a.position ASC""",
                    (str(machine_id),),
                )
            ]
        settings_row = db.execute(
            "SELECT data FROM work_settings WHERE id = 1"
        ).fetchone()
        settings = (
            WorkSettings.model_validate_json(settings_row[0])
            if settings_row
            else WorkSettings()
        )
        return WorkSyncSnapshot(
            machine=machine,
            projects=projects,
            threads=threads,
            runs=runs,
            activity=activity,
            settings=settings,
            snapshot_at=now,
        )

    def get_work_sync_snapshot(
        self, machine_id: UUID, *, include_activity: bool = True
    ) -> WorkSyncSnapshot:
        with self.connect() as db:
            return self._read_work_sync_snapshot(
                db, machine_id, include_activity=include_activity
            )

    def sync_work_machine(self, value: WorkSyncRequest) -> WorkSyncResponse:
        active_statuses = {"queued", "preparing", "running", "waiting"}
        terminal_statuses = {"completed", "failed", "interrupted", "cancelled"}
        with self.connect(write=True) as db:
            self._work_machine(db, value.machine_id)
            project_id_map: dict[UUID, UUID] = {}
            synced_project_ids: list[UUID] = []

            for proj in value.projects:
                existing_row = db.execute(
                    """SELECT p.data, m.display_name, m.status, m.last_seen_at
                    FROM work_projects AS p JOIN work_machines AS m ON m.id = p.machine_id
                    WHERE p.id = ?""",
                    (str(proj.id),),
                ).fetchone()
                if existing_row is not None:
                    existing = self._work_item_with_machine(
                        WorkProject, existing_row, utc_now()
                    )
                    if existing.machine_id != value.machine_id:
                        raise StorageError(
                            "Work project belongs to another computer", 409
                        )
                    target_id = existing.id
                    if proj.updated_at > existing.updated_at:
                        path_conflict = (
                            proj.root_path != existing.root_path
                            and db.execute(
                                "SELECT 1 FROM work_projects "
                                "WHERE machine_id = ? AND root_path = ? AND id != ?",
                                (
                                    str(value.machine_id),
                                    proj.root_path,
                                    str(existing.id),
                                ),
                            ).fetchone()
                        )
                        updated = existing.model_copy(
                            update={
                                "title": proj.title,
                                "root_path": (
                                    existing.root_path
                                    if path_conflict
                                    else proj.root_path
                                ),
                                "version": existing.version + 1,
                                "updated_at": proj.updated_at,
                            }
                        )
                        db.execute(
                            "UPDATE work_projects SET root_path = ?, updated_at = ?, data = ? WHERE id = ?",
                            (
                                updated.root_path,
                                updated.updated_at.isoformat(),
                                updated.model_dump_json(
                                    exclude={"machine_name", "machine_online"}
                                ),
                                str(existing.id),
                            ),
                        )
                else:
                    by_path = db.execute(
                        """SELECT p.data, m.display_name, m.status, m.last_seen_at
                        FROM work_projects AS p JOIN work_machines AS m ON m.id = p.machine_id
                        WHERE p.machine_id = ? AND p.root_path = ?""",
                        (str(value.machine_id), proj.root_path),
                    ).fetchone()
                    if by_path is not None:
                        existing = self._work_item_with_machine(
                            WorkProject, by_path, utc_now()
                        )
                        target_id = existing.id
                        if proj.updated_at > existing.updated_at:
                            updated = existing.model_copy(
                                update={
                                    "title": proj.title,
                                    "version": existing.version + 1,
                                    "updated_at": proj.updated_at,
                                }
                            )
                            db.execute(
                                "UPDATE work_projects SET updated_at = ?, data = ? WHERE id = ?",
                                (
                                    updated.updated_at.isoformat(),
                                    updated.model_dump_json(
                                        exclude={"machine_name", "machine_online"}
                                    ),
                                    str(existing.id),
                                ),
                            )
                    else:
                        target_id = proj.id
                        created = WorkProject(
                            id=proj.id,
                            machine_id=value.machine_id,
                            title=proj.title,
                            root_path=proj.root_path,
                            version=1,
                            created_at=proj.created_at,
                            updated_at=proj.updated_at,
                        )
                        db.execute(
                            "INSERT INTO work_projects (id, machine_id, root_path, updated_at, data) "
                            "VALUES (?, ?, ?, ?, ?)",
                            (
                                str(created.id),
                                str(value.machine_id),
                                created.root_path,
                                created.updated_at.isoformat(),
                                created.model_dump_json(
                                    exclude={"machine_name", "machine_online"}
                                ),
                            ),
                        )
                project_id_map[proj.id] = target_id
                if target_id not in synced_project_ids:
                    synced_project_ids.append(target_id)

            incoming_max_ordinal: dict[UUID, int] = {}
            for run in value.runs:
                prev_ord = incoming_max_ordinal.get(run.thread_id, 0)
                if run.ordinal > prev_ord:
                    incoming_max_ordinal[run.thread_id] = run.ordinal

            thread_id_map: dict[UUID, UUID] = {}
            synced_thread_ids: list[UUID] = []

            for thread in sorted(
                value.threads,
                key=lambda item: (item.subagent_depth, item.created_at, str(item.id)),
            ):
                resolved_project_id = project_id_map.get(
                    thread.project_id, thread.project_id
                )
                resolved_parent_id = (
                    thread_id_map.get(thread.parent_thread_id, thread.parent_thread_id)
                    if thread.parent_thread_id is not None
                    else None
                )
                project = self._work_project(db, resolved_project_id)
                if project.machine_id != value.machine_id:
                    raise StorageError("Work project belongs to another computer", 409)
                existing_row = db.execute(
                    """SELECT t.data, m.display_name, m.status, m.last_seen_at
                    FROM work_threads AS t JOIN work_machines AS m ON m.id = t.machine_id
                    WHERE t.id = ?""",
                    (str(thread.id),),
                ).fetchone()
                if existing_row is None and thread.client_request_id:
                    existing_row = db.execute(
                        """SELECT t.data, m.display_name, m.status, m.last_seen_at
                        FROM work_threads AS t JOIN work_machines AS m ON m.id = t.machine_id
                        WHERE t.client_request_id = ?""",
                        (thread.client_request_id,),
                    ).fetchone()
                if existing_row is not None:
                    existing = self._work_item_with_machine(
                        WorkThread, existing_row, utc_now()
                    )
                    if existing.machine_id != value.machine_id:
                        raise StorageError(
                            "Work thread belongs to another computer", 409
                        )
                    target_thread_id = existing.id
                    existing_max_ord = int(
                        db.execute(
                            "SELECT COALESCE(MAX(ordinal), 0) FROM work_runs WHERE thread_id = ?",
                            (str(existing.id),),
                        ).fetchone()[0]
                    )
                    has_newer_run = (
                        incoming_max_ordinal.get(thread.id, 0) > existing_max_ord
                    )
                    if thread.updated_at > existing.updated_at or has_newer_run:
                        updated = existing.model_copy(
                            update={
                                "project_id": resolved_project_id,
                                "title": thread.title,
                                "harness": thread.harness,
                                "model": thread.model,
                                "model_options": thread.model_options,
                                "run_status": thread.run_status,
                                "bucket": thread.bucket,
                                "snoozed_until": thread.snoozed_until,
                                "harness_session_id": (
                                    thread.harness_session_id
                                    if thread.harness_session_id is not None
                                    else existing.harness_session_id
                                ),
                                "pending_requests": thread.pending_requests,
                                "error": thread.error,
                                "version": existing.version + 1,
                                "updated_at": max(
                                    existing.updated_at, thread.updated_at
                                ),
                            }
                        )
                        self._save_work_thread(db, updated)
                    elif (
                        existing.harness_session_id is None
                        and thread.harness_session_id is not None
                    ):
                        updated = existing.model_copy(
                            update={
                                "harness_session_id": thread.harness_session_id,
                                "version": existing.version + 1,
                            }
                        )
                        self._save_work_thread(db, updated)
                else:
                    target_thread_id = thread.id
                    created = WorkThread(
                        id=thread.id,
                        client_request_id=thread.client_request_id,
                        project_id=resolved_project_id,
                        machine_id=value.machine_id,
                        title=thread.title,
                        harness=thread.harness,
                        model=thread.model,
                        model_options=thread.model_options,
                        run_status=thread.run_status,
                        bucket=thread.bucket,
                        snoozed_until=thread.snoozed_until,
                        origin_agent_key=thread.origin_agent_key,
                        origin_conversation_id=thread.origin_conversation_id,
                        origin_run_id=thread.origin_run_id,
                        origin_participant_id=thread.origin_participant_id,
                        parent_thread_id=resolved_parent_id,
                        parent_run_id=thread.parent_run_id,
                        subagent_role=thread.subagent_role,
                        subagent_depth=thread.subagent_depth,
                        harness_session_id=thread.harness_session_id,
                        pending_requests=thread.pending_requests,
                        error=thread.error,
                        version=1,
                        created_at=thread.created_at,
                        updated_at=thread.updated_at,
                    )
                    self._save_work_thread(db, created)
                thread_id_map[thread.id] = target_thread_id
                if target_thread_id not in synced_thread_ids:
                    synced_thread_ids.append(target_thread_id)

            synced_run_ids: list[UUID] = []
            sorted_runs = sorted(
                value.runs,
                key=lambda item: (str(item.thread_id), item.ordinal, item.created_at),
            )
            for run in sorted_runs:
                resolved_thread_id = thread_id_map.get(run.thread_id, run.thread_id)
                owner_thread = self._work_thread(db, resolved_thread_id)
                if owner_thread.machine_id != value.machine_id:
                    raise StorageError("Work thread belongs to another computer", 409)
                existing_run_row = db.execute(
                    "SELECT data FROM work_runs WHERE id = ?", (str(run.id),)
                ).fetchone()
                if existing_run_row is None and run.client_request_id:
                    existing_run_row = db.execute(
                        "SELECT data FROM work_runs WHERE client_request_id = ?",
                        (run.client_request_id,),
                    ).fetchone()
                if existing_run_row is not None:
                    existing_run = WorkRun.model_validate_json(existing_run_row[0])
                    if (
                        existing_run.machine_id != value.machine_id
                        or existing_run.thread_id != resolved_thread_id
                    ):
                        raise StorageError(
                            "Work run belongs to another thread or computer", 409
                        )
                    target_run_id = existing_run.id
                    should_update = run.updated_at > existing_run.updated_at or (
                        existing_run.status in active_statuses
                        and run.status in terminal_statuses
                    )
                    if should_update:
                        updated_run = existing_run.model_copy(
                            update={
                                "status": run.status,
                                "owner_id": None,
                                "lease_expires_at": None,
                                "error": run.error,
                                "final_message": run.final_message,
                                "wakeup_delivered": (
                                    existing_run.wakeup_delivered
                                    or run.wakeup_delivered
                                ),
                                "version": existing_run.version + 1,
                                "updated_at": max(
                                    existing_run.updated_at, run.updated_at
                                ),
                            }
                        )
                        self._save_work_run(db, updated_run)
                else:
                    target_run_id = run.id
                    ordinal_taken = db.execute(
                        "SELECT 1 FROM work_runs WHERE thread_id = ? AND ordinal = ?",
                        (str(resolved_thread_id), run.ordinal),
                    ).fetchone()
                    if ordinal_taken:
                        max_ord = int(
                            db.execute(
                                "SELECT COALESCE(MAX(ordinal), 0) FROM work_runs WHERE thread_id = ?",
                                (str(resolved_thread_id),),
                            ).fetchone()[0]
                        )
                        ordinal = max_ord + 1
                    else:
                        ordinal = run.ordinal
                    created_run = WorkRun(
                        id=run.id,
                        thread_id=resolved_thread_id,
                        machine_id=value.machine_id,
                        ordinal=ordinal,
                        client_request_id=run.client_request_id,
                        mode=run.mode,
                        prompt=run.prompt,
                        images=run.images,
                        status=run.status,
                        owner_id=None,
                        lease_expires_at=None,
                        error=run.error,
                        final_message=run.final_message,
                        wakeup_delivered=run.wakeup_delivered,
                        version=1,
                        created_at=run.created_at,
                        updated_at=run.updated_at,
                    )
                    self._save_work_run(db, created_run)
                if target_run_id not in synced_run_ids:
                    synced_run_ids.append(target_run_id)

            synced_activity_count = 0
            activity_by_thread: dict[
                UUID, list[tuple[int, int, WorkSyncActivityInput]]
            ] = {}
            for idx, item in enumerate(value.activity):
                resolved_thread_id = thread_id_map.get(item.thread_id, item.thread_id)
                order_key = item.position if item.position is not None else idx
                activity_by_thread.setdefault(resolved_thread_id, []).append(
                    (order_key, idx, item)
                )
            for resolved_thread_id, entries in activity_by_thread.items():
                owner_thread = self._work_thread(db, resolved_thread_id)
                if owner_thread.machine_id != value.machine_id:
                    raise StorageError("Work thread belongs to another computer", 409)
                max_pos_row = db.execute(
                    "SELECT COALESCE(MAX(position), -1) FROM work_activity WHERE thread_id = ?",
                    (str(resolved_thread_id),),
                ).fetchone()
                next_pos = int(max_pos_row[0]) + 1
                entries.sort(key=lambda entry: (entry[0], entry[1]))
                for _, _, item in entries:
                    existing_act = db.execute(
                        "SELECT data FROM work_activity WHERE id = ?", (item.id,)
                    ).fetchone()
                    if existing_act is not None:
                        record = WorkActivityItem.model_validate_json(existing_act[0])
                        if record.thread_id != resolved_thread_id:
                            raise StorageError(
                                "Activity item ID belongs to another Work thread", 409
                            )
                        if record.data.get("streaming") is True and (
                            record.text != item.text or record.data != item.data
                        ):
                            updated_act = record.model_copy(
                                update={"text": item.text, "data": item.data}
                            )
                            db.execute(
                                "UPDATE work_activity SET data = ? WHERE id = ?",
                                (updated_act.model_dump_json(), updated_act.id),
                            )
                            synced_activity_count += 1
                        continue
                    record = WorkActivityItem(
                        id=item.id,
                        run_id=item.run_id,
                        kind=item.kind,
                        text=item.text,
                        data=item.data,
                        created_at=item.created_at,
                        thread_id=resolved_thread_id,
                        position=next_pos,
                    )
                    next_pos += 1
                    db.execute(
                        "INSERT INTO work_activity (id, thread_id, position, run_id, created_at, data) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            record.id,
                            str(resolved_thread_id),
                            record.position,
                            str(record.run_id) if record.run_id else None,
                            record.created_at.isoformat(),
                            record.model_dump_json(),
                        ),
                    )
                    synced_activity_count += 1

            protected_threads = set(synced_thread_ids)
            protected_projects = set(synced_project_ids)
            deleted_thread_ids: list[UUID] = []
            for tid in value.deleted_thread_ids:
                resolved_tid = thread_id_map.get(tid, tid)
                if resolved_tid in protected_threads:
                    continue
                row = db.execute(
                    "SELECT machine_id FROM work_threads WHERE id = ?",
                    (str(resolved_tid),),
                ).fetchone()
                if row is None:
                    continue
                if UUID(row[0]) != value.machine_id:
                    raise StorageError("Work thread belongs to another computer", 409)
                db.execute(
                    "DELETE FROM work_threads WHERE id = ? AND machine_id = ?",
                    (str(resolved_tid), str(value.machine_id)),
                )
                deleted_thread_ids.append(resolved_tid)

            deleted_project_ids: list[UUID] = []
            for pid in value.deleted_project_ids:
                resolved_pid = project_id_map.get(pid, pid)
                if resolved_pid in protected_projects:
                    continue
                row = db.execute(
                    "SELECT machine_id FROM work_projects WHERE id = ?",
                    (str(resolved_pid),),
                ).fetchone()
                if row is None:
                    continue
                if UUID(row[0]) != value.machine_id:
                    raise StorageError("Work project belongs to another computer", 409)
                db.execute(
                    "DELETE FROM work_threads WHERE project_id = ?",
                    (str(resolved_pid),),
                )
                db.execute(
                    "DELETE FROM work_projects WHERE id = ? AND machine_id = ?",
                    (str(resolved_pid), str(value.machine_id)),
                )
                deleted_project_ids.append(resolved_pid)

            if value.settings is not None and value.settings.updated_at is not None:
                settings_row = db.execute(
                    "SELECT data FROM work_settings WHERE id = 1"
                ).fetchone()
                current_settings = (
                    WorkSettings.model_validate_json(settings_row[0])
                    if settings_row
                    else WorkSettings()
                )
                if (
                    current_settings.updated_at is None
                    or value.settings.updated_at > current_settings.updated_at
                ):
                    db.execute(
                        """INSERT INTO work_settings (id, updated_at, data)
                        VALUES (1, ?, ?)
                        ON CONFLICT(id) DO UPDATE SET
                            updated_at = excluded.updated_at,
                            data = excluded.data""",
                        (
                            value.settings.updated_at.isoformat(),
                            value.settings.model_dump_json(),
                        ),
                    )

            return WorkSyncResponse(
                project_id_map=project_id_map,
                thread_id_map=thread_id_map,
                synced_project_ids=synced_project_ids,
                synced_thread_ids=synced_thread_ids,
                synced_run_ids=synced_run_ids,
                synced_activity_count=synced_activity_count,
                deleted_thread_ids=deleted_thread_ids,
                deleted_project_ids=deleted_project_ids,
            )

    def import_work_sync_snapshot(
        self, value: WorkSyncImportRequest
    ) -> WorkSyncSnapshot:
        snap = value.snapshot
        preserve_projects = {str(pid) for pid in value.preserve_project_ids}
        preserve_threads = {str(tid) for tid in value.preserve_thread_ids}
        with self.connect(write=True) as db:
            if snap.machine is not None:
                self._save_work_machine(db, snap.machine)
                machine_id: UUID | None = snap.machine.id
            elif snap.projects:
                machine_id = snap.projects[0].machine_id
            else:
                machine_id = None

            if machine_id is not None:
                snap_project_ids = {str(p.id) for p in snap.projects}
                snap_thread_ids = {str(t.id) for t in snap.threads}

                for proj in snap.projects:
                    if str(proj.id) in preserve_projects:
                        continue
                    stale = db.execute(
                        "SELECT id FROM work_projects "
                        "WHERE machine_id = ? AND root_path = ? AND id != ?",
                        (str(machine_id), proj.root_path, str(proj.id)),
                    ).fetchone()
                    if stale is not None and stale[0] in preserve_projects:
                        continue
                    stale_id = stale[0] if stale is not None else None
                    if stale_id is not None:
                        db.execute(
                            "UPDATE work_projects SET root_path = ? WHERE id = ?",
                            (f"__sync_remap__:{stale_id}", stale_id),
                        )
                    db.execute(
                        """INSERT INTO work_projects (id, machine_id, root_path, updated_at, data)
                        VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(id) DO UPDATE SET
                            root_path = excluded.root_path,
                            updated_at = excluded.updated_at,
                            data = excluded.data""",
                        (
                            str(proj.id),
                            str(proj.machine_id),
                            proj.root_path,
                            proj.updated_at.isoformat(),
                            proj.model_dump_json(
                                exclude={"machine_name", "machine_online"}
                            ),
                        ),
                    )
                    if stale_id is not None:
                        db.execute(
                            "UPDATE work_threads SET project_id = ?, "
                            "data = json_set(data, '$.project_id', ?) WHERE project_id = ?",
                            (str(proj.id), str(proj.id), stale_id),
                        )
                        db.execute(
                            "DELETE FROM work_projects WHERE id = ?", (stale_id,)
                        )

                for thread in snap.threads:
                    if str(thread.id) in preserve_threads:
                        continue
                    self._save_work_thread(db, thread)

                for run in snap.runs:
                    if str(run.thread_id) in preserve_threads:
                        continue
                    self._save_work_run(db, run)

                for item in snap.activity:
                    if str(item.thread_id) in preserve_threads:
                        continue
                    db.execute(
                        """INSERT INTO work_activity (id, thread_id, position, run_id, created_at, data)
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(id) DO UPDATE SET
                            position = excluded.position,
                            run_id = excluded.run_id,
                            data = excluded.data""",
                        (
                            item.id,
                            str(item.thread_id),
                            item.position,
                            str(item.run_id) if item.run_id else None,
                            item.created_at.isoformat(),
                            item.model_dump_json(),
                        ),
                    )

                # Prune mirrored threads/projects removed on the server unless preserved.
                local_threads = [
                    r[0]
                    for r in db.execute(
                        "SELECT id FROM work_threads WHERE machine_id = ?",
                        (str(machine_id),),
                    ).fetchall()
                ]
                for tid in local_threads:
                    if tid not in snap_thread_ids and tid not in preserve_threads:
                        db.execute("DELETE FROM work_threads WHERE id = ?", (tid,))

                local_projects = [
                    r[0]
                    for r in db.execute(
                        "SELECT id FROM work_projects WHERE machine_id = ?",
                        (str(machine_id),),
                    ).fetchall()
                ]
                for pid in local_projects:
                    if pid in snap_project_ids or pid in preserve_projects:
                        continue
                    still_used = db.execute(
                        "SELECT 1 FROM work_threads WHERE project_id = ? LIMIT 1",
                        (pid,),
                    ).fetchone()
                    if not still_used:
                        db.execute("DELETE FROM work_projects WHERE id = ?", (pid,))

            if snap.settings.updated_at is not None:
                settings_row = db.execute(
                    "SELECT data FROM work_settings WHERE id = 1"
                ).fetchone()
                current_settings = (
                    WorkSettings.model_validate_json(settings_row[0])
                    if settings_row
                    else WorkSettings()
                )
                if (
                    current_settings.updated_at is None
                    or snap.settings.updated_at >= current_settings.updated_at
                ):
                    db.execute(
                        """INSERT INTO work_settings (id, updated_at, data)
                        VALUES (1, ?, ?)
                        ON CONFLICT(id) DO UPDATE SET
                            updated_at = excluded.updated_at,
                            data = excluded.data""",
                        (
                            snap.settings.updated_at.isoformat(),
                            snap.settings.model_dump_json(),
                        ),
                    )

            if machine_id is None:
                return snap
            return self._read_work_sync_snapshot(db, machine_id, include_activity=True)

    def get_user_profile(self) -> UserProfile:
        with self.connect() as db:
            row = db.execute("SELECT data FROM user_profile WHERE id = 1").fetchone()
            return UserProfile.model_validate_json(row[0]) if row else UserProfile()

    def update_user_profile(self, value: UserProfileUpdate) -> UserProfile:
        with self.connect(write=True) as db:
            row = db.execute("SELECT data FROM user_profile WHERE id = 1").fetchone()
            current = UserProfile.model_validate_json(row[0]) if row else UserProfile()
            if current.version != value.expected_version:
                raise StorageError("Profile changed; reload before saving", 409)
            now = utc_now()
            updated = current.model_copy(
                update={
                    "display_name": value.display_name or current.display_name,
                    "pet": (
                        None
                        if value.clear_pet
                        else (
                            self._ready_pet_ref(db, value.pet)
                            if value.pet is not None
                            else current.pet
                        )
                    ),
                    "version": current.version + 1,
                    "updated_at": now,
                }
            )
            db.execute(
                """INSERT INTO user_profile (id, updated_at, data) VALUES (1, ?, ?)
                ON CONFLICT(id) DO UPDATE SET updated_at=excluded.updated_at, data=excluded.data""",
                (now.isoformat(), updated.model_dump_json()),
            )
            return updated

    # ── Owner Authentication & Sessions ──────────────────────────────────────

    _OWNER_SESSION_FIELDS = "id, label, client_ip, created_at, last_used_at, expires_at, revoked_at, kind, machine_id"

    @staticmethod
    def _revoke_owner_sessions(
        db: sqlite3.Connection,
        now: datetime,
        criteria: str,
        params: tuple[str | None, ...] = (),
    ) -> OwnerSessionsRevoked:
        where = f"WHERE revoked_at IS NULL {criteria}"
        machines = db.execute(
            f"""SELECT DISTINCT machine_id FROM owner_sessions
            {where} AND kind = 'work_device' AND machine_id IS NOT NULL""",
            params,
        ).fetchall()
        cursor = db.execute(
            f"UPDATE owner_sessions SET revoked_at = ? {where}",
            (now.isoformat(), *params),
        )
        db.executemany(
            """UPDATE work_machines SET status = 'offline', updated_at = ?, version = version + 1
            WHERE id = ? AND status = 'online'""",
            [(now.isoformat(), row[0]) for row in machines],
        )
        return OwnerSessionsRevoked(revoked=cursor.rowcount)

    def get_owner_auth_status(self) -> OwnerAuthRecord:
        with self.connect() as db:
            row = db.execute(
                """SELECT created_at, updated_at, password_updated_at
                FROM owner_auth WHERE id = 1"""
            ).fetchone()
            if not row:
                return OwnerAuthRecord(configured=False)
            return OwnerAuthRecord(
                configured=True,
                created_at=datetime.fromisoformat(row[0]),
                updated_at=datetime.fromisoformat(row[1]),
                password_updated_at=datetime.fromisoformat(row[2]),
            )

    def set_owner_password(self, value: OwnerPasswordUpdate) -> OwnerAuthRecord:
        with self.connect(write=True) as db:
            row = db.execute(
                "SELECT password_hash, created_at FROM owner_auth WHERE id = 1"
            ).fetchone()
            if row and value.fail_if_configured:
                raise StorageError(
                    "An owner password is already set. Change it instead.",
                    409,
                    "owner_auth_already_configured",
                )
            if value.require_current:
                if not row:
                    raise StorageError(
                        "Remote sign-in isn't set up yet.",
                        403,
                        "auth_not_configured",
                    )
                if not value.current_password or not verify_password(
                    value.current_password, row[0]
                ):
                    raise StorageError(
                        "Current password is incorrect.",
                        401,
                        "invalid_credentials",
                    )
            elif (
                row
                and value.current_password is not None
                and not verify_password(value.current_password, row[0])
            ):
                raise StorageError(
                    "Current password is incorrect.",
                    401,
                    "invalid_credentials",
                )

            pw_hash = hash_password(value.password)
            now = utc_now()
            created_at = datetime.fromisoformat(row[1]) if row else now
            db.execute(
                """INSERT INTO owner_auth
                    (id, password_hash, created_at, updated_at, password_updated_at)
                VALUES (1, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    password_hash = excluded.password_hash,
                    updated_at = excluded.updated_at,
                    password_updated_at = excluded.password_updated_at""",
                (
                    pw_hash,
                    created_at.isoformat(),
                    now.isoformat(),
                    now.isoformat(),
                ),
            )
            if value.revoke_other_sessions:
                self._revoke_owner_sessions(
                    db,
                    now,
                    "AND (kind = 'work_device' OR id IS NOT ?)",
                    (str(value.keep_session_id) if value.keep_session_id else None,),
                )
            return OwnerAuthRecord(
                configured=True,
                created_at=created_at,
                updated_at=now,
                password_updated_at=now,
            )

    def delete_owner_password(self) -> OwnerSessionsRevoked:
        with self.connect(write=True) as db:
            db.execute("DELETE FROM owner_auth WHERE id = 1")
            return self._revoke_owner_sessions(db, utc_now(), "")

    def verify_owner_password(self, password: str) -> OwnerPasswordVerifyResult:
        with self.connect() as db:
            row = db.execute(
                "SELECT password_hash FROM owner_auth WHERE id = 1"
            ).fetchone()
            if not row:
                return OwnerPasswordVerifyResult(valid=False, configured=False)
            return OwnerPasswordVerifyResult(
                valid=verify_password(password, row[0]),
                configured=True,
            )

    def create_owner_session(self, value: OwnerSessionInput) -> OwnerSession:
        with self.connect(write=True) as db:
            now = utc_now()
            if value.machine_id is not None:
                self._work_machine(db, value.machine_id)
            session = OwnerSession(
                id=uuid4(),
                label=value.label.strip() or "Remote browser",
                client_ip=(value.client_ip or "").strip() or None,
                created_at=now,
                last_used_at=now,
                expires_at=value.expires_at.astimezone(UTC)
                if value.expires_at
                else None,
                kind=value.kind,
                machine_id=value.machine_id,
            )
            db.execute(
                """INSERT INTO owner_sessions
                    (id, token_hash, label, client_ip, created_at, last_used_at, expires_at, kind, machine_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    str(session.id),
                    value.token_hash,
                    session.label,
                    session.client_ip,
                    now.isoformat(),
                    now.isoformat(),
                    session.expires_at.isoformat() if session.expires_at else None,
                    session.kind,
                    str(session.machine_id) if session.machine_id else None,
                ),
            )
            return session

    def resolve_owner_session(
        self,
        token_hash: str,
        *,
        touch: bool = True,
        extend_ttl_seconds: int | None = None,
    ) -> OwnerSession | None:
        if not token_hash:
            return None
        now = utc_now()
        with self.connect() as db:
            session = self._active_owner_session(db, token_hash, now)
        touch_interval = timedelta(minutes=15)
        if session is None or not touch or now - session.last_used_at < touch_interval:
            return session

        with self.connect(write=True) as db:
            now = utc_now()
            session = self._active_owner_session(db, token_hash, now)
            if session is None or now - session.last_used_at < touch_interval:
                return session
            if extend_ttl_seconds is not None and session.kind in {
                "browser",
                "mobile_device",
            }:
                candidate = now + timedelta(seconds=extend_ttl_seconds)
                new_expires = (
                    max(session.expires_at, candidate)
                    if session.kind == "mobile_device"
                    and session.expires_at is not None
                    else candidate
                )
            else:
                new_expires = session.expires_at
            db.execute(
                "UPDATE owner_sessions SET last_used_at = ?, expires_at = ? WHERE id = ?",
                (
                    now.isoformat(),
                    new_expires.isoformat() if new_expires else None,
                    str(session.id),
                ),
            )
            return session.model_copy(
                update={"last_used_at": now, "expires_at": new_expires}
            )

    @classmethod
    def _active_owner_session(
        cls, db: sqlite3.Connection, token_hash: str, now: datetime
    ) -> OwnerSession | None:
        row = db.execute(
            f"""SELECT {cls._OWNER_SESSION_FIELDS} FROM owner_sessions
            WHERE token_hash = ? AND revoked_at IS NULL""",
            (token_hash,),
        ).fetchone()
        if row is None:
            return None
        session = OwnerSession.model_validate(dict(row))
        if session.expires_at is not None and session.expires_at <= now:
            return None
        return session

    def list_owner_sessions(
        self,
        *,
        kind: OwnerSessionKind | None = None,
        machine_id: UUID | None = None,
    ) -> list[OwnerSession]:
        now = utc_now()
        clauses = ["revoked_at IS NULL"]
        params: list[str] = []
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        if machine_id is not None:
            clauses.append("machine_id = ?")
            params.append(str(machine_id))
        with self.connect() as db:
            rows = db.execute(
                f"""SELECT {self._OWNER_SESSION_FIELDS}
                FROM owner_sessions
                WHERE {" AND ".join(clauses)}
                ORDER BY last_used_at DESC, created_at DESC""",
                params,
            )
            sessions = (OwnerSession.model_validate(dict(row)) for row in rows)
            return [
                session
                for session in sessions
                if session.expires_at is None or session.expires_at > now
            ]

    def revoke_owner_session(self, session_id: UUID) -> bool:
        with self.connect(write=True) as db:
            return bool(
                self._revoke_owner_sessions(
                    db, utc_now(), "AND id = ?", (str(session_id),)
                ).revoked
            )

    def revoke_work_machine_sessions(self, machine_id: UUID) -> OwnerSessionsRevoked:
        with self.connect(write=True) as db:
            return self._revoke_owner_sessions(
                db,
                utc_now(),
                "AND kind = 'work_device' AND machine_id = ?",
                (str(machine_id),),
            )

    def revoke_all_owner_sessions(
        self, *, except_session_id: UUID | None = None
    ) -> OwnerSessionsRevoked:
        with self.connect(write=True) as db:
            if except_session_id is not None:
                return self._revoke_owner_sessions(
                    db, utc_now(), "AND id != ?", (str(except_session_id),)
                )
            return self._revoke_owner_sessions(db, utc_now(), "")

    # ── Remote Access Settings ───────────────────────────────────────────────

    def get_remote_access_settings(self) -> RemoteAccessSettings:
        with self.connect() as db:
            row = db.execute(
                "SELECT data FROM remote_access_settings WHERE id = 1"
            ).fetchone()
            return (
                RemoteAccessSettings.model_validate_json(row[0])
                if row
                else RemoteAccessSettings()
            )

    def update_remote_access_settings(
        self, value: RemoteAccessSettingsUpdate
    ) -> RemoteAccessSettings:
        with self.connect(write=True) as db:
            row = db.execute(
                "SELECT data FROM remote_access_settings WHERE id = 1"
            ).fetchone()
            current = (
                RemoteAccessSettings.model_validate_json(row[0])
                if row
                else RemoteAccessSettings()
            )
            now = utc_now()
            updated = current.model_copy(
                update={
                    "public_url": (
                        None
                        if value.clear_public_url
                        else (
                            value.public_url
                            if value.public_url is not None
                            else current.public_url
                        )
                    ),
                    "tailnet_url": (
                        None
                        if value.clear_tailnet_url
                        else (
                            value.tailnet_url
                            if value.tailnet_url is not None
                            else current.tailnet_url
                        )
                    ),
                    "provider": (
                        None
                        if value.clear_provider
                        else (
                            value.provider
                            if value.provider is not None
                            else current.provider
                        )
                    ),
                    "tailscale_serve_enabled": (
                        value.tailscale_serve_enabled
                        if value.tailscale_serve_enabled is not None
                        else current.tailscale_serve_enabled
                    ),
                    "tailscale_funnel_enabled": (
                        value.tailscale_funnel_enabled
                        if value.tailscale_funnel_enabled is not None
                        else current.tailscale_funnel_enabled
                    ),
                    "updated_at": now,
                }
            )
            db.execute(
                """INSERT INTO remote_access_settings (id, updated_at, data)
                VALUES (1, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    data = excluded.data""",
                (now.isoformat(), updated.model_dump_json()),
            )
            return updated

    # ── Agent Routines, Routine Runs, and Heartbeat State ────────────────────

    @staticmethod
    def _routine(db: sqlite3.Connection, key: str, routine_id: UUID) -> AgentRoutine:
        row = db.execute(
            "SELECT data FROM agent_routines WHERE agent_key = ? AND id = ?",
            (key, str(routine_id)),
        ).fetchone()
        if row is None:
            raise StorageError("Agent routine not found", 404)
        return AgentRoutine.model_validate_json(row[0])

    @staticmethod
    def _save_routine(db: sqlite3.Connection, routine: AgentRoutine) -> None:
        db.execute(
            """INSERT INTO agent_routines (id, agent_key, next_run_at, updated_at, data)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                next_run_at = excluded.next_run_at,
                updated_at = excluded.updated_at,
                data = excluded.data""",
            (
                str(routine.id),
                routine.agent_key,
                iso_utc(routine.next_run_at),
                iso_utc(routine.updated_at),
                routine.model_dump_json(),
            ),
        )

    @staticmethod
    def _routine_run(db: sqlite3.Connection, key: str, run_id: UUID) -> RoutineRun:
        row = db.execute(
            "SELECT data FROM agent_routine_runs WHERE agent_key = ? AND id = ?",
            (key, str(run_id)),
        ).fetchone()
        if row is None:
            raise StorageError("Routine run not found", 404)
        return RoutineRun.model_validate_json(row[0])

    @staticmethod
    def _save_routine_run(db: sqlite3.Connection, run: RoutineRun) -> None:
        db.execute(
            """INSERT INTO agent_routine_runs (
                id, agent_key, source, routine_id, idempotency_key, status,
                error_seen_at, created_at, finished_at, updated_at, data
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                status = excluded.status,
                error_seen_at = excluded.error_seen_at,
                finished_at = excluded.finished_at,
                updated_at = excluded.updated_at,
                data = excluded.data""",
            (
                str(run.id),
                run.agent_key,
                run.source,
                str(run.routine_id) if run.routine_id is not None else None,
                run.idempotency_key,
                run.status,
                iso_utc(run.error_seen_at) if run.error_seen_at is not None else None,
                iso_utc(run.created_at),
                iso_utc(run.finished_at) if run.finished_at is not None else None,
                iso_utc(run.updated_at),
                run.model_dump_json(),
            ),
        )

    def _owned_routine_run(
        self, db: sqlite3.Connection, run: RoutineRun, worker_id: UUID
    ) -> str:
        runner_id = self._assigned_runner_for_worker(db, run.agent_key, worker_id)
        if (
            run.status != "running"
            or run.worker_id != worker_id
            or run.runner_id != runner_id
            or run.lease_expires_at is None
            or run.lease_expires_at <= utc_now()
        ):
            raise StorageError("Routine run lease is not owned by this worker", 409)
        return runner_id

    @staticmethod
    def _heartbeat_row(db: sqlite3.Connection, key: str) -> AgentHeartbeatState | None:
        row = db.execute(
            "SELECT data FROM agent_heartbeat_state WHERE agent_key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        return AgentHeartbeatState.model_validate_json(row[0])

    @staticmethod
    def _normalize_due_before(due_before: datetime | None) -> datetime | None:
        if due_before is None:
            return None
        try:
            return _require_aware(due_before, "due_before")
        except ValueError as error:
            raise StorageError(str(error), 422) from error

    def list_routines(
        self,
        key: str,
        *,
        due_before: datetime | None = None,
        query: str = "",
    ) -> list[AgentRoutine]:
        cutoff = self._normalize_due_before(due_before)
        with self.connect() as db:
            self._agent(db, key)
            clauses = ["agent_key = ?"]
            params: list[object] = [key]
            if cutoff is not None:
                clauses.append("next_run_at <= ?")
                params.append(iso_utc(cutoff))
            rows = db.execute(
                f"SELECT data FROM agent_routines WHERE {' AND '.join(clauses)} "
                "ORDER BY next_run_at ASC, id ASC",
                params,
            ).fetchall()
            routines = [AgentRoutine.model_validate_json(row[0]) for row in rows]
            needle = query.strip().casefold()
            if needle:
                routines = [
                    item
                    for item in routines
                    if needle in item.title.casefold()
                    or needle in item.instructions.casefold()
                ]
            return routines

    def list_runner_due_routines(
        self, runner_id: str, *, due_before: datetime | None = None
    ) -> list[AgentRoutine]:
        cutoff = self._normalize_due_before(due_before) or utc_now()
        with self.connect() as db:
            self._runner(db, runner_id)
            rows = db.execute(
                "SELECT r.data FROM agent_routines r "
                "JOIN runner_assignments a ON a.agent_key = r.agent_key "
                "WHERE a.runner_id = ? AND r.next_run_at <= ? "
                "ORDER BY r.next_run_at ASC, r.id ASC",
                (runner_id, iso_utc(cutoff)),
            ).fetchall()
            return [AgentRoutine.model_validate_json(row[0]) for row in rows]

    def get_routine(self, key: str, routine_id: UUID) -> AgentRoutine:
        with self.connect() as db:
            self._agent(db, key)
            return self._routine(db, key, routine_id)

    @traced("kadan.storage.create_routine")
    def create_routine(self, key: str, value: AgentRoutineInput) -> AgentRoutine:
        with self.connect(write=True) as db:
            self._agent(db, key)
            routine_id = value.id or uuid4()
            if db.execute(
                "SELECT 1 FROM agent_routines WHERE id = ?", (str(routine_id),)
            ).fetchone():
                raise StorageError("This routine ID is already in use", 409)
            now = utc_now()
            schedule = value.schedule
            next_run_at = value.next_run_at or compute_next_run_at(schedule, now=now)
            if isinstance(schedule, OnceTimerSchedule) and schedule.run_at is None:
                schedule = schedule.model_copy(update={"run_at": next_run_at})
            routine = AgentRoutine(
                id=routine_id,
                agent_key=key,
                title=value.title,
                instructions=value.instructions,
                schedule=schedule,
                only_when_idle=value.only_when_idle,
                next_run_at=next_run_at,
                last_run_at=None,
                version=1,
                created_at=now,
                updated_at=now,
            )
            self._save_routine(db, routine)
            return routine

    @traced("kadan.storage.update_routine")
    def update_routine(
        self, key: str, routine_id: UUID, value: AgentRoutineUpdate
    ) -> AgentRoutine:
        with self.connect(write=True) as db:
            self._agent(db, key)
            current = self._routine(db, key, routine_id)
            self._check_version(current, value.expected_version)
            now = utc_now()
            schedule = value.schedule
            if isinstance(schedule, OnceTimerSchedule) and schedule.run_at is None:
                if (
                    isinstance(current.schedule, OnceTimerSchedule)
                    and current.schedule.duration_seconds == schedule.duration_seconds
                    and value.next_run_at is None
                ):
                    schedule = schedule.model_copy(
                        update={
                            "run_at": current.schedule.run_at or current.next_run_at
                        }
                    )
                else:
                    target = value.next_run_at or compute_next_run_at(schedule, now=now)
                    schedule = schedule.model_copy(update={"run_at": target})
            if value.next_run_at is not None:
                next_run_at = value.next_run_at
            elif schedule != current.schedule:
                next_run_at = compute_next_run_at(schedule, now=now)
            else:
                next_run_at = current.next_run_at
            updated = current.model_copy(
                update={
                    "title": value.title,
                    "instructions": value.instructions,
                    "schedule": schedule,
                    "only_when_idle": value.only_when_idle,
                    "next_run_at": next_run_at,
                    "version": current.version + 1,
                    "updated_at": now,
                }
            )
            self._save_routine(db, updated)
            return updated

    @traced("kadan.storage.delete_routine")
    def delete_routine(
        self,
        key: str,
        routine_id: UUID,
        *,
        expected_version: int | None = None,
    ) -> None:
        with self.connect(write=True) as db:
            self._agent(db, key)
            current = self._routine(db, key, routine_id)
            if expected_version is not None:
                self._check_version(current, expected_version)
            db.execute(
                "DELETE FROM agent_routines WHERE agent_key = ? AND id = ?",
                (key, str(routine_id)),
            )

    @traced("kadan.storage.trigger_routine")
    def trigger_routine(
        self,
        key: str,
        routine_id: UUID,
        value: RoutineTriggerInput | None = None,
    ) -> RoutineTriggerResult:
        request = value or RoutineTriggerInput()
        with self.connect(write=True) as db:
            self._agent(db, key)
            if request.idempotency_key is not None:
                existing_row = db.execute(
                    "SELECT data FROM agent_routine_runs "
                    "WHERE agent_key = ? AND idempotency_key = ?",
                    (key, request.idempotency_key),
                ).fetchone()
                if existing_row is not None:
                    existing_run = RoutineRun.model_validate_json(existing_row[0])
                    if (
                        existing_run.source != "routine"
                        or existing_run.routine_id != routine_id
                    ):
                        raise StorageError(
                            "This idempotency key is already in use", 409
                        )
                    routine_row = db.execute(
                        "SELECT data FROM agent_routines WHERE agent_key = ? AND id = ?",
                        (key, str(routine_id)),
                    ).fetchone()
                    maybe_routine = (
                        AgentRoutine.model_validate_json(routine_row[0])
                        if routine_row is not None
                        else None
                    )
                    return RoutineTriggerResult(
                        triggered=True, routine=maybe_routine, run=existing_run
                    )

            routine = self._routine(db, key, routine_id)
            if request.expected_version is not None:
                self._check_version(routine, request.expected_version)

            now = utc_now()
            if request.only_if_due and routine.next_run_at > now:
                return RoutineTriggerResult(
                    triggered=False,
                    skipped_reason="not_due",
                    routine=routine,
                    run=None,
                )

            active_row = db.execute(
                "SELECT data FROM agent_routine_runs "
                "WHERE agent_key = ? AND routine_id = ? AND status IN ('queued', 'running') "
                "ORDER BY created_at ASC, id ASC LIMIT 1",
                (key, str(routine_id)),
            ).fetchone()
            if active_row is not None:
                active_run = RoutineRun.model_validate_json(active_row[0])
                updated_routine = routine
                if (
                    request.advance_on_skip
                    and routine.schedule.kind in {"recurring_fixed", "recurring_fuzzy"}
                    and routine.next_run_at <= now
                ):
                    next_time = request.next_run_at or compute_next_run_at(
                        routine.schedule,
                        now=now,
                        previous_scheduled_for=routine.next_run_at,
                    )
                    updated_routine = routine.model_copy(
                        update={
                            "next_run_at": next_time,
                            "version": routine.version + 1,
                            "updated_at": now,
                        }
                    )
                    self._save_routine(db, updated_routine)
                return RoutineTriggerResult(
                    triggered=False,
                    skipped_reason="already_running",
                    routine=updated_routine,
                    run=active_run,
                )

            run_id = request.run_id or uuid4()
            if db.execute(
                "SELECT 1 FROM agent_routine_runs WHERE id = ?", (str(run_id),)
            ).fetchone():
                raise StorageError("This routine run ID is already in use", 409)

            run = RoutineRun(
                id=run_id,
                trace_parent=carrier().get("traceparent"),
                agent_key=key,
                source="routine",
                routine_id=routine.id,
                idempotency_key=request.idempotency_key,
                routine_title_snapshot=routine.title,
                trigger_reason=request.trigger_reason,
                scheduled_for=request.scheduled_for or routine.next_run_at,
                instructions_snapshot=routine.instructions,
                status="queued",
                version=1,
                created_at=now,
                updated_at=now,
            )
            self._save_routine_run(db, run)

            if routine.schedule.kind in {"once_exact", "once_timer"}:
                db.execute(
                    "DELETE FROM agent_routines WHERE agent_key = ? AND id = ?",
                    (key, str(routine.id)),
                )
                return RoutineTriggerResult(triggered=True, routine=None, run=run)

            next_time = request.next_run_at or compute_next_run_at(
                routine.schedule,
                now=now,
                previous_scheduled_for=(
                    routine.next_run_at if routine.next_run_at <= now else None
                ),
            )
            updated_routine = routine.model_copy(
                update={
                    "next_run_at": next_time,
                    "last_run_at": now,
                    "version": routine.version + 1,
                    "updated_at": now,
                }
            )
            self._save_routine(db, updated_routine)
            return RoutineTriggerResult(
                triggered=True, routine=updated_routine, run=run
            )

    @traced("kadan.storage.create_routine_run")
    def create_routine_run(self, key: str, value: RoutineRunCreate) -> RoutineRun:
        with self.connect(write=True) as db:
            self._agent(db, key)
            if value.idempotency_key is not None:
                row = db.execute(
                    "SELECT data FROM agent_routine_runs "
                    "WHERE agent_key = ? AND idempotency_key = ?",
                    (key, value.idempotency_key),
                ).fetchone()
                if row is not None:
                    existing = RoutineRun.model_validate_json(row[0])
                    if (
                        existing.source == value.source
                        and existing.routine_id == value.routine_id
                        and existing.routine_title_snapshot
                        == value.routine_title_snapshot
                        and existing.trigger_reason == value.trigger_reason
                        and existing.instructions_snapshot
                        == value.instructions_snapshot
                    ):
                        return existing
                    raise StorageError("This idempotency key is already in use", 409)

            run_id = value.id or uuid4()
            existing_id_row = db.execute(
                "SELECT data FROM agent_routine_runs WHERE id = ?", (str(run_id),)
            ).fetchone()
            if existing_id_row is not None:
                existing = RoutineRun.model_validate_json(existing_id_row[0])
                if (
                    existing.agent_key == key
                    and existing.source == value.source
                    and existing.routine_id == value.routine_id
                    and existing.routine_title_snapshot == value.routine_title_snapshot
                    and existing.trigger_reason == value.trigger_reason
                    and existing.instructions_snapshot == value.instructions_snapshot
                    and existing.idempotency_key == value.idempotency_key
                ):
                    return existing
                raise StorageError("This routine run ID is already in use", 409)

            now = utc_now()
            run = RoutineRun(
                id=run_id,
                trace_parent=carrier().get("traceparent"),
                agent_key=key,
                source=value.source,
                routine_id=value.routine_id,
                idempotency_key=value.idempotency_key,
                routine_title_snapshot=value.routine_title_snapshot,
                trigger_reason=value.trigger_reason,
                scheduled_for=value.scheduled_for,
                instructions_snapshot=value.instructions_snapshot,
                status="queued",
                version=1,
                created_at=now,
                updated_at=now,
            )
            self._save_routine_run(db, run)
            return run

    def get_routine_run(self, key: str, run_id: UUID) -> RoutineRun:
        with self.connect() as db:
            self._agent(db, key)
            return self._routine_run(db, key, run_id)

    MAX_ROUTINE_RUN_OFFSET = 1_000_000

    @staticmethod
    def _encode_routine_run_cursor(
        run: RoutineRun, *, direction: Literal["asc", "desc"]
    ) -> str:
        payload: dict[str, str] = {
            "d": direction,
            "c": iso_utc(run.created_at),
            "i": str(run.id),
        }
        if direction == "desc":
            payload["s"] = iso_utc(run.finished_at or run.created_at)
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    @staticmethod
    def _decode_routine_run_cursor(
        cursor: str, *, expected_direction: Literal["asc", "desc"]
    ) -> tuple[str, ...]:
        if not cursor or len(cursor) > 512:
            raise StorageError("Invalid pagination cursor", 422)
        try:
            padding = "=" * (-len(cursor) % 4)
            payload = json.loads(
                base64.urlsafe_b64decode((cursor + padding).encode("ascii")).decode(
                    "utf-8"
                )
            )
        except (ValueError, UnicodeDecodeError) as error:
            raise StorageError("Invalid pagination cursor", 422) from error
        if not isinstance(payload, dict) or payload.get("d") != expected_direction:
            raise StorageError("Invalid pagination cursor", 422)
        try:
            created_raw = payload["c"]
            run_id_raw = payload["i"]
            if not isinstance(created_raw, str) or not isinstance(run_id_raw, str):
                raise ValueError("Invalid cursor field types")
            created_dt = _require_aware(datetime.fromisoformat(created_raw), "cursor")
            assert created_dt is not None
            run_id = str(UUID(run_id_raw))
            if expected_direction == "asc":
                if set(payload) != {"d", "c", "i"}:
                    raise ValueError("Unexpected cursor fields")
                return (iso_utc(created_dt), run_id)
            sort_raw = payload["s"]
            if not isinstance(sort_raw, str) or set(payload) != {"d", "s", "c", "i"}:
                raise ValueError("Invalid cursor fields")
            sort_dt = _require_aware(datetime.fromisoformat(sort_raw), "cursor")
            assert sort_dt is not None
            return (iso_utc(sort_dt), iso_utc(created_dt), run_id)
        except (KeyError, ValueError, TypeError) as error:
            raise StorageError("Invalid pagination cursor", 422) from error

    def list_routine_runs(
        self,
        key: str,
        *,
        bucket: RoutineRunBucket | None = None,
        routine_id: UUID | None = None,
        status: RoutineRunStatus | None = None,
        source: RoutineRunSource | None = None,
        query: str = "",
        limit: int = 50,
        offset: int = 0,
        cursor: str | None = None,
    ) -> RoutineRunPage:
        if limit < 1 or limit > 200:
            raise StorageError("Limit must be between 1 and 200", 422)
        if offset < 0 or offset > self.MAX_ROUTINE_RUN_OFFSET:
            raise StorageError(
                f"Offset must be between 0 and {self.MAX_ROUTINE_RUN_OFFSET}", 422
            )
        if cursor is not None and offset > 0:
            raise StorageError("Specify cursor or offset, not both", 422)

        direction: Literal["asc", "desc"] = "asc" if bucket == "running" else "desc"
        cursor_key = (
            self._decode_routine_run_cursor(cursor, expected_direction=direction)
            if cursor is not None
            else None
        )

        with self.connect() as db:
            self._agent(db, key)
            unread_failed_count = db.execute(
                "SELECT count(*) FROM agent_routine_runs "
                "WHERE agent_key = ? AND status = 'failed' AND error_seen_at IS NULL",
                (key,),
            ).fetchone()[0]

            clauses = ["agent_key = ?"]
            params: list[object] = [key]
            if bucket == "running":
                clauses.append("status IN ('queued', 'running')")
            elif bucket == "settled":
                clauses.append("status IN ('completed', 'failed', 'cancelled')")
            if routine_id is not None:
                clauses.append("routine_id = ?")
                params.append(str(routine_id))
            if status is not None:
                clauses.append("status = ?")
                params.append(status)
            if source is not None:
                clauses.append("source = ?")
                params.append(source)

            where_sql = " AND ".join(clauses)
            order_sql = (
                "created_at ASC, id ASC"
                if direction == "asc"
                else "COALESCE(finished_at, created_at) DESC, created_at DESC, id DESC"
            )

            needle = query.strip().casefold()
            if needle:
                all_rows = [
                    RoutineRun.model_validate_json(row[0])
                    for row in db.execute(
                        f"SELECT data FROM agent_routine_runs WHERE {where_sql} ORDER BY {order_sql}",
                        params,
                    ).fetchall()
                ]
                matched = [
                    item
                    for item in all_rows
                    if needle in item.routine_title_snapshot.casefold()
                    or needle in item.instructions_snapshot.casefold()
                    or needle in item.trigger_reason.casefold()
                    or (item.error is not None and needle in item.error.casefold())
                ]
                total = len(matched)
                if cursor_key is not None:
                    if direction == "asc":
                        page_source = [
                            item
                            for item in matched
                            if (iso_utc(item.created_at), str(item.id)) > cursor_key
                        ]
                    else:
                        page_source = [
                            item
                            for item in matched
                            if (
                                iso_utc(item.finished_at or item.created_at),
                                iso_utc(item.created_at),
                                str(item.id),
                            )
                            < cursor_key
                        ]
                    page_slice = page_source[: limit + 1]
                else:
                    page_slice = matched[offset : offset + limit + 1]
                has_more = len(page_slice) > limit
                items = page_slice[:limit]
            else:
                total = db.execute(
                    f"SELECT count(*) FROM agent_routine_runs WHERE {where_sql}",
                    params,
                ).fetchone()[0]
                page_clauses = list(clauses)
                page_params = list(params)
                if cursor_key is not None:
                    if direction == "asc":
                        page_clauses.append("(created_at, id) > (?, ?)")
                    else:
                        page_clauses.append(
                            "(COALESCE(finished_at, created_at), created_at, id) < (?, ?, ?)"
                        )
                    page_params.extend(cursor_key)
                    page_where = " AND ".join(page_clauses)
                    rows = db.execute(
                        f"SELECT data FROM agent_routine_runs WHERE {page_where} "
                        f"ORDER BY {order_sql} LIMIT ?",
                        [*page_params, limit + 1],
                    ).fetchall()
                else:
                    rows = db.execute(
                        f"SELECT data FROM agent_routine_runs WHERE {where_sql} "
                        f"ORDER BY {order_sql} LIMIT ? OFFSET ?",
                        [*params, limit + 1, offset],
                    ).fetchall()
                has_more = len(rows) > limit
                items = [RoutineRun.model_validate_json(row[0]) for row in rows[:limit]]

            next_cursor = (
                self._encode_routine_run_cursor(items[-1], direction=direction)
                if has_more and items
                else None
            )
            return RoutineRunPage(
                items=items,
                total=total,
                has_more=has_more,
                next_cursor=next_cursor,
                unread_failed_count=unread_failed_count,
            )

    @traced("kadan.storage.claim_routine_run")
    def claim_routine_run(
        self, runner_id: str, value: RoutineRunClaim
    ) -> RoutineRun | None:
        with self.connect(write=True) as db:
            runner = self._runner(db, runner_id)
            now = utc_now()
            if runner.worker_id != value.worker_id or runner.lease_expires_at <= now:
                raise StorageError("Runner ownership changed", 409)
            if value.agent_key is not None:
                if value.agent_key not in runner.agent_keys:
                    raise StorageError("Agent is not assigned to this runner", 409)
                target_keys = [value.agent_key]
            else:
                target_keys = list(runner.agent_keys)
            if not target_keys:
                return None

            placeholders = ", ".join("?" for _ in target_keys)
            rows = db.execute(
                f"SELECT data FROM agent_routine_runs "
                f"WHERE agent_key IN ({placeholders}) AND status IN ('queued', 'running') "
                "ORDER BY created_at ASC, id ASC",
                target_keys,
            ).fetchall()
            active_runs = [RoutineRun.model_validate_json(row[0]) for row in rows]
            live_routine_ids = {
                (item.agent_key, item.routine_id)
                for item in active_runs
                if item.status == "running"
                and item.routine_id is not None
                and item.lease_expires_at is not None
                and item.lease_expires_at > now
            }

            candidate: RoutineRun | None = None
            for item in active_runs:
                if (
                    item.routine_id is not None
                    and (item.agent_key, item.routine_id) in live_routine_ids
                ):
                    continue
                if item.status == "running":
                    if (
                        item.lease_expires_at is not None
                        and item.lease_expires_at <= now
                    ):
                        candidate = item
                        break
                    continue
                candidate = item
                break

            if candidate is None:
                return None

            claimed = candidate.model_copy(
                update={
                    "status": "running",
                    "runner_id": runner_id,
                    "worker_id": value.worker_id,
                    "lease_expires_at": now + timedelta(seconds=value.lease_seconds),
                    "started_at": candidate.started_at or now,
                    "finished_at": None,
                    "version": candidate.version + 1,
                    "updated_at": now,
                }
            )
            self._save_routine_run(db, claimed)
            return claimed

    @traced("kadan.storage.update_routine_run")
    def update_routine_run(
        self, key: str, run_id: UUID, value: RoutineRunUpdate
    ) -> RoutineRun:
        with self.connect(write=True) as db:
            current = self._routine_run(db, key, run_id)
            runner_id = self._assigned_runner_for_worker(db, key, value.worker_id)
            self._check_version(current, value.expected_version)

            if value.transcript is not None:
                if value.transcript[: len(current.transcript)] != current.transcript:
                    raise StorageError("Persisted routine transcript is immutable", 409)
                next_transcript = value.transcript
            elif value.append_transcript:
                next_transcript = [*current.transcript, *value.append_transcript]
                if len(next_transcript) > 2000:
                    raise StorageError(
                        "Routine transcript cannot exceed 2000 entries", 422
                    )
            else:
                next_transcript = current.transcript

            now = utc_now()
            if current.status in {"completed", "failed", "cancelled"}:
                raise StorageError("Routine run is already finished", 409)

            claiming = current.status == "queued" or (
                current.status == "running"
                and (
                    current.lease_expires_at is None or current.lease_expires_at <= now
                )
            )
            if claiming:
                if value.status != "running":
                    raise StorageError("Claim the routine run before updating it", 409)
                if (
                    current.status == "running"
                    and next_transcript != current.transcript
                ):
                    raise StorageError(
                        "Recovering a routine run cannot change its transcript", 409
                    )
            else:
                self._owned_routine_run(db, current, value.worker_id)
                if value.status not in {"running", "completed", "failed", "cancelled"}:
                    raise StorageError("Invalid routine run state transition", 409)

            if value.status == "running":
                assert value.lease_expires_at is not None
                if not now < value.lease_expires_at <= now + timedelta(minutes=5):
                    raise StorageError(
                        "Routine run lease must expire within five minutes", 409
                    )
                if current.routine_id is not None:
                    for row in db.execute(
                        "SELECT data FROM agent_routine_runs "
                        "WHERE agent_key = ? AND routine_id = ? AND status = 'running' AND id != ?",
                        (key, str(current.routine_id), str(run_id)),
                    ):
                        other = RoutineRun.model_validate_json(row[0])
                        if (
                            other.lease_expires_at is not None
                            and other.lease_expires_at > now
                        ):
                            raise StorageError(
                                "Another active run already owns this routine", 409
                            )

            consumed_ids = set(value.consume_event_ids)
            next_events = [
                event.model_copy(update={"consumed_at": now})
                if event.id in consumed_ids and event.consumed_at is None
                else event
                for event in current.events
            ]
            next_error = (
                value.error if "error" in value.model_fields_set else current.error
            )
            has_unconsumed_events = any(
                event.consumed_at is None for event in next_events
            )
            effective_status = (
                "queued"
                if value.status == "completed" and has_unconsumed_events
                else value.status
            )
            is_running = effective_status == "running"
            is_terminal = effective_status in {"completed", "failed", "cancelled"}
            updated = RoutineRun.model_validate(
                {
                    **current.model_dump(),
                    "status": effective_status,
                    "transcript": next_transcript,
                    "events": next_events,
                    "error": next_error,
                    "runner_id": runner_id if is_running else None,
                    "worker_id": value.worker_id if is_running else None,
                    "lease_expires_at": value.lease_expires_at if is_running else None,
                    "started_at": current.started_at or (now if is_running else None),
                    "finished_at": now if is_terminal else None,
                    "version": current.version + 1,
                    "updated_at": now,
                }
            )
            self._save_routine_run(db, updated)
            return updated

    @traced("kadan.storage.record_routine_run_primary_chat_delivery")
    def record_routine_run_primary_chat_delivery(
        self, key: str, run_id: UUID, worker_id: UUID, message_id: UUID
    ) -> RoutineRun:
        with self.connect(write=True) as db:
            run = self._routine_run(db, key, run_id)
            if message_id in run.primary_chat_message_ids:
                return run
            self._owned_routine_run(db, run, worker_id)
            now = utc_now()
            updated = run.model_copy(
                update={
                    "posted_to_primary_chat": True,
                    "primary_chat_message_ids": [
                        *run.primary_chat_message_ids,
                        message_id,
                    ],
                    "version": run.version + 1,
                    "updated_at": now,
                }
            )
            self._save_routine_run(db, updated)
            return updated

    @traced("kadan.storage.stop_routine_run")
    def stop_routine_run(self, key: str, run_id: UUID) -> RoutineRun:
        with self.connect(write=True) as db:
            current = self._routine_run(db, key, run_id)
            if current.status in {"completed", "failed", "cancelled"}:
                return current
            now = utc_now()
            updated = current.model_copy(
                update={
                    "status": "cancelled",
                    "runner_id": None,
                    "worker_id": None,
                    "lease_expires_at": None,
                    "finished_at": now,
                    "version": current.version + 1,
                    "updated_at": now,
                }
            )
            self._save_routine_run(db, updated)
            return updated

    @traced("kadan.storage.acknowledge_routine_run_error")
    def acknowledge_routine_run_error(self, key: str, run_id: UUID) -> RoutineRun:
        with self.connect(write=True) as db:
            current = self._routine_run(db, key, run_id)
            if current.status != "failed":
                raise StorageError("Only failed routine runs can be acknowledged", 409)
            if current.error_seen_at is not None:
                return current
            now = utc_now()
            updated = current.model_copy(
                update={
                    "error_seen_at": now,
                    "version": current.version + 1,
                    "updated_at": now,
                }
            )
            self._save_routine_run(db, updated)
            return updated

    @traced("kadan.storage.enqueue_routine_run_event")
    def enqueue_routine_run_event(
        self, key: str, run_id: UUID, value: RoutineRunEventInput
    ) -> RoutineRun:
        with self.connect(write=True) as db:
            current = self._routine_run(db, key, run_id)
            for existing in current.events:
                matches_id = value.id is not None and existing.id == value.id
                matches_key = (
                    value.idempotency_key is not None
                    and existing.idempotency_key == value.idempotency_key
                )
                if matches_id or matches_key:
                    if (
                        existing.kind == value.kind
                        and existing.content == value.content
                        and existing.data == value.data
                    ):
                        return current
                    raise StorageError(
                        "This routine event ID or idempotency key is already in use",
                        409,
                    )

            if current.status in {"cancelled", "failed"}:
                raise StorageError(
                    "Cannot queue a follow-up event on a cancelled or failed routine run",
                    409,
                )
            if len(current.events) >= 200:
                raise StorageError("Routine run event limit reached", 409)
            if len(current.transcript) >= 2000:
                raise StorageError("Routine transcript cannot exceed 2000 entries", 409)

            now = utc_now()
            event = RoutineRunEvent(
                id=value.id or uuid4(),
                idempotency_key=value.idempotency_key,
                kind=value.kind,
                content=value.content,
                data=value.data,
                created_at=now,
                consumed_at=None,
            )
            entry = RoutineObservationEntry(
                role="event",
                name=f"{event.kind}_event",
                data={
                    "event_id": str(event.id),
                    "content": event.content,
                    "data": event.data,
                },
                created_at=now,
            )
            waking = current.status == "completed"
            updated = current.model_copy(
                update={
                    "status": "queued" if waking else current.status,
                    "runner_id": None if waking else current.runner_id,
                    "worker_id": None if waking else current.worker_id,
                    "lease_expires_at": None if waking else current.lease_expires_at,
                    "finished_at": None if waking else current.finished_at,
                    "events": [*current.events, event],
                    "transcript": [*current.transcript, entry],
                    "version": current.version + 1,
                    "updated_at": now,
                }
            )
            self._save_routine_run(db, updated)
            return updated

    def get_heartbeat_state(self, key: str) -> AgentHeartbeatState:
        with self.connect() as db:
            self._agent(db, key)
            return self._heartbeat_row(db, key) or AgentHeartbeatState(agent_key=key)

    @traced("kadan.storage.update_heartbeat_state")
    def update_heartbeat_state(
        self, key: str, value: AgentHeartbeatStateUpdate
    ) -> AgentHeartbeatState:
        with self.connect(write=True) as db:
            self._agent(db, key)
            current = self._heartbeat_row(db, key) or AgentHeartbeatState(agent_key=key)
            now = utc_now()
            updates: dict[str, object] = {
                "updated_at": now,
                "pulsing": False,
                "pulse_until": None,
            }
            for field in (
                "last_heartbeat_at",
                "last_wake_at",
                "last_decision_reason",
            ):
                if field in value.model_fields_set:
                    updates[field] = getattr(value, field)
            updated = current.model_copy(update=updates)
            db.execute(
                """INSERT INTO agent_heartbeat_state (agent_key, updated_at, data)
                VALUES (?, ?, ?)
                ON CONFLICT(agent_key) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    data = excluded.data""",
                (key, iso_utc(now), updated.model_dump_json()),
            )
            return updated

    # ── Network Kadan Agents ──────────────────────────────────────────────────

    @staticmethod
    def _ensure_default_group_chat_room_tx(
        db: sqlite3.Connection, now: datetime
    ) -> GroupChatRoom:
        row = db.execute(
            "SELECT data FROM group_chat_rooms WHERE id = ?",
            (str(DEFAULT_GROUP_CHAT_ROOM_ID),),
        ).fetchone()
        if row:
            return GroupChatRoom.model_validate_json(row[0])
        room = GroupChatRoom(
            id=DEFAULT_GROUP_CHAT_ROOM_ID,
            title="Group Chat",
            consecutive_agent_turns=0,
            version=1,
            created_at=now,
            updated_at=now,
        )
        Repository._save_group_chat_room(db, room)
        return room

    @staticmethod
    def _network_agent_row(db: sqlite3.Connection, machine_id: UUID) -> NetworkAgent:
        row = db.execute(
            "SELECT data FROM network_agents WHERE machine_id = ?",
            (str(machine_id),),
        ).fetchone()
        if row is None:
            raise StorageError("Network agent not found", 404)
        return NetworkAgent.model_validate_json(row[0])

    @staticmethod
    def _save_network_agent_tx(db: sqlite3.Connection, agent: NetworkAgent) -> None:
        db.execute(
            """INSERT INTO network_agents (
                machine_id, agent_enabled, online, last_seen_at, updated_at, data
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(machine_id) DO UPDATE SET
                agent_enabled = excluded.agent_enabled,
                online = excluded.online,
                last_seen_at = excluded.last_seen_at,
                updated_at = excluded.updated_at,
                data = excluded.data""",
            (
                str(agent.machine_id),
                1 if agent.agent_enabled else 0,
                1 if agent.online else 0,
                iso_utc(agent.last_seen_at) if agent.last_seen_at is not None else None,
                iso_utc(agent.updated_at),
                agent.model_dump_json(),
            ),
        )

    @staticmethod
    def _enrich_network_agent_tx(
        db: sqlite3.Connection, agent: NetworkAgent, now: datetime
    ) -> NetworkAgent:
        mid = str(agent.machine_id)
        has_pet = (
            db.execute(
                "SELECT 1 FROM network_agent_pets WHERE machine_id = ? AND sprite_png IS NOT NULL",
                (mid,),
            ).fetchone()
            is not None
        )
        message_count = int(
            db.execute(
                "SELECT COUNT(*) FROM network_agent_chat_messages WHERE machine_id = ?",
                (mid,),
            ).fetchone()[0]
        )
        queued_count = int(
            db.execute(
                "SELECT COUNT(*) FROM network_agent_queued_messages WHERE machine_id = ? AND status = 'queued'",
                (mid,),
            ).fetchone()[0]
        )
        return agent.with_effective_status(
            now,
            has_cached_pet=has_pet,
            message_count=message_count,
            queued_count=queued_count,
        )

    @staticmethod
    def _find_host_network_agent_tx(db: sqlite3.Connection) -> NetworkAgent | None:
        rows = db.execute("SELECT data FROM network_agents").fetchall()
        for row in rows:
            candidate = NetworkAgent.model_validate_json(row[0])
            if candidate.role == "host":
                return candidate
        return None

    @staticmethod
    def _is_remote_network_agent_tx(db: sqlite3.Connection, machine_id: UUID) -> bool:
        row = db.execute(
            "SELECT data FROM network_agents WHERE machine_id = ?",
            (str(machine_id),),
        ).fetchone()
        if row is None:
            return False
        return NetworkAgent.model_validate_json(row[0]).role == "remote"

    @staticmethod
    def _participant_has_references_tx(
        db: sqlite3.Connection, participant_id: UUID
    ) -> bool:
        pid = str(participant_id)
        for table in (
            "group_chat_event_subscriptions",
            "group_chat_webhook_deliveries",
            "group_chat_oauth_codes",
            "group_chat_oauth_tokens",
        ):
            if db.execute(
                f"SELECT 1 FROM {table} WHERE participant_id = ? LIMIT 1",
                (pid,),
            ).fetchone():
                return True
        if db.execute(
            "SELECT 1 FROM group_chat_messages WHERE sender_scope = ? OR data LIKE ? LIMIT 1",
            (f"participant:{pid}", f"%{pid}%"),
        ).fetchone():
            return True
        return (
            db.execute(
                "SELECT 1 FROM group_chat_rooms WHERE data LIKE ? LIMIT 1",
                (f"%{pid}%",),
            ).fetchone()
            is not None
        )

    def _reconcile_duplicate_kadan_participants_tx(
        self,
        db: sqlite3.Connection,
        room_id: UUID,
        *,
        canonical_id: UUID,
        machine_id: UUID,
        is_host: bool,
        agent_key: str | None,
        now: datetime,
    ) -> None:
        rows = db.execute(
            "SELECT data FROM group_chat_participants WHERE room_id = ? AND kind = 'kadan_agent'",
            (str(room_id),),
        ).fetchall()
        for row in rows:
            candidate = GroupChatParticipant.model_validate_json(row[0])
            if candidate.id == canonical_id or candidate.revoked_at is not None:
                continue
            is_duplicate = candidate.machine_id == machine_id or (
                is_host
                and candidate.machine_id is None
                and (agent_key is None or candidate.agent_key == agent_key)
            )
            if not is_duplicate:
                continue
            if not self._participant_has_references_tx(db, candidate.id):
                db.execute(
                    "DELETE FROM group_chat_participants WHERE id = ?",
                    (str(candidate.id),),
                )
            elif candidate.enabled:
                disabled = candidate.model_copy(
                    update={
                        "enabled": False,
                        "version": candidate.version + 1,
                        "updated_at": now,
                    }
                )
                db.execute(
                    "UPDATE group_chat_participants SET updated_at = ?, data = ? WHERE id = ?",
                    (now.isoformat(), disabled.model_dump_json(), str(disabled.id)),
                )

    def _sync_network_agent_group_chat_participant_tx(
        self,
        db: sqlite3.Connection,
        agent: NetworkAgent,
        now: datetime,
    ) -> UUID | None:
        room = self._ensure_default_group_chat_room_tx(db, now)
        rows = db.execute(
            "SELECT data FROM group_chat_participants WHERE room_id = ? AND kind = 'kadan_agent'",
            (str(room.id),),
        ).fetchall()
        kadan_participants = [
            GroupChatParticipant.model_validate_json(row[0]) for row in rows
        ]
        existing: GroupChatParticipant | None = None
        for participant in kadan_participants:
            if participant.revoked_at is not None:
                continue
            if participant.machine_id == agent.machine_id:
                existing = participant
                break
        if existing is None and agent.role == "host":
            for participant in kadan_participants:
                if (
                    participant.revoked_at is None
                    and participant.machine_id is None
                    and participant.agent_key == "kadan"
                ):
                    existing = participant
                    break

        if existing is not None:
            next_last_seen = now if agent.online else existing.last_seen_at
            needs_update = (
                existing.machine_id != agent.machine_id
                or existing.display_name != agent.display_name
                or existing.enabled != agent.agent_enabled
                or (agent.online and existing.last_seen_at is None)
            )
            if needs_update:
                updated = existing.model_copy(
                    update={
                        "machine_id": agent.machine_id,
                        "display_name": agent.display_name,
                        "enabled": agent.agent_enabled,
                        "last_seen_at": next_last_seen,
                        "version": existing.version + 1,
                        "updated_at": now,
                    }
                )
                db.execute(
                    "UPDATE group_chat_participants SET updated_at = ?, data = ? WHERE id = ?",
                    (now.isoformat(), updated.model_dump_json(), str(updated.id)),
                )
                canonical_id = updated.id
            else:
                if agent.online:
                    touched = existing.model_copy(
                        update={"last_seen_at": now, "updated_at": now}
                    )
                    db.execute(
                        "UPDATE group_chat_participants SET updated_at = ?, data = ? WHERE id = ?",
                        (now.isoformat(), touched.model_dump_json(), str(touched.id)),
                    )
                canonical_id = existing.id
            self._reconcile_duplicate_kadan_participants_tx(
                db,
                room.id,
                canonical_id=canonical_id,
                machine_id=agent.machine_id,
                is_host=agent.role == "host",
                agent_key="kadan",
                now=now,
            )
            return canonical_id

        if not agent.agent_enabled:
            return None

        # Derive a friendly unique handle; incorporate computer name if display name collides.
        same_name_exists = any(
            p.revoked_at is None
            and p.display_name.strip().lower() == agent.display_name.strip().lower()
            for p in kadan_participants
        )
        handle_seed = (
            f"{agent.display_name} {agent.computer_name}"
            if same_name_exists
            else agent.display_name
        )
        handle = self._derive_group_chat_handle(db, room.id, handle_seed)
        participant = GroupChatParticipant(
            id=uuid5(room.id, f"kadan-network-agent:{agent.machine_id}"),
            room_id=room.id,
            handle=handle,
            display_name=agent.display_name,
            kind="kadan_agent",
            agent_key="kadan",
            machine_id=agent.machine_id,
            description=f"Kadan agent on {agent.computer_name}",
            enabled=True,
            revoked_at=None,
            last_seen_at=now if agent.online else None,
            cursor_seq=0,
            version=1,
            created_at=now,
            updated_at=now,
        )
        db.execute(
            """INSERT INTO group_chat_participants
            (id, room_id, handle, kind, token_hash, updated_at, data)
            VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                str(participant.id),
                str(room.id),
                participant.handle,
                participant.kind,
                None,
                now.isoformat(),
                participant.model_dump_json(),
            ),
        )
        return participant.id

    def _mark_network_agent_offline_tx(
        self, db: sqlite3.Connection, machine_id: UUID, now: datetime
    ) -> NetworkAgent | None:
        row = db.execute(
            "SELECT data FROM network_agents WHERE machine_id = ?",
            (str(machine_id),),
        ).fetchone()
        if row is None:
            return None
        current = NetworkAgent.model_validate_json(row[0])
        updated = current.model_copy(
            update={
                "online": False,
                "updated_at": now,
                "version": current.version + 1,
            }
        )
        self._save_network_agent_tx(db, updated)
        return updated

    def _delete_network_agent_tx(
        self, db: sqlite3.Connection, machine_id: UUID, now: datetime
    ) -> None:
        row = db.execute(
            "SELECT data FROM network_agents WHERE machine_id = ?",
            (str(machine_id),),
        ).fetchone()
        if row is None:
            return
        current = NetworkAgent.model_validate_json(row[0])
        if current.group_chat_participant_id is not None:
            p_row = db.execute(
                "SELECT data FROM group_chat_participants WHERE id = ?",
                (str(current.group_chat_participant_id),),
            ).fetchone()
            if p_row is not None:
                participant = GroupChatParticipant.model_validate_json(p_row[0])
                if participant.enabled:
                    disabled = participant.model_copy(
                        update={
                            "enabled": False,
                            "version": participant.version + 1,
                            "updated_at": now,
                        }
                    )
                    db.execute(
                        "UPDATE group_chat_participants SET updated_at = ?, data = ? WHERE id = ?",
                        (now.isoformat(), disabled.model_dump_json(), str(disabled.id)),
                    )
        db.execute(
            "DELETE FROM network_agents WHERE machine_id = ?", (str(machine_id),)
        )

    def upsert_network_agent(
        self, machine_id: UUID, value: NetworkAgentUpsert
    ) -> NetworkAgent:
        with self.connect(write=True) as db:
            now = utc_now()
            row = db.execute(
                "SELECT data FROM network_agents WHERE machine_id = ?",
                (str(machine_id),),
            ).fetchone()
            existing = (
                NetworkAgent.model_validate_json(row[0]) if row is not None else None
            )
            seen_at = value.last_seen_at or (
                now if value.online else (existing.last_seen_at if existing else None)
            )
            candidate = NetworkAgent(
                machine_id=machine_id,
                computer_name=value.computer_name,
                role=value.role,
                agent_enabled=value.agent_enabled,
                display_name=value.display_name,
                online=value.online,
                last_seen_at=seen_at,
                model_readiness=value.model_readiness,
                pet_id=value.pet_id,
                pet_name=value.pet_name,
                pet_hash=value.pet_hash,
                has_cached_pet=existing.has_cached_pet if existing else False,
                last_agent_seq=existing.last_agent_seq if existing else 0,
                message_count=existing.message_count if existing else 0,
                queued_count=existing.queued_count if existing else 0,
                group_chat_participant_id=(
                    existing.group_chat_participant_id if existing else None
                ),
                version=(existing.version + 1) if existing else 1,
                created_at=existing.created_at if existing else now,
                updated_at=now,
            )
            participant_id = self._sync_network_agent_group_chat_participant_tx(
                db, candidate, now
            )
            saved = candidate.model_copy(
                update={"group_chat_participant_id": participant_id}
            )
            self._save_network_agent_tx(db, saved)
            return self._enrich_network_agent_tx(db, saved, now)

    def list_network_agents(
        self, *, include_disabled: bool = False
    ) -> list[NetworkAgent]:
        with self.connect() as db:
            now = utc_now()
            if include_disabled:
                rows = db.execute(
                    "SELECT data FROM network_agents ORDER BY updated_at DESC, machine_id ASC"
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT data FROM network_agents WHERE agent_enabled = 1 ORDER BY updated_at DESC, machine_id ASC"
                ).fetchall()
            agents = [
                self._enrich_network_agent_tx(
                    db, NetworkAgent.model_validate_json(row[0]), now
                )
                for row in rows
            ]
            # Host first, then alphabetically by computer_name
            agents.sort(
                key=lambda item: (
                    0 if item.role == "host" else 1,
                    item.computer_name.lower(),
                    str(item.machine_id),
                )
            )
            return agents

    def get_network_agent(self, machine_id: UUID) -> NetworkAgent:
        with self.connect() as db:
            now = utc_now()
            agent = self._network_agent_row(db, machine_id)
            return self._enrich_network_agent_tx(db, agent, now)

    def mark_network_agent_offline(self, machine_id: UUID) -> NetworkAgent:
        with self.connect(write=True) as db:
            now = utc_now()
            updated = self._mark_network_agent_offline_tx(db, machine_id, now)
            if updated is None:
                raise StorageError("Network agent not found", 404)
            return self._enrich_network_agent_tx(db, updated, now)

    def put_network_agent_pet(
        self, machine_id: UUID, value: NetworkAgentPetUpload
    ) -> NetworkAgentPetRecord:
        sprite_bytes: bytes | None = None
        if value.sprite_png_base64 is not None:
            try:
                sprite_bytes = base64.b64decode(value.sprite_png_base64, validate=True)
            except Exception as error:
                raise StorageError("Invalid pet sprite base64 data", 422) from error
        with self.connect(write=True) as db:
            agent = self._network_agent_row(db, machine_id)
            now = utc_now()
            db.execute(
                """INSERT INTO network_agent_pets (
                    machine_id, pet_hash, manifest, sprite_png, updated_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(machine_id) DO UPDATE SET
                    pet_hash = excluded.pet_hash,
                    manifest = excluded.manifest,
                    sprite_png = excluded.sprite_png,
                    updated_at = excluded.updated_at""",
                (
                    str(machine_id),
                    value.pet_hash,
                    json.dumps(value.manifest),
                    sprite_bytes,
                    iso_utc(now),
                ),
            )
            updated_agent = agent.model_copy(
                update={
                    "pet_hash": value.pet_hash,
                    "has_cached_pet": True,
                    "updated_at": now,
                    "version": agent.version + 1,
                }
            )
            self._save_network_agent_tx(db, updated_agent)
            return NetworkAgentPetRecord(
                machine_id=machine_id,
                pet_hash=value.pet_hash,
                manifest=value.manifest,
                has_sprite=sprite_bytes is not None,
                updated_at=now,
            )

    def get_network_agent_pet(
        self, machine_id: UUID
    ) -> tuple[NetworkAgentPetRecord, bytes | None]:
        with self.connect() as db:
            self._network_agent_row(db, machine_id)
            row = db.execute(
                "SELECT pet_hash, manifest, sprite_png, updated_at FROM network_agent_pets WHERE machine_id = ?",
                (str(machine_id),),
            ).fetchone()
            if row is None:
                raise StorageError("Cached pet not found", 404)
            sprite = bytes(row["sprite_png"]) if row["sprite_png"] is not None else None
            record = NetworkAgentPetRecord(
                machine_id=machine_id,
                pet_hash=row["pet_hash"],
                manifest=json.loads(row["manifest"]),
                has_sprite=sprite is not None,
                updated_at=datetime.fromisoformat(row["updated_at"]),
            )
            return record, sprite

    def sync_network_agent_chat_messages(
        self, machine_id: UUID, request: NetworkAgentChatSyncRequest
    ) -> NetworkAgentChatSyncResult:
        with self.connect(write=True) as db:
            agent = self._network_agent_row(db, machine_id)
            now = utc_now()
            synced = 0
            max_seq = agent.last_agent_seq
            delivered_queued_ids: list[UUID] = []

            for item in sorted(request.messages, key=lambda m: m.agent_seq):
                mid = str(machine_id)
                msg_id = str(item.message_id)
                existing_by_id = db.execute(
                    "SELECT agent_seq FROM network_agent_chat_messages WHERE machine_id = ? AND message_id = ?",
                    (mid, msg_id),
                ).fetchone()
                if existing_by_id is not None:
                    max_seq = max(max_seq, int(existing_by_id[0]))
                else:
                    existing_by_seq = db.execute(
                        "SELECT message_id FROM network_agent_chat_messages WHERE machine_id = ? AND agent_seq = ?",
                        (mid, item.agent_seq),
                    ).fetchone()
                    if existing_by_seq is not None and existing_by_seq[0] != msg_id:
                        raise StorageError(
                            f"Message arrival sequence {item.agent_seq} already belongs to another message",
                            409,
                        )
                    record = NetworkAgentChatMessage(
                        machine_id=machine_id,
                        message_id=item.message_id,
                        agent_seq=item.agent_seq,
                        role=item.role,
                        content=item.content,
                        client_request_id=item.client_request_id,
                        sent_at=item.sent_at,
                        received_at=item.received_at,
                        created_at=item.created_at,
                        attachments=item.attachments,
                    )
                    db.execute(
                        """INSERT INTO network_agent_chat_messages (
                            machine_id, message_id, agent_seq, created_at, data
                        ) VALUES (?, ?, ?, ?, ?)""",
                        (
                            mid,
                            msg_id,
                            item.agent_seq,
                            iso_utc(item.created_at),
                            record.model_dump_json(),
                        ),
                    )
                    synced += 1
                    max_seq = max(max_seq, item.agent_seq)

                if item.client_request_id:
                    q_row = db.execute(
                        "SELECT data FROM network_agent_queued_messages WHERE machine_id = ? AND client_request_id = ?",
                        (mid, item.client_request_id),
                    ).fetchone()
                    if q_row is not None:
                        queued = NetworkAgentQueuedMessage.model_validate_json(q_row[0])
                        if queued.status == "queued":
                            delivered = queued.model_copy(
                                update={
                                    "status": "delivered",
                                    "delivered_at": item.received_at,
                                    "delivered_message_id": item.message_id,
                                    "updated_at": now,
                                }
                            )
                            db.execute(
                                "UPDATE network_agent_queued_messages SET status = ?, updated_at = ?, data = ? WHERE id = ?",
                                (
                                    delivered.status,
                                    iso_utc(now),
                                    delivered.model_dump_json(),
                                    str(delivered.id),
                                ),
                            )
                            delivered_queued_ids.append(delivered.id)

            if max_seq != agent.last_agent_seq or synced > 0:
                updated = agent.model_copy(
                    update={
                        "last_agent_seq": max_seq,
                        "updated_at": now,
                        "version": agent.version + 1,
                    }
                )
                self._save_network_agent_tx(db, updated)

            return NetworkAgentChatSyncResult(
                machine_id=machine_id,
                synced=synced,
                last_agent_seq=max_seq,
                delivered_queued_ids=delivered_queued_ids,
            )

    def list_network_agent_chat(
        self, machine_id: UUID, *, after_seq: int = 0, limit: int = 200
    ) -> NetworkAgentChatSnapshot:
        with self.connect() as db:
            agent = self._network_agent_row(db, machine_id)
            mid = str(machine_id)
            rows = db.execute(
                """SELECT data FROM network_agent_chat_messages
                WHERE machine_id = ? AND agent_seq > ?
                ORDER BY agent_seq ASC LIMIT ?""",
                (mid, after_seq, limit),
            ).fetchall()
            messages = [
                NetworkAgentChatMessage.model_validate_json(row[0]) for row in rows
            ]
            q_rows = db.execute(
                """SELECT data FROM network_agent_queued_messages
                WHERE machine_id = ? AND status = 'queued'
                ORDER BY sent_at ASC, id ASC""",
                (mid,),
            ).fetchall()
            queued_messages = [
                NetworkAgentQueuedMessage.model_validate_json(row[0]) for row in q_rows
            ]
            return NetworkAgentChatSnapshot(
                machine_id=machine_id,
                last_agent_seq=agent.last_agent_seq,
                messages=messages,
                queued_messages=queued_messages,
            )

    def enqueue_network_agent_message(
        self, machine_id: UUID, value: NetworkAgentQueuedMessageInput
    ) -> NetworkAgentQueuedMessage:
        with self.connect(write=True) as db:
            agent = self._network_agent_row(db, machine_id)
            if not agent.agent_enabled:
                raise StorageError(
                    "This computer's Kadan agent is currently turned off", 409
                )
            mid = str(machine_id)
            existing_row = db.execute(
                "SELECT data FROM network_agent_queued_messages WHERE machine_id = ? AND client_request_id = ?",
                (mid, value.client_request_id),
            ).fetchone()
            if existing_row is not None:
                existing = NetworkAgentQueuedMessage.model_validate_json(
                    existing_row[0]
                )
                if (
                    existing.content != value.content
                    or existing.attachments != value.attachments
                ):
                    raise StorageError(
                        "Message request ID already used with different content", 409
                    )
                return existing

            now = utc_now()
            sent_at = value.sent_at or now
            record = NetworkAgentQueuedMessage(
                id=uuid4(),
                machine_id=machine_id,
                client_request_id=value.client_request_id,
                content=value.content,
                attachments=value.attachments,
                status="queued",
                sent_at=sent_at,
                created_at=now,
                updated_at=now,
            )
            db.execute(
                """INSERT INTO network_agent_queued_messages (
                    id, machine_id, client_request_id, status, sent_at, updated_at, data
                ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    str(record.id),
                    mid,
                    record.client_request_id,
                    record.status,
                    iso_utc(record.sent_at),
                    iso_utc(record.updated_at),
                    record.model_dump_json(),
                ),
            )
            return record

    def list_network_agent_queued_messages(
        self,
        machine_id: UUID,
        *,
        status: NetworkAgentQueuedStatus | None = "queued",
    ) -> list[NetworkAgentQueuedMessage]:
        with self.connect() as db:
            self._network_agent_row(db, machine_id)
            mid = str(machine_id)
            if status is None:
                rows = db.execute(
                    """SELECT data FROM network_agent_queued_messages
                    WHERE machine_id = ?
                    ORDER BY sent_at ASC, id ASC""",
                    (mid,),
                ).fetchall()
            else:
                rows = db.execute(
                    """SELECT data FROM network_agent_queued_messages
                    WHERE machine_id = ? AND status = ?
                    ORDER BY sent_at ASC, id ASC""",
                    (mid, status),
                ).fetchall()
            return [
                NetworkAgentQueuedMessage.model_validate_json(row[0]) for row in rows
            ]

    def ack_network_agent_queued_message(
        self,
        machine_id: UUID,
        queued_id: UUID,
        value: NetworkAgentQueuedMessageAck,
    ) -> NetworkAgentQueuedMessage:
        with self.connect(write=True) as db:
            self._network_agent_row(db, machine_id)
            row = db.execute(
                "SELECT data FROM network_agent_queued_messages WHERE machine_id = ? AND id = ?",
                (str(machine_id), str(queued_id)),
            ).fetchone()
            if row is None:
                raise StorageError("Queued message not found", 404)
            current = NetworkAgentQueuedMessage.model_validate_json(row[0])
            if current.status == value.status:
                return current
            now = utc_now()
            updated = current.model_copy(
                update={
                    "status": value.status,
                    "delivered_message_id": (
                        value.delivered_message_id
                        if value.delivered_message_id is not None
                        else current.delivered_message_id
                    ),
                    "delivered_at": (
                        value.delivered_at
                        or (
                            now if value.status == "delivered" else current.delivered_at
                        )
                    ),
                    "error": value.error,
                    "updated_at": now,
                }
            )
            db.execute(
                "UPDATE network_agent_queued_messages SET status = ?, updated_at = ?, data = ? WHERE id = ?",
                (
                    updated.status,
                    iso_utc(now),
                    updated.model_dump_json(),
                    str(updated.id),
                ),
            )
            return updated

    # ── ChatGPT Import Jobs & Source-ID Idempotency Ledger ────────────────────

    @staticmethod
    def _chatgpt_import_job_from_row(row: sqlite3.Row) -> ChatGptImportJob:
        return ChatGptImportJob(
            id=UUID(row["id"]),
            agent_key=row["agent_key"],
            status=row["status"],
            selected_categories=json.loads(row["selected_categories_json"]),
            selected_dot_room_id=row["selected_dot_room_id"],
            staged_zip_path=row["staged_zip_path"],
            source_filename=row["source_filename"],
            progress=ChatGptImportProgress.model_validate_json(row["progress_json"]),
            checkpoint=json.loads(row["checkpoint_json"]),
            summary=ChatGptImportSummary.model_validate_json(row["summary_json"]),
            error=row["error"],
            version=row["version"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            completed_at=(
                datetime.fromisoformat(row["completed_at"])
                if row["completed_at"]
                else None
            ),
        )

    @classmethod
    def _chatgpt_import_job(
        cls, db: sqlite3.Connection, key: str, job_id: UUID
    ) -> ChatGptImportJob:
        row = db.execute(
            "SELECT * FROM chatgpt_import_jobs WHERE agent_key = ? AND id = ?",
            (key, str(job_id)),
        ).fetchone()
        if row is None:
            raise StorageError("ChatGPT import job not found", 404)
        return cls._chatgpt_import_job_from_row(row)

    @staticmethod
    def _require_no_other_active_chatgpt_import(
        db: sqlite3.Connection, key: str, job_id: UUID
    ) -> None:
        if db.execute(
            """SELECT 1 FROM chatgpt_import_jobs
            WHERE agent_key = ? AND id != ? AND status IN ('queued', 'running')
            LIMIT 1""",
            (key, str(job_id)),
        ).fetchone():
            raise StorageError(
                "Another ChatGPT import is already in progress for this agent. "
                "Wait for it to finish first.",
                409,
            )

    @traced("kadan.storage.create_chatgpt_import_job")
    def create_chatgpt_import_job(
        self, key: str, value: ChatGptImportJobCreate
    ) -> ChatGptImportJob:
        with self.connect(write=True) as db:
            self._agent(db, key)
            job_id = value.id or uuid4()
            existing_row = db.execute(
                "SELECT * FROM chatgpt_import_jobs WHERE id = ?", (str(job_id),)
            ).fetchone()
            if existing_row is not None:
                existing = self._chatgpt_import_job_from_row(existing_row)
                if (
                    existing.agent_key == key
                    and existing.selected_categories == value.selected_categories
                    and existing.selected_dot_room_id == value.selected_dot_room_id
                    and existing.staged_zip_path == value.staged_zip_path
                    and existing.source_filename == value.source_filename
                ):
                    return existing
                raise StorageError("This ChatGPT import job ID is already in use", 409)
            self._require_no_other_active_chatgpt_import(db, key, job_id)
            now = utc_now()
            progress = value.progress or ChatGptImportProgress(
                phase="queued",
                categories={
                    category: ChatGptImportCategoryProgress(status="pending")
                    for category in value.selected_categories
                },
            )
            job = ChatGptImportJob(
                id=job_id,
                agent_key=key,
                status="queued",
                selected_categories=value.selected_categories,
                selected_dot_room_id=value.selected_dot_room_id,
                staged_zip_path=value.staged_zip_path,
                source_filename=value.source_filename,
                progress=progress,
                checkpoint=value.checkpoint,
                summary=ChatGptImportSummary(),
                error=None,
                version=1,
                created_at=now,
                updated_at=now,
                completed_at=None,
            )
            db.execute(
                """INSERT INTO chatgpt_import_jobs (
                    id, agent_key, status, selected_categories_json,
                    selected_dot_room_id, staged_zip_path, source_filename,
                    progress_json, checkpoint_json, summary_json, error,
                    version, created_at, updated_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    str(job.id),
                    job.agent_key,
                    job.status,
                    json.dumps(job.selected_categories),
                    job.selected_dot_room_id,
                    job.staged_zip_path,
                    job.source_filename,
                    job.progress.model_dump_json(),
                    json.dumps(job.checkpoint, ensure_ascii=False),
                    job.summary.model_dump_json(),
                    job.error,
                    job.version,
                    iso_utc(job.created_at),
                    iso_utc(job.updated_at),
                    None,
                ),
            )
            return job

    def get_chatgpt_import_job(self, key: str, job_id: UUID) -> ChatGptImportJob:
        with self.connect() as db:
            self._agent(db, key)
            return self._chatgpt_import_job(db, key, job_id)

    def list_chatgpt_import_jobs(
        self,
        key: str,
        *,
        status: ChatGptImportJobStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ChatGptImportJob]:
        with self.connect() as db:
            self._agent(db, key)
            if status is None:
                rows = db.execute(
                    """SELECT * FROM chatgpt_import_jobs
                    WHERE agent_key = ?
                    ORDER BY created_at DESC, id DESC
                    LIMIT ? OFFSET ?""",
                    (key, limit, offset),
                ).fetchall()
            else:
                rows = db.execute(
                    """SELECT * FROM chatgpt_import_jobs
                    WHERE agent_key = ? AND status = ?
                    ORDER BY created_at DESC, id DESC
                    LIMIT ? OFFSET ?""",
                    (key, status, limit, offset),
                ).fetchall()
            return [self._chatgpt_import_job_from_row(row) for row in rows]

    def active_chatgpt_import_jobs(self) -> list[ChatGptImportJob]:
        with self.connect() as db:
            rows = db.execute(
                """SELECT * FROM chatgpt_import_jobs
                WHERE status IN ('queued', 'running')
                ORDER BY created_at ASC, id ASC"""
            ).fetchall()
            return [self._chatgpt_import_job_from_row(row) for row in rows]

    @traced("kadan.storage.update_chatgpt_import_job")
    def update_chatgpt_import_job(
        self, key: str, job_id: UUID, value: ChatGptImportJobUpdate
    ) -> ChatGptImportJob:
        with self.connect(write=True) as db:
            self._agent(db, key)
            current = self._chatgpt_import_job(db, key, job_id)
            if value.expected_version is not None:
                self._check_version(current, value.expected_version)
            if current.status == "completed":
                raise StorageError(
                    "Completed ChatGPT import jobs cannot be modified", 409
                )
            next_status = value.status or current.status
            if current.status == "failed" and next_status in {"queued", "running"}:
                self._require_no_other_active_chatgpt_import(db, key, job_id)
            now = utc_now()
            if next_status in {"completed", "failed"}:
                completed_at = value.completed_at or current.completed_at or now
            else:
                completed_at = None

            if value.clear_selected_dot_room_id:
                selected_dot_room_id = None
            elif value.selected_dot_room_id is not None:
                selected_dot_room_id = value.selected_dot_room_id
            else:
                selected_dot_room_id = current.selected_dot_room_id

            if value.clear_staged_zip_path:
                staged_zip_path = None
            elif value.staged_zip_path is not None:
                staged_zip_path = value.staged_zip_path
            else:
                staged_zip_path = current.staged_zip_path

            if value.clear_error:
                error = None
            elif value.error is not None:
                error = value.error
            elif current.status == "failed" and next_status in {"queued", "running"}:
                error = None
            else:
                error = current.error

            updated = current.model_copy(
                update={
                    "status": next_status,
                    "selected_dot_room_id": selected_dot_room_id,
                    "staged_zip_path": staged_zip_path,
                    "progress": (
                        value.progress
                        if value.progress is not None
                        else current.progress
                    ),
                    "checkpoint": (
                        value.checkpoint
                        if value.checkpoint is not None
                        else current.checkpoint
                    ),
                    "summary": (
                        value.summary if value.summary is not None else current.summary
                    ),
                    "error": error,
                    "version": current.version + 1,
                    "updated_at": now,
                    "completed_at": completed_at,
                }
            )
            db.execute(
                """UPDATE chatgpt_import_jobs
                SET status = ?,
                    selected_dot_room_id = ?,
                    staged_zip_path = ?,
                    progress_json = ?,
                    checkpoint_json = ?,
                    summary_json = ?,
                    error = ?,
                    version = ?,
                    updated_at = ?,
                    completed_at = ?
                WHERE agent_key = ? AND id = ?""",
                (
                    updated.status,
                    updated.selected_dot_room_id,
                    updated.staged_zip_path,
                    updated.progress.model_dump_json(),
                    json.dumps(updated.checkpoint, ensure_ascii=False),
                    updated.summary.model_dump_json(),
                    updated.error,
                    updated.version,
                    iso_utc(updated.updated_at),
                    iso_utc(updated.completed_at) if updated.completed_at else None,
                    key,
                    str(job_id),
                ),
            )
            return updated

    @staticmethod
    def _chatgpt_import_ledger_entry_from_row(
        row: sqlite3.Row,
    ) -> ChatGptImportLedgerEntry:
        return ChatGptImportLedgerEntry(
            agent_key=row["agent_key"],
            source_type=row["source_type"],
            source_id=row["source_id"],
            kadan_id=row["kadan_id"],
            source_updated_at=(
                datetime.fromisoformat(row["source_updated_at"])
                if row["source_updated_at"]
                else None
            ),
            metadata=json.loads(row["metadata_json"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    @classmethod
    def _fetch_chatgpt_ledger_map(
        cls,
        db: sqlite3.Connection,
        key: str,
        keys: list[tuple[str, str]],
    ) -> dict[tuple[str, str], ChatGptImportLedgerEntry]:
        by_type: dict[str, list[str]] = {}
        for source_type, source_id in keys:
            by_type.setdefault(source_type, []).append(source_id)
        found: dict[tuple[str, str], ChatGptImportLedgerEntry] = {}
        chunk_size = 400
        for source_type, source_ids in by_type.items():
            for start in range(0, len(source_ids), chunk_size):
                batch = source_ids[start : start + chunk_size]
                placeholders = ",".join("?" for _ in batch)
                rows = db.execute(
                    f"""SELECT agent_key, source_type, source_id, kadan_id,
                               source_updated_at, metadata_json, created_at, updated_at
                        FROM chatgpt_import_ledger
                        WHERE agent_key = ? AND source_type = ?
                          AND source_id IN ({placeholders})""",
                    (key, source_type, *batch),
                ).fetchall()
                for row in rows:
                    entry = cls._chatgpt_import_ledger_entry_from_row(row)
                    found[(entry.source_type, entry.source_id)] = entry
        return found

    def list_chatgpt_import_ledger(
        self,
        key: str,
        *,
        source_type: str | None = None,
        source_id: str | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> list[ChatGptImportLedgerEntry]:
        with self.connect() as db:
            self._agent(db, key)
            clauses = ["agent_key = ?"]
            params: list[object] = [key]
            if source_type is not None:
                clauses.append("source_type = ?")
                params.append(source_type)
            if source_id is not None:
                clauses.append("source_id = ?")
                params.append(source_id)
            params.extend([limit, offset])
            rows = db.execute(
                f"""SELECT agent_key, source_type, source_id, kadan_id,
                           source_updated_at, metadata_json, created_at, updated_at
                    FROM chatgpt_import_ledger
                    WHERE {" AND ".join(clauses)}
                    ORDER BY source_type ASC, source_id ASC
                    LIMIT ? OFFSET ?""",
                params,
            ).fetchall()
            return [self._chatgpt_import_ledger_entry_from_row(row) for row in rows]

    @traced("kadan.storage.lookup_chatgpt_import_ledger")
    def lookup_chatgpt_import_ledger(
        self, key: str, value: ChatGptImportLedgerLookupRequest
    ) -> ChatGptImportLedgerLookupResponse:
        ordered_keys: list[ChatGptImportLedgerKey] = []
        seen: set[tuple[str, str]] = set()
        for item in value.items:
            pair = (item.source_type, item.source_id)
            if pair not in seen:
                seen.add(pair)
                ordered_keys.append(item)
        if value.source_type is not None:
            for source_id in value.source_ids:
                pair = (value.source_type, source_id)
                if pair not in seen:
                    seen.add(pair)
                    ordered_keys.append(
                        ChatGptImportLedgerKey(
                            source_type=value.source_type, source_id=source_id
                        )
                    )
        with self.connect() as db:
            self._agent(db, key)
            if not ordered_keys:
                return ChatGptImportLedgerLookupResponse()
            found = self._fetch_chatgpt_ledger_map(
                db,
                key,
                [(item.source_type, item.source_id) for item in ordered_keys],
            )
            entries: list[ChatGptImportLedgerEntry] = []
            missing: list[ChatGptImportLedgerKey] = []
            for item in ordered_keys:
                existing = found.get((item.source_type, item.source_id))
                if existing is not None:
                    entries.append(existing)
                else:
                    missing.append(item)
            return ChatGptImportLedgerLookupResponse(entries=entries, missing=missing)

    @traced("kadan.storage.upsert_chatgpt_import_ledger")
    def upsert_chatgpt_import_ledger(
        self, key: str, value: ChatGptImportLedgerBulkUpsertRequest
    ) -> ChatGptImportLedgerBulkUpsertResponse:
        deduped: dict[tuple[str, str], object] = {}
        for item in value.entries:
            deduped[(item.source_type, item.source_id)] = item
        ordered_items = list(deduped.values())
        with self.connect(write=True) as db:
            self._agent(db, key)
            existing_map = self._fetch_chatgpt_ledger_map(db, key, list(deduped.keys()))
            now = utc_now()
            now_iso = iso_utc(now)
            rows_to_write: list[
                tuple[str, str, str, str, str | None, str, str, str]
            ] = []
            result_entries: list[ChatGptImportLedgerEntry] = []
            inserted = 0
            updated = 0
            for item in ordered_items:
                pair = (item.source_type, item.source_id)
                existing = existing_map.get(pair)
                source_updated_iso = (
                    iso_utc(item.source_updated_at)
                    if item.source_updated_at is not None
                    else None
                )
                metadata_str = json.dumps(
                    item.metadata,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                )
                if existing is not None:
                    existing_source_updated_iso = (
                        iso_utc(existing.source_updated_at)
                        if existing.source_updated_at is not None
                        else None
                    )
                    existing_metadata_str = json.dumps(
                        existing.metadata,
                        sort_keys=True,
                        separators=(",", ":"),
                        ensure_ascii=False,
                    )
                    if (
                        existing.kadan_id == item.kadan_id
                        and existing_source_updated_iso == source_updated_iso
                        and existing_metadata_str == metadata_str
                    ):
                        result_entries.append(existing)
                        continue
                    updated += 1
                    created_at = existing.created_at
                    created_iso = iso_utc(created_at)
                else:
                    inserted += 1
                    created_at = now
                    created_iso = now_iso
                rows_to_write.append(
                    (
                        key,
                        item.source_type,
                        item.source_id,
                        item.kadan_id,
                        source_updated_iso,
                        metadata_str,
                        created_iso,
                        now_iso,
                    )
                )
                result_entries.append(
                    ChatGptImportLedgerEntry(
                        agent_key=key,
                        source_type=item.source_type,
                        source_id=item.source_id,
                        kadan_id=item.kadan_id,
                        source_updated_at=(
                            datetime.fromisoformat(source_updated_iso)
                            if source_updated_iso is not None
                            else None
                        ),
                        metadata=item.metadata,
                        created_at=created_at,
                        updated_at=now,
                    )
                )
            if rows_to_write:
                db.executemany(
                    """INSERT INTO chatgpt_import_ledger (
                        agent_key, source_type, source_id, kadan_id,
                        source_updated_at, metadata_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(agent_key, source_type, source_id) DO UPDATE SET
                        kadan_id = excluded.kadan_id,
                        source_updated_at = excluded.source_updated_at,
                        metadata_json = excluded.metadata_json,
                        updated_at = excluded.updated_at""",
                    rows_to_write,
                )
            return ChatGptImportLedgerBulkUpsertResponse(
                entries=result_entries,
                inserted=inserted,
                updated=updated,
            )

    # ── Sites, Versions, and Scoped Site State ────────────────────────────────

    @staticmethod
    def _site_version_from_row(
        row: sqlite3.Row, *, include_files: bool = False
    ) -> SiteVersion | SiteVersionDetail:
        base = {
            "id": UUID(row["id"]),
            "site_id": UUID(row["site_id"]),
            "version_number": row["version_number"],
            "summary": row["summary"],
            "entry_file": row["entry_file"],
            "file_count": row["file_count"],
            "total_bytes": row["total_bytes"],
            "source": row["source"],
            "created_at": datetime.fromisoformat(row["created_at"]).astimezone(UTC),
        }
        if include_files:
            files = site_files_adapter.validate_json(row["files_json"])
            return SiteVersionDetail(**base, files=files)
        return SiteVersion(**base)

    @classmethod
    def _site_from_row(cls, db: sqlite3.Connection, row: sqlite3.Row) -> Site:
        current_version_id = (
            UUID(row["current_version_id"]) if row["current_version_id"] else None
        )
        current_version: SiteVersion | None = None
        if current_version_id is not None:
            version_row = db.execute(
                "SELECT * FROM site_versions WHERE site_id = ? AND id = ?",
                (row["id"], str(current_version_id)),
            ).fetchone()
            if version_row is not None:
                parsed = cls._site_version_from_row(version_row, include_files=False)
                assert isinstance(parsed, SiteVersion)
                current_version = parsed
        return Site(
            id=UUID(row["id"]),
            agent_key=row["agent_key"],
            slug=row["slug"],
            title=row["title"],
            description=row["description"],
            current_version_id=current_version_id,
            current_version=current_version,
            state_revision=row["state_revision"],
            created_at=datetime.fromisoformat(row["created_at"]).astimezone(UTC),
            updated_at=datetime.fromisoformat(row["updated_at"]).astimezone(UTC),
        )

    @classmethod
    def _site_row(
        cls,
        db: sqlite3.Connection,
        site_id: UUID,
        agent_key: str | None = None,
    ) -> sqlite3.Row:
        if agent_key is not None:
            cls._agent(db, agent_key)
            row = db.execute(
                "SELECT * FROM sites WHERE id = ? AND agent_key = ?",
                (str(site_id), agent_key),
            ).fetchone()
        else:
            row = db.execute(
                "SELECT * FROM sites WHERE id = ?",
                (str(site_id),),
            ).fetchone()
        if row is None:
            raise StorageError("Site not found", 404)
        return row

    @classmethod
    def _prune_site_versions_in_tx(
        cls,
        db: sqlite3.Connection,
        site_id: str,
        current_version_id: str | None,
        max_retained_versions: int,
    ) -> list[UUID]:
        if max_retained_versions < 1:
            raise StorageError("max_retained_versions must be at least 1", 422)
        rows = db.execute(
            "SELECT id FROM site_versions WHERE site_id = ? ORDER BY version_number DESC",
            (site_id,),
        ).fetchall()
        all_ids = [row["id"] for row in rows]
        if len(all_ids) <= max_retained_versions:
            return []

        keep: set[str] = set()
        if current_version_id is not None and current_version_id in all_ids:
            keep.add(current_version_id)
        for vid in all_ids:
            if len(keep) >= max_retained_versions:
                break
            keep.add(vid)

        pruned_ids = [UUID(vid) for vid in all_ids if vid not in keep]
        if pruned_ids:
            db.executemany(
                "DELETE FROM site_versions WHERE site_id = ? AND id = ?",
                [(site_id, str(vid)) for vid in pruned_ids],
            )
        return pruned_ids

    def list_sites(
        self, agent_key: str | None = None, *, query: str = ""
    ) -> list[Site]:
        with self.connect() as db:
            if agent_key is not None:
                self._agent(db, agent_key)
                rows = db.execute(
                    "SELECT * FROM sites WHERE agent_key = ? ORDER BY updated_at DESC, id ASC",
                    (agent_key,),
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT * FROM sites ORDER BY updated_at DESC, id ASC"
                ).fetchall()
            sites = [self._site_from_row(db, row) for row in rows]
            needle = query.strip().casefold()
            if needle:
                sites = [
                    site
                    for site in sites
                    if needle in site.slug.casefold()
                    or needle in site.title.casefold()
                    or needle in site.description.casefold()
                ]
            return sites

    def get_site(self, site_id: UUID, *, agent_key: str | None = None) -> Site:
        with self.connect() as db:
            row = self._site_row(db, site_id, agent_key)
            return self._site_from_row(db, row)

    def get_site_by_slug(self, slug: str, *, agent_key: str | None = None) -> Site:
        with self.connect() as db:
            if agent_key is not None:
                self._agent(db, agent_key)
                row = db.execute(
                    "SELECT * FROM sites WHERE agent_key = ? AND slug = ?",
                    (agent_key, slug),
                ).fetchone()
                if row is None:
                    raise StorageError("Site not found", 404)
                return self._site_from_row(db, row)
            rows = db.execute(
                "SELECT * FROM sites WHERE slug = ? ORDER BY created_at ASC, id ASC",
                (slug,),
            ).fetchall()
            if not rows:
                raise StorageError("Site not found", 404)
            if len(rows) > 1:
                raise StorageError(
                    f"Multiple agents have a site with slug '{slug}'; specify agent_key",
                    409,
                )
            return self._site_from_row(db, rows[0])

    def create_site(
        self,
        agent_key: str,
        *,
        slug: str,
        title: str,
        description: str = "",
        site_id: UUID | None = None,
        initial_version: tuple[UUID, str, str, SiteSource, list[SiteFileEntry], int]
        | None = None,
    ) -> Site:
        site_uuid = site_id or uuid4()
        now = utc_now()
        now_iso = iso_utc(now)
        with self.connect(write=True) as db:
            self._agent(db, agent_key)
            if db.execute(
                "SELECT 1 FROM sites WHERE agent_key = ? AND slug = ?",
                (agent_key, slug),
            ).fetchone():
                raise StorageError(
                    f"A site with slug '{slug}' already exists for this agent", 409
                )
            if db.execute(
                "SELECT 1 FROM sites WHERE id = ?", (str(site_uuid),)
            ).fetchone():
                raise StorageError("A site with this ID already exists", 409)

            current_version_id: str | None = None
            latest_version_number = 0
            if initial_version is not None:
                (
                    version_id,
                    summary,
                    entry_file,
                    source,
                    files,
                    total_bytes,
                ) = initial_version
                current_version_id = str(version_id)
                latest_version_number = 1

            db.execute(
                """INSERT INTO sites (
                    id, agent_key, slug, title, description, current_version_id,
                    latest_version_number, state_revision, state_updated_at,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, NULL, ?, ?)""",
                (
                    str(site_uuid),
                    agent_key,
                    slug,
                    title,
                    description,
                    current_version_id,
                    latest_version_number,
                    now_iso,
                    now_iso,
                ),
            )
            if initial_version is not None:
                (
                    version_id,
                    summary,
                    entry_file,
                    source,
                    files,
                    total_bytes,
                ) = initial_version
                db.execute(
                    """INSERT INTO site_versions (
                        id, site_id, version_number, summary, entry_file,
                        file_count, total_bytes, source, files_json, created_at
                    ) VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        str(version_id),
                        str(site_uuid),
                        summary,
                        entry_file,
                        len(files),
                        total_bytes,
                        source,
                        site_files_adapter.dump_json(files).decode("utf-8"),
                        now_iso,
                    ),
                )
            row = self._site_row(db, site_uuid, agent_key)
            return self._site_from_row(db, row)

    def update_site(
        self,
        site_id: UUID,
        value: SiteUpdate,
        *,
        agent_key: str | None = None,
    ) -> Site:
        with self.connect(write=True) as db:
            row = self._site_row(db, site_id, agent_key)
            owner_key = row["agent_key"]
            new_slug = value.slug if value.slug is not None else row["slug"]
            new_title = value.title if value.title is not None else row["title"]
            new_description = (
                value.description
                if value.description is not None
                else row["description"]
            )
            if (
                new_slug != row["slug"]
                and db.execute(
                    "SELECT 1 FROM sites WHERE agent_key = ? AND slug = ? AND id != ?",
                    (owner_key, new_slug, str(site_id)),
                ).fetchone()
            ):
                raise StorageError(
                    f"A site with slug '{new_slug}' already exists for this agent",
                    409,
                )
            now_iso = iso_utc(utc_now())
            db.execute(
                """UPDATE sites
                SET slug = ?, title = ?, description = ?, updated_at = ?
                WHERE id = ?""",
                (new_slug, new_title, new_description, now_iso, str(site_id)),
            )
            updated = self._site_row(db, site_id, owner_key)
            return self._site_from_row(db, updated)

    def publish_site_version(
        self,
        site_id: UUID,
        *,
        version_id: UUID,
        summary: str,
        entry_file: str,
        source: SiteSource,
        files: list[SiteFileEntry],
        total_bytes: int,
        activate: bool = True,
        max_retained_versions: int = DEFAULT_SITE_MAX_RETAINED_VERSIONS,
        agent_key: str | None = None,
    ) -> tuple[Site, SiteVersionDetail, list[UUID]]:
        now = utc_now()
        now_iso = iso_utc(now)
        with self.connect(write=True) as db:
            row = self._site_row(db, site_id, agent_key)
            owner_key = row["agent_key"]
            max_existing = db.execute(
                "SELECT COALESCE(MAX(version_number), 0) FROM site_versions WHERE site_id = ?",
                (str(site_id),),
            ).fetchone()[0]
            next_number = max(int(row["latest_version_number"]), int(max_existing)) + 1

            db.execute(
                """INSERT INTO site_versions (
                    id, site_id, version_number, summary, entry_file,
                    file_count, total_bytes, source, files_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    str(version_id),
                    str(site_id),
                    next_number,
                    summary,
                    entry_file,
                    len(files),
                    total_bytes,
                    source,
                    site_files_adapter.dump_json(files).decode("utf-8"),
                    now_iso,
                ),
            )

            new_current_id = str(version_id) if activate else row["current_version_id"]
            db.execute(
                """UPDATE sites
                SET current_version_id = ?, latest_version_number = ?, updated_at = ?
                WHERE id = ?""",
                (new_current_id, next_number, now_iso, str(site_id)),
            )
            pruned_ids = self._prune_site_versions_in_tx(
                db, str(site_id), new_current_id, max_retained_versions
            )

            site_row = self._site_row(db, site_id, owner_key)
            version_row = db.execute(
                "SELECT * FROM site_versions WHERE site_id = ? AND id = ?",
                (str(site_id), str(version_id)),
            ).fetchone()
            assert version_row is not None
            version_detail = self._site_version_from_row(
                version_row, include_files=True
            )
            assert isinstance(version_detail, SiteVersionDetail)
            return self._site_from_row(db, site_row), version_detail, pruned_ids

    def list_site_versions(
        self, site_id: UUID, *, agent_key: str | None = None
    ) -> list[SiteVersion]:
        with self.connect() as db:
            self._site_row(db, site_id, agent_key)
            rows = db.execute(
                "SELECT * FROM site_versions WHERE site_id = ? ORDER BY version_number DESC",
                (str(site_id),),
            ).fetchall()
            result: list[SiteVersion] = []
            for row in rows:
                parsed = self._site_version_from_row(row, include_files=False)
                assert isinstance(parsed, SiteVersion)
                result.append(parsed)
            return result

    def get_site_version(
        self,
        site_id: UUID,
        version_id: UUID,
        *,
        agent_key: str | None = None,
    ) -> SiteVersionDetail:
        with self.connect() as db:
            self._site_row(db, site_id, agent_key)
            row = db.execute(
                "SELECT * FROM site_versions WHERE site_id = ? AND id = ?",
                (str(site_id), str(version_id)),
            ).fetchone()
            if row is None:
                raise StorageError("Site version not found", 404)
            parsed = self._site_version_from_row(row, include_files=True)
            assert isinstance(parsed, SiteVersionDetail)
            return parsed

    def rollback_site(
        self,
        site_id: UUID,
        value: SiteRollback,
        *,
        agent_key: str | None = None,
    ) -> Site:
        with self.connect(write=True) as db:
            row = self._site_row(db, site_id, agent_key)
            owner_key = row["agent_key"]
            if value.version_id is not None:
                target = db.execute(
                    "SELECT id FROM site_versions WHERE site_id = ? AND id = ?",
                    (str(site_id), str(value.version_id)),
                ).fetchone()
            else:
                target = db.execute(
                    "SELECT id FROM site_versions WHERE site_id = ? AND version_number = ?",
                    (str(site_id), value.version_number),
                ).fetchone()
            if target is None:
                raise StorageError("Site version not found", 404)
            now_iso = iso_utc(utc_now())
            db.execute(
                "UPDATE sites SET current_version_id = ?, updated_at = ? WHERE id = ?",
                (target["id"], now_iso, str(site_id)),
            )
            updated = self._site_row(db, site_id, owner_key)
            return self._site_from_row(db, updated)

    def prune_site_versions(
        self,
        site_id: UUID,
        max_retained_versions: int,
        *,
        agent_key: str | None = None,
    ) -> list[UUID]:
        with self.connect(write=True) as db:
            row = self._site_row(db, site_id, agent_key)
            return self._prune_site_versions_in_tx(
                db,
                str(site_id),
                row["current_version_id"],
                max_retained_versions,
            )

    def delete_site(self, site_id: UUID, *, agent_key: str | None = None) -> UUID:
        with self.connect(write=True) as db:
            self._site_row(db, site_id, agent_key)
            db.execute("DELETE FROM site_state WHERE site_id = ?", (str(site_id),))
            db.execute("DELETE FROM site_versions WHERE site_id = ?", (str(site_id),))
            db.execute("DELETE FROM sites WHERE id = ?", (str(site_id),))
            return site_id

    @staticmethod
    def _site_state_snapshot_from_db(
        db: sqlite3.Connection, site_row: sqlite3.Row
    ) -> SiteStateSnapshot:
        site_id = UUID(site_row["id"])
        rows = db.execute(
            "SELECT key, value_json, size_bytes, updated_at FROM site_state WHERE site_id = ? ORDER BY key ASC",
            (site_row["id"],),
        ).fetchall()
        values: dict[str, JsonValue] = {}
        entries: list[SiteStateItem] = []
        total_bytes = 0
        for row in rows:
            decoded = json.loads(row["value_json"])
            size = int(row["size_bytes"])
            total_bytes += size
            updated_at = datetime.fromisoformat(row["updated_at"]).astimezone(UTC)
            values[row["key"]] = decoded
            entries.append(
                SiteStateItem(
                    key=row["key"],
                    value=decoded,
                    size_bytes=size,
                    updated_at=updated_at,
                )
            )
        state_updated_at = (
            datetime.fromisoformat(site_row["state_updated_at"]).astimezone(UTC)
            if site_row["state_updated_at"]
            else None
        )
        return SiteStateSnapshot(
            site_id=site_id,
            revision=int(site_row["state_revision"]),
            updated_at=state_updated_at,
            values=values,
            entries=entries,
            key_count=len(entries),
            total_bytes=total_bytes,
        )

    @staticmethod
    def _check_expected_state_revision(
        site_row: sqlite3.Row, expected_revision: int | None
    ) -> None:
        if (
            expected_revision is not None
            and int(site_row["state_revision"]) != expected_revision
        ):
            raise StorageError(
                f"Site state revision conflict: expected {expected_revision}, current is {site_row['state_revision']}",
                409,
            )

    def get_site_state(
        self, site_id: UUID, *, agent_key: str | None = None
    ) -> SiteStateSnapshot:
        with self.connect() as db:
            site_row = self._site_row(db, site_id, agent_key)
            return self._site_state_snapshot_from_db(db, site_row)

    def get_site_state_key(
        self,
        site_id: UUID,
        state_key: str,
        *,
        agent_key: str | None = None,
    ) -> SiteStateEntry:
        validated_key = _validate_site_state_key(state_key)
        with self.connect() as db:
            site_row = self._site_row(db, site_id, agent_key)
            row = db.execute(
                "SELECT key, value_json, size_bytes, updated_at FROM site_state WHERE site_id = ? AND key = ?",
                (str(site_id), validated_key),
            ).fetchone()
            if row is None:
                raise StorageError(f"Site state key '{validated_key}' not found", 404)
            return SiteStateEntry(
                site_id=site_id,
                key=row["key"],
                value=json.loads(row["value_json"]),
                size_bytes=int(row["size_bytes"]),
                revision=int(site_row["state_revision"]),
                updated_at=datetime.fromisoformat(row["updated_at"]).astimezone(UTC),
            )

    def put_site_state(
        self,
        site_id: UUID,
        value: SiteStatePut,
        *,
        agent_key: str | None = None,
    ) -> SiteStateSnapshot:
        if len(value.values) > SITE_STATE_MAX_KEYS:
            raise StorageError(
                f"Site state cannot exceed {SITE_STATE_MAX_KEYS} keys", 413
            )
        encoded_items: list[tuple[str, str, int]] = []
        total_bytes = 0
        for raw_key, raw_val in value.values.items():
            clean_key = _validate_site_state_key(raw_key)
            serialized, size_bytes = _serialize_site_state_value(clean_key, raw_val)
            total_bytes += size_bytes
            if total_bytes > SITE_STATE_MAX_TOTAL_BYTES:
                raise StorageError(
                    f"Site state exceeds the {SITE_STATE_MAX_TOTAL_BYTES}-byte per-site limit",
                    413,
                )
            encoded_items.append((clean_key, serialized, size_bytes))

        now_iso = iso_utc(utc_now())
        with self.connect(write=True) as db:
            site_row = self._site_row(db, site_id, agent_key)
            self._check_expected_state_revision(site_row, value.expected_revision)
            new_revision = int(site_row["state_revision"]) + 1
            db.execute("DELETE FROM site_state WHERE site_id = ?", (str(site_id),))
            db.executemany(
                """INSERT INTO site_state (site_id, key, value_json, size_bytes, updated_at)
                VALUES (?, ?, ?, ?, ?)""",
                [
                    (str(site_id), key, serialized, size_bytes, now_iso)
                    for key, serialized, size_bytes in encoded_items
                ],
            )
            db.execute(
                "UPDATE sites SET state_revision = ?, state_updated_at = ? WHERE id = ?",
                (new_revision, now_iso, str(site_id)),
            )
            updated_row = self._site_row(db, site_id, site_row["agent_key"])
            return self._site_state_snapshot_from_db(db, updated_row)

    def put_site_state_key(
        self,
        site_id: UUID,
        state_key: str,
        value: SiteStateKeyPut,
        *,
        agent_key: str | None = None,
    ) -> SiteStateEntry:
        clean_key = _validate_site_state_key(state_key)
        serialized, size_bytes = _serialize_site_state_value(clean_key, value.value)
        now = utc_now()
        now_iso = iso_utc(now)
        with self.connect(write=True) as db:
            site_row = self._site_row(db, site_id, agent_key)
            self._check_expected_state_revision(site_row, value.expected_revision)

            existing_rows = db.execute(
                "SELECT key, size_bytes FROM site_state WHERE site_id = ?",
                (str(site_id),),
            ).fetchall()
            sizes = {row["key"]: int(row["size_bytes"]) for row in existing_rows}
            sizes[clean_key] = size_bytes
            if len(sizes) > SITE_STATE_MAX_KEYS:
                raise StorageError(
                    f"Site state cannot exceed {SITE_STATE_MAX_KEYS} keys", 413
                )
            if sum(sizes.values()) > SITE_STATE_MAX_TOTAL_BYTES:
                raise StorageError(
                    f"Site state exceeds the {SITE_STATE_MAX_TOTAL_BYTES}-byte per-site limit",
                    413,
                )

            new_revision = int(site_row["state_revision"]) + 1
            db.execute(
                """INSERT INTO site_state (site_id, key, value_json, size_bytes, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(site_id, key) DO UPDATE SET
                    value_json = excluded.value_json,
                    size_bytes = excluded.size_bytes,
                    updated_at = excluded.updated_at""",
                (str(site_id), clean_key, serialized, size_bytes, now_iso),
            )
            db.execute(
                "UPDATE sites SET state_revision = ?, state_updated_at = ? WHERE id = ?",
                (new_revision, now_iso, str(site_id)),
            )
            return SiteStateEntry(
                site_id=site_id,
                key=clean_key,
                value=json.loads(serialized),
                size_bytes=size_bytes,
                revision=new_revision,
                updated_at=now,
            )

    def patch_site_state(
        self,
        site_id: UUID,
        value: SiteStatePatch,
        *,
        agent_key: str | None = None,
    ) -> SiteStateSnapshot:
        encoded_updates: dict[str, tuple[str, int]] = {}
        for raw_key, raw_val in value.values.items():
            clean_key = _validate_site_state_key(raw_key)
            encoded_updates[clean_key] = _serialize_site_state_value(clean_key, raw_val)
        delete_keys = [_validate_site_state_key(k) for k in value.delete_keys]

        now_iso = iso_utc(utc_now())
        with self.connect(write=True) as db:
            site_row = self._site_row(db, site_id, agent_key)
            self._check_expected_state_revision(site_row, value.expected_revision)

            existing_rows = db.execute(
                "SELECT key, size_bytes FROM site_state WHERE site_id = ?",
                (str(site_id),),
            ).fetchall()
            sizes = {row["key"]: int(row["size_bytes"]) for row in existing_rows}

            deleted_any = False
            for key in delete_keys:
                if key in sizes:
                    del sizes[key]
                    deleted_any = True
            for key, (_, size_bytes) in encoded_updates.items():
                sizes[key] = size_bytes

            if len(sizes) > SITE_STATE_MAX_KEYS:
                raise StorageError(
                    f"Site state cannot exceed {SITE_STATE_MAX_KEYS} keys", 413
                )
            if sum(sizes.values()) > SITE_STATE_MAX_TOTAL_BYTES:
                raise StorageError(
                    f"Site state exceeds the {SITE_STATE_MAX_TOTAL_BYTES}-byte per-site limit",
                    413,
                )

            if not encoded_updates and not deleted_any:
                return self._site_state_snapshot_from_db(db, site_row)

            if delete_keys:
                db.executemany(
                    "DELETE FROM site_state WHERE site_id = ? AND key = ?",
                    [(str(site_id), key) for key in delete_keys],
                )
            if encoded_updates:
                db.executemany(
                    """INSERT INTO site_state (site_id, key, value_json, size_bytes, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(site_id, key) DO UPDATE SET
                        value_json = excluded.value_json,
                        size_bytes = excluded.size_bytes,
                        updated_at = excluded.updated_at""",
                    [
                        (str(site_id), key, serialized, size_bytes, now_iso)
                        for key, (serialized, size_bytes) in encoded_updates.items()
                    ],
                )
            new_revision = int(site_row["state_revision"]) + 1
            db.execute(
                "UPDATE sites SET state_revision = ?, state_updated_at = ? WHERE id = ?",
                (new_revision, now_iso, str(site_id)),
            )
            updated_row = self._site_row(db, site_id, site_row["agent_key"])
            return self._site_state_snapshot_from_db(db, updated_row)

    def delete_site_state_key(
        self,
        site_id: UUID,
        state_key: str,
        *,
        expected_revision: int | None = None,
        agent_key: str | None = None,
    ) -> SiteStateKeyDeleteResult:
        clean_key = _validate_site_state_key(state_key)
        now = utc_now()
        now_iso = iso_utc(now)
        with self.connect(write=True) as db:
            site_row = self._site_row(db, site_id, agent_key)
            self._check_expected_state_revision(site_row, expected_revision)
            cursor = db.execute(
                "DELETE FROM site_state WHERE site_id = ? AND key = ?",
                (str(site_id), clean_key),
            )
            if cursor.rowcount == 0:
                existing_updated_at = (
                    datetime.fromisoformat(site_row["state_updated_at"]).astimezone(UTC)
                    if site_row["state_updated_at"]
                    else None
                )
                return SiteStateKeyDeleteResult(
                    site_id=site_id,
                    key=clean_key,
                    deleted=False,
                    revision=int(site_row["state_revision"]),
                    updated_at=existing_updated_at,
                )
            new_revision = int(site_row["state_revision"]) + 1
            db.execute(
                "UPDATE sites SET state_revision = ?, state_updated_at = ? WHERE id = ?",
                (new_revision, now_iso, str(site_id)),
            )
            return SiteStateKeyDeleteResult(
                site_id=site_id,
                key=clean_key,
                deleted=True,
                revision=new_revision,
                updated_at=now,
            )

    def clear_site_state(
        self,
        site_id: UUID,
        *,
        expected_revision: int | None = None,
        agent_key: str | None = None,
    ) -> SiteStateSnapshot:
        now_iso = iso_utc(utc_now())
        with self.connect(write=True) as db:
            site_row = self._site_row(db, site_id, agent_key)
            self._check_expected_state_revision(site_row, expected_revision)
            cursor = db.execute(
                "DELETE FROM site_state WHERE site_id = ?", (str(site_id),)
            )
            if cursor.rowcount > 0:
                new_revision = int(site_row["state_revision"]) + 1
                db.execute(
                    "UPDATE sites SET state_revision = ?, state_updated_at = ? WHERE id = ?",
                    (new_revision, now_iso, str(site_id)),
                )
                site_row = self._site_row(db, site_id, site_row["agent_key"])
            return self._site_state_snapshot_from_db(db, site_row)

    def _export_sites(self, db: sqlite3.Connection, key: str) -> list[ExportSite]:
        site_rows = db.execute(
            "SELECT * FROM sites WHERE agent_key = ? ORDER BY created_at ASC, id ASC",
            (key,),
        ).fetchall()
        exported: list[ExportSite] = []
        for site_row in site_rows:
            site = self._site_from_row(db, site_row)
            version_rows = db.execute(
                "SELECT * FROM site_versions WHERE site_id = ? ORDER BY version_number ASC",
                (site_row["id"],),
            ).fetchall()
            versions: list[SiteVersionDetail] = []
            for version_row in version_rows:
                parsed = self._site_version_from_row(version_row, include_files=True)
                assert isinstance(parsed, SiteVersionDetail)
                versions.append(parsed)
            state_snapshot = self._site_state_snapshot_from_db(db, site_row)
            exported.append(
                ExportSite(
                    site=site,
                    versions=versions,
                    state_revision=state_snapshot.revision,
                    state_updated_at=state_snapshot.updated_at,
                    state=state_snapshot.entries,
                )
            )
        return exported

    def restore_exported_site(self, agent_key: str, exported: ExportSite) -> Site:
        """Persist a restored ExportSite (metadata, versions, and state) atomically."""
        if len(exported.state) > SITE_STATE_MAX_KEYS:
            raise StorageError(
                f"Restored site state exceeds {SITE_STATE_MAX_KEYS} keys", 413
            )
        encoded_state: list[tuple[str, str, int, str]] = []
        total_state_bytes = 0
        seen_state_keys: set[str] = set()
        for item in exported.state:
            clean_key = _validate_site_state_key(item.key)
            if clean_key in seen_state_keys:
                raise StorageError(
                    f"Duplicate state key '{clean_key}' in restored site", 422
                )
            seen_state_keys.add(clean_key)
            serialized, size_bytes = _serialize_site_state_value(clean_key, item.value)
            total_state_bytes += size_bytes
            if total_state_bytes > SITE_STATE_MAX_TOTAL_BYTES:
                raise StorageError(
                    f"Restored site state exceeds {SITE_STATE_MAX_TOTAL_BYTES} bytes",
                    413,
                )
            encoded_state.append(
                (clean_key, serialized, size_bytes, iso_utc(item.updated_at))
            )

        site_meta = exported.site
        version_ids = {v.id for v in exported.versions}
        if (
            site_meta.current_version_id is not None
            and site_meta.current_version_id not in version_ids
        ):
            raise StorageError(
                "Restored site current_version_id does not match any exported version",
                422,
            )
        latest_version_number = max(
            (v.version_number for v in exported.versions), default=0
        )

        with self.connect(write=True) as db:
            self._agent(db, agent_key)
            if db.execute(
                "SELECT 1 FROM sites WHERE id = ?", (str(site_meta.id),)
            ).fetchone():
                raise StorageError(f"Site '{site_meta.id}' already exists", 409)
            if db.execute(
                "SELECT 1 FROM sites WHERE agent_key = ? AND slug = ?",
                (agent_key, site_meta.slug),
            ).fetchone():
                raise StorageError(
                    f"A site with slug '{site_meta.slug}' already exists for this agent",
                    409,
                )
            db.execute(
                """INSERT INTO sites (
                    id, agent_key, slug, title, description, current_version_id,
                    latest_version_number, state_revision, state_updated_at,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    str(site_meta.id),
                    agent_key,
                    site_meta.slug,
                    site_meta.title,
                    site_meta.description,
                    str(site_meta.current_version_id)
                    if site_meta.current_version_id is not None
                    else None,
                    latest_version_number,
                    exported.state_revision,
                    iso_utc(exported.state_updated_at)
                    if exported.state_updated_at is not None
                    else None,
                    iso_utc(site_meta.created_at),
                    iso_utc(site_meta.updated_at),
                ),
            )
            for version in exported.versions:
                if version.site_id != site_meta.id:
                    raise StorageError(
                        "Restored site version site_id does not match site", 422
                    )
                db.execute(
                    """INSERT INTO site_versions (
                        id, site_id, version_number, summary, entry_file,
                        file_count, total_bytes, source, files_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        str(version.id),
                        str(site_meta.id),
                        version.version_number,
                        version.summary,
                        version.entry_file,
                        len(version.files),
                        sum(entry.size_bytes for entry in version.files),
                        version.source,
                        site_files_adapter.dump_json(version.files).decode("utf-8"),
                        iso_utc(version.created_at),
                    ),
                )
            db.executemany(
                """INSERT INTO site_state (site_id, key, value_json, size_bytes, updated_at)
                VALUES (?, ?, ?, ?, ?)""",
                [
                    (str(site_meta.id), k, val_json, size_bytes, updated_iso)
                    for k, val_json, size_bytes, updated_iso in encoded_state
                ],
            )
            row = self._site_row(db, site_meta.id, agent_key)
            return self._site_from_row(db, row)

    # ── Regular Chat (isolated multi-thread chats) ───────────────────────────

    MAX_REGULAR_CHAT_OFFSET = 1_000_000

    @staticmethod
    def _regular_chat_thread(
        db: sqlite3.Connection, key: str, thread_id: UUID
    ) -> RegularChatThread:
        row = db.execute(
            "SELECT data FROM regular_chat_threads WHERE agent_key = ? AND id = ?",
            (key, str(thread_id)),
        ).fetchone()
        if row is None:
            raise StorageError("Regular chat thread not found", 404)
        return RegularChatThread.model_validate_json(row[0])

    @staticmethod
    def _save_regular_chat_thread(
        db: sqlite3.Connection, thread: RegularChatThread
    ) -> None:
        db.execute(
            """INSERT INTO regular_chat_threads (
                id, agent_key, title, external_source, external_id,
                memory_cursor, message_count, last_message_at,
                created_at, updated_at, data
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                title=excluded.title,
                external_source=excluded.external_source,
                external_id=excluded.external_id,
                memory_cursor=excluded.memory_cursor,
                message_count=excluded.message_count,
                last_message_at=excluded.last_message_at,
                updated_at=excluded.updated_at,
                data=excluded.data""",
            (
                str(thread.id),
                thread.agent_key,
                thread.title,
                thread.external_source,
                thread.external_id,
                str(thread.memory_cursor) if thread.memory_cursor is not None else None,
                thread.message_count,
                iso_utc(thread.last_message_at)
                if thread.last_message_at is not None
                else None,
                iso_utc(thread.created_at),
                iso_utc(thread.updated_at),
                thread.model_dump_json(),
            ),
        )

    @staticmethod
    def _sync_regular_chat_search(
        db: sqlite3.Connection, thread: RegularChatThread
    ) -> None:
        thread_id = str(thread.id)
        db.execute(
            "DELETE FROM regular_chat_search WHERE thread_id = ?",
            (thread_id,),
        )
        contents = [
            row[0]
            for row in db.execute(
                "SELECT content FROM regular_chat_messages WHERE thread_id = ? ORDER BY seq ASC",
                (thread_id,),
            ).fetchall()
            if row[0]
        ]
        db.execute(
            "INSERT INTO regular_chat_search (thread_id, agent_key, title, content) "
            "VALUES (?, ?, ?, ?)",
            (thread_id, thread.agent_key, thread.title, "\n".join(contents)),
        )

    def _backfill_regular_chat_search(self, db: sqlite3.Connection) -> None:
        db.execute(
            "DELETE FROM regular_chat_search "
            "WHERE thread_id NOT IN (SELECT id FROM regular_chat_threads)"
        )
        cursor = db.execute(
            "SELECT data FROM regular_chat_threads "
            "WHERE id NOT IN (SELECT thread_id FROM regular_chat_search)"
        )
        if cursor is None:
            return
        for row in cursor.fetchall():
            thread = RegularChatThread.model_validate_json(row[0])
            self._sync_regular_chat_search(db, thread)

    @staticmethod
    def _encode_regular_chat_cursor(thread: RegularChatThread) -> str:
        payload = {"u": iso_utc(thread.updated_at), "i": str(thread.id)}
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    @staticmethod
    def _decode_regular_chat_cursor(cursor: str) -> tuple[str, str]:
        if not cursor or len(cursor) > 512:
            raise StorageError("Invalid pagination cursor", 422)
        try:
            padding = "=" * (-len(cursor) % 4)
            payload = json.loads(
                base64.urlsafe_b64decode((cursor + padding).encode("ascii")).decode(
                    "utf-8"
                )
            )
        except (ValueError, UnicodeDecodeError) as error:
            raise StorageError("Invalid pagination cursor", 422) from error
        if not isinstance(payload, dict) or set(payload) != {"u", "i"}:
            raise StorageError("Invalid pagination cursor", 422)
        try:
            updated_raw = payload["u"]
            thread_id_raw = payload["i"]
            if not isinstance(updated_raw, str) or not isinstance(thread_id_raw, str):
                raise TypeError("Invalid cursor field types")
            updated_dt = _require_aware(datetime.fromisoformat(updated_raw), "cursor")
            assert updated_dt is not None
            thread_id = str(UUID(thread_id_raw))
            return (iso_utc(updated_dt), thread_id)
        except (KeyError, ValueError, TypeError) as error:
            raise StorageError("Invalid pagination cursor", 422) from error

    @traced("kadan.storage.create_regular_chat_thread")
    def create_regular_chat_thread(
        self, key: str, value: RegularChatThreadInput
    ) -> RegularChatThreadWriteResult:
        with self.connect(write=True) as db:
            self._agent(db, key)
            if value.external_source is not None and value.external_id is not None:
                existing_row = db.execute(
                    "SELECT data FROM regular_chat_threads "
                    "WHERE agent_key = ? AND external_source = ? AND external_id = ?",
                    (key, value.external_source, value.external_id),
                ).fetchone()
                if existing_row is not None:
                    existing = RegularChatThread.model_validate_json(existing_row[0])
                    if value.id is not None and value.id != existing.id:
                        raise StorageError(
                            "This external thread ID already belongs to a different thread",
                            409,
                            code="idempotency_conflict",
                        )
                    return RegularChatThreadWriteResult(thread=existing, created=False)

            thread_id = value.id or uuid4()
            existing_id_row = db.execute(
                "SELECT data FROM regular_chat_threads WHERE id = ?",
                (str(thread_id),),
            ).fetchone()
            if existing_id_row is not None:
                existing = RegularChatThread.model_validate_json(existing_id_row[0])
                if (
                    existing.agent_key == key
                    and existing.external_source == value.external_source
                    and existing.external_id == value.external_id
                    and existing.title == value.title
                    and (
                        value.created_at is None
                        or existing.created_at == value.created_at
                    )
                ):
                    return RegularChatThreadWriteResult(thread=existing, created=False)
                raise StorageError(
                    "This regular chat thread ID already exists",
                    409,
                    code="idempotency_conflict",
                )

            now = utc_now()
            created_at = value.created_at or now
            updated_at = value.updated_at or created_at
            thread = RegularChatThread(
                id=thread_id,
                agent_key=key,
                conversation_scope="regular_chat",
                title=value.title,
                external_source=value.external_source,
                external_id=value.external_id,
                memory_cursor=None,
                memory_cursor_seq=0,
                message_count=0,
                last_message_at=None,
                version=1,
                created_at=created_at,
                updated_at=updated_at,
            )
            self._save_regular_chat_thread(db, thread)
            self._sync_regular_chat_search(db, thread)
            return RegularChatThreadWriteResult(thread=thread, created=True)

    def get_regular_chat_thread(self, key: str, thread_id: UUID) -> RegularChatThread:
        with self.connect() as db:
            self._agent(db, key)
            return self._regular_chat_thread(db, key, thread_id)

    def list_regular_chat_threads(
        self,
        key: str,
        *,
        query: str = "",
        external_source: str | None = None,
        external_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
        cursor: str | None = None,
    ) -> RegularChatThreadPage:
        if limit < 1 or limit > 200:
            raise StorageError("Limit must be between 1 and 200", 422)
        if offset < 0 or offset > self.MAX_REGULAR_CHAT_OFFSET:
            raise StorageError(
                f"Offset must be between 0 and {self.MAX_REGULAR_CHAT_OFFSET}", 422
            )
        if cursor is not None and offset > 0:
            raise StorageError("Specify cursor or offset, not both", 422)

        source_filter: str | None = None
        if external_source is not None:
            source_filter = external_source.strip()
            if not source_filter:
                raise StorageError("external_source cannot be blank", 422)
        ext_id_filter: str | None = None
        if external_id is not None:
            ext_id_filter = external_id.strip()
            if not ext_id_filter:
                raise StorageError("external_id cannot be blank", 422)

        cursor_key = (
            self._decode_regular_chat_cursor(cursor) if cursor is not None else None
        )

        with self.connect() as db:
            self._agent(db, key)
            clauses = ["t.agent_key = ?"]
            params: list[object] = [key]
            if source_filter is not None:
                clauses.append("t.external_source = ?")
                params.append(source_filter)
            if ext_id_filter is not None:
                clauses.append("t.external_id = ?")
                params.append(ext_id_filter)
            expression = search_expression(query)
            if query.strip() and not expression:
                return RegularChatThreadPage(
                    items=[], total=0, has_more=False, next_cursor=None
                )
            if expression:
                clauses.append(
                    "t.id IN ("
                    "SELECT thread_id FROM regular_chat_search "
                    "WHERE regular_chat_search MATCH ? AND agent_key = ?"
                    ")"
                )
                params.extend([expression, key])

            where_sql = " AND ".join(clauses)
            total = int(
                db.execute(
                    f"SELECT count(*) FROM regular_chat_threads t WHERE {where_sql}",
                    params,
                ).fetchone()[0]
            )

            page_clauses = list(clauses)
            page_params = list(params)
            if cursor_key is not None:
                cursor_updated, cursor_id = cursor_key
                page_clauses.append(
                    "(t.updated_at < ? OR (t.updated_at = ? AND t.id < ?))"
                )
                page_params.extend([cursor_updated, cursor_updated, cursor_id])
                page_where_sql = " AND ".join(page_clauses)
                rows = db.execute(
                    f"SELECT t.data FROM regular_chat_threads t WHERE {page_where_sql} "
                    "ORDER BY t.updated_at DESC, t.id DESC LIMIT ?",
                    [*page_params, limit + 1],
                ).fetchall()
            else:
                rows = db.execute(
                    f"SELECT t.data FROM regular_chat_threads t WHERE {where_sql} "
                    "ORDER BY t.updated_at DESC, t.id DESC LIMIT ? OFFSET ?",
                    [*page_params, limit + 1, offset],
                ).fetchall()

            has_more = len(rows) > limit
            items = [
                RegularChatThread.model_validate_json(row[0]) for row in rows[:limit]
            ]
            next_cursor = (
                self._encode_regular_chat_cursor(items[-1])
                if has_more and items
                else None
            )
            return RegularChatThreadPage(
                items=items,
                total=total,
                has_more=has_more,
                next_cursor=next_cursor,
            )

    @traced("kadan.storage.rename_regular_chat_thread")
    def rename_regular_chat_thread(
        self, key: str, thread_id: UUID, value: RegularChatThreadUpdate
    ) -> RegularChatThread:
        with self.connect(write=True) as db:
            self._agent(db, key)
            current = self._regular_chat_thread(db, key, thread_id)
            if (
                value.expected_version is not None
                and current.version != value.expected_version
            ):
                raise StorageError(
                    "This regular chat thread changed. Reload it before saving again.",
                    409,
                )
            now = utc_now()
            updated_at = (
                current.updated_at
                if value.preserve_updated_at
                else max(current.updated_at, now)
            )
            updated = current.model_copy(
                update={
                    "title": value.title,
                    "version": current.version + 1,
                    "updated_at": updated_at,
                }
            )
            self._save_regular_chat_thread(db, updated)
            self._sync_regular_chat_search(db, updated)
            return updated

    @traced("kadan.storage.delete_regular_chat_thread")
    def delete_regular_chat_thread(
        self, key: str, thread_id: UUID, *, expected_version: int | None = None
    ) -> None:
        with self.connect(write=True) as db:
            self._agent(db, key)
            current = self._regular_chat_thread(db, key, thread_id)
            if expected_version is not None and current.version != expected_version:
                raise StorageError(
                    "This regular chat thread changed. Reload it before deleting.",
                    409,
                )
            db.execute(
                "DELETE FROM regular_chat_search WHERE thread_id = ?",
                (str(thread_id),),
            )
            db.execute(
                "DELETE FROM regular_chat_messages WHERE thread_id = ?",
                (str(thread_id),),
            )
            db.execute(
                "DELETE FROM regular_chat_threads WHERE agent_key = ? AND id = ?",
                (key, str(thread_id)),
            )

    def list_regular_chat_messages(
        self,
        key: str,
        thread_id: UUID,
        *,
        after_seq: int | None = None,
        before_seq: int | None = None,
        offset: int | None = None,
        limit: int = 100,
    ) -> RegularChatMessagesPage:
        if limit < 1 or limit > 500:
            raise StorageError("Limit must be between 1 and 500", 422)
        if offset is not None:
            if offset < 0 or offset > self.MAX_REGULAR_CHAT_OFFSET:
                raise StorageError(
                    f"Offset must be between 0 and {self.MAX_REGULAR_CHAT_OFFSET}",
                    422,
                )
            if after_seq is not None or before_seq is not None:
                raise StorageError(
                    "Specify either offset or after_seq/before_seq, not both", 422
                )
        if after_seq is not None and after_seq < 0:
            raise StorageError("after_seq must be at least 0", 422)
        if before_seq is not None and before_seq < 1:
            raise StorageError("before_seq must be at least 1", 422)

        with self.connect() as db:
            self._agent(db, key)
            thread = self._regular_chat_thread(db, key, thread_id)
            stats_row = db.execute(
                "SELECT count(*), COALESCE(MAX(seq), 0) "
                "FROM regular_chat_messages WHERE thread_id = ?",
                (str(thread_id),),
            ).fetchone()
            total = int(stats_row[0]) if stats_row else 0
            latest_seq = int(stats_row[1]) if stats_row else 0
            fetch_limit = limit + 1
            next_after_seq: int | None = None
            next_before_seq: int | None = None

            if offset is not None:
                rows = db.execute(
                    "SELECT data FROM regular_chat_messages "
                    "WHERE thread_id = ? ORDER BY seq ASC LIMIT ? OFFSET ?",
                    (str(thread_id), fetch_limit, offset),
                ).fetchall()
                has_more = len(rows) > limit
                messages = [
                    RegularChatMessage.model_validate_json(row[0])
                    for row in rows[:limit]
                ]
                if has_more and messages:
                    next_after_seq = messages[-1].seq
                if offset > 0 and messages:
                    next_before_seq = messages[0].seq
            elif after_seq is not None and before_seq is not None:
                rows = db.execute(
                    "SELECT data FROM regular_chat_messages "
                    "WHERE thread_id = ? AND seq > ? AND seq < ? "
                    "ORDER BY seq ASC LIMIT ?",
                    (str(thread_id), after_seq, before_seq, fetch_limit),
                ).fetchall()
                has_more = len(rows) > limit
                messages = [
                    RegularChatMessage.model_validate_json(row[0])
                    for row in rows[:limit]
                ]
                if has_more and messages:
                    next_after_seq = messages[-1].seq
            elif after_seq is not None:
                rows = db.execute(
                    "SELECT data FROM regular_chat_messages "
                    "WHERE thread_id = ? AND seq > ? ORDER BY seq ASC LIMIT ?",
                    (str(thread_id), after_seq, fetch_limit),
                ).fetchall()
                has_more = len(rows) > limit
                messages = [
                    RegularChatMessage.model_validate_json(row[0])
                    for row in rows[:limit]
                ]
                if has_more and messages:
                    next_after_seq = messages[-1].seq
            elif before_seq is not None:
                rows = db.execute(
                    "SELECT data FROM regular_chat_messages "
                    "WHERE thread_id = ? AND seq < ? ORDER BY seq DESC LIMIT ?",
                    (str(thread_id), before_seq, fetch_limit),
                ).fetchall()
                has_more = len(rows) > limit
                messages = [
                    RegularChatMessage.model_validate_json(row[0])
                    for row in reversed(rows[:limit])
                ]
                if has_more and messages:
                    next_before_seq = messages[0].seq
            else:
                rows = db.execute(
                    "SELECT data FROM regular_chat_messages "
                    "WHERE thread_id = ? ORDER BY seq DESC LIMIT ?",
                    (str(thread_id), fetch_limit),
                ).fetchall()
                has_more = len(rows) > limit
                messages = [
                    RegularChatMessage.model_validate_json(row[0])
                    for row in reversed(rows[:limit])
                ]
                if has_more and messages:
                    next_before_seq = messages[0].seq

            return RegularChatMessagesPage(
                thread=thread,
                messages=messages,
                total=total,
                latest_seq=latest_seq,
                has_more=has_more,
                next_after_seq=next_after_seq,
                next_before_seq=next_before_seq,
            )

    @staticmethod
    def _regular_chat_message_matches(
        existing: RegularChatMessage, value: RegularChatMessageInput
    ) -> bool:
        return (
            existing.role == value.role
            and existing.content == value.content
            and existing.attachment_ids == value.attachment_ids
            and existing.sources == value.sources
            and (value.created_at is None or existing.created_at == value.created_at)
        )

    def _append_regular_chat_message_tx(
        self,
        db: sqlite3.Connection,
        key: str,
        thread: RegularChatThread,
        value: RegularChatMessageInput,
        *,
        expected_version: int | None = None,
        sync_search: bool = True,
    ) -> tuple[RegularChatThread, RegularChatMessage, bool]:
        if value.external_id is not None:
            existing_row = db.execute(
                "SELECT data FROM regular_chat_messages "
                "WHERE thread_id = ? AND external_id = ?",
                (str(thread.id), value.external_id),
            ).fetchone()
            if existing_row is not None:
                existing = RegularChatMessage.model_validate_json(existing_row[0])
                if value.id is not None and value.id != existing.id:
                    raise StorageError(
                        "This external_id already belongs to a different message ID",
                        409,
                        code="idempotency_conflict",
                    )
                if not self._regular_chat_message_matches(existing, value):
                    raise StorageError(
                        "This external_id was already used for a different message",
                        409,
                        code="idempotency_conflict",
                    )
                return thread, existing, False

        if value.id is not None:
            existing_id_row = db.execute(
                "SELECT data FROM regular_chat_messages WHERE id = ?",
                (str(value.id),),
            ).fetchone()
            if existing_id_row is not None:
                existing = RegularChatMessage.model_validate_json(existing_id_row[0])
                if (
                    existing.thread_id == thread.id
                    and existing.agent_key == key
                    and existing.external_id == value.external_id
                    and self._regular_chat_message_matches(existing, value)
                ):
                    return thread, existing, False
                raise StorageError(
                    "This message ID already exists",
                    409,
                    code="idempotency_conflict",
                )

        effective_expected = (
            expected_version if expected_version is not None else value.expected_version
        )
        if effective_expected is not None and thread.version != effective_expected:
            raise StorageError(
                "This regular chat thread changed. Reload it before saving again.",
                409,
            )

        for asset_id in value.attachment_ids:
            asset = self._asset(db, key, asset_id)
            if asset.deleted_at is not None:
                raise StorageError("Restore attached assets before linking them")

        seq_row = db.execute(
            "SELECT COALESCE(MAX(seq), 0) FROM regular_chat_messages WHERE thread_id = ?",
            (str(thread.id),),
        ).fetchone()
        next_seq = (int(seq_row[0]) if seq_row else 0) + 1
        created_at = value.created_at or utc_now()
        message = RegularChatMessage(
            id=value.id or uuid4(),
            thread_id=thread.id,
            agent_key=key,
            seq=next_seq,
            role=value.role,
            content=value.content,
            created_at=created_at,
            attachment_ids=list(value.attachment_ids),
            sources=list(value.sources),
            external_id=value.external_id,
        )
        db.execute(
            """INSERT INTO regular_chat_messages (
                id, thread_id, agent_key, seq, role, content,
                external_id, created_at, data
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                str(message.id),
                str(thread.id),
                key,
                message.seq,
                message.role,
                message.content,
                message.external_id,
                iso_utc(message.created_at),
                message.model_dump_json(),
            ),
        )
        last_message_at = (
            message.created_at
            if thread.last_message_at is None
            else max(thread.last_message_at, message.created_at)
        )
        updated_thread = thread.model_copy(
            update={
                "message_count": thread.message_count + 1,
                "last_message_at": last_message_at,
                "updated_at": max(thread.updated_at, message.created_at),
                "version": thread.version + 1,
            }
        )
        self._save_regular_chat_thread(db, updated_thread)
        if sync_search:
            self._sync_regular_chat_search(db, updated_thread)
        return updated_thread, message, True

    @traced("kadan.storage.append_regular_chat_message")
    def append_regular_chat_message(
        self, key: str, thread_id: UUID, value: RegularChatMessageInput
    ) -> RegularChatMessageWriteResult:
        with self.connect(write=True) as db:
            self._agent(db, key)
            thread = self._regular_chat_thread(db, key, thread_id)
            updated_thread, message, created = self._append_regular_chat_message_tx(
                db, key, thread, value, sync_search=True
            )
            return RegularChatMessageWriteResult(
                thread=updated_thread, message=message, created=created
            )

    @traced("kadan.storage.append_regular_chat_messages_batch")
    def append_regular_chat_messages_batch(
        self, key: str, thread_id: UUID, value: RegularChatMessageBatchInput
    ) -> RegularChatMessageBatchResult:
        with self.connect(write=True) as db:
            self._agent(db, key)
            thread = self._regular_chat_thread(db, key, thread_id)
            messages: list[RegularChatMessage] = []
            created_count = 0
            existing_count = 0
            pending_expected_version = value.expected_version
            for item in value.messages:
                thread, message, created = self._append_regular_chat_message_tx(
                    db,
                    key,
                    thread,
                    item,
                    expected_version=pending_expected_version,
                    sync_search=False,
                )
                messages.append(message)
                if created:
                    created_count += 1
                    # Batch expected_version applies once before the first new write.
                    pending_expected_version = None
                else:
                    existing_count += 1
            if created_count > 0:
                self._sync_regular_chat_search(db, thread)
            return RegularChatMessageBatchResult(
                thread=thread,
                messages=messages,
                created_count=created_count,
                existing_count=existing_count,
            )

    @traced("kadan.storage.update_regular_chat_memory_cursor")
    def update_regular_chat_memory_cursor(
        self,
        key: str,
        thread_id: UUID,
        value: RegularChatMemoryCursorUpdate,
    ) -> RegularChatThread:
        """Advance a Regular Chat thread's Cognitive Memory v2 cursor in place."""
        with self.connect(write=True) as db:
            self._agent(db, key)
            current = self._regular_chat_thread(db, key, thread_id)
            if (
                value.expected_version is not None
                and current.version != value.expected_version
            ):
                raise StorageError(
                    "This regular chat thread changed. Reload it before updating memory cursor.",
                    409,
                )
            row = db.execute(
                "SELECT seq FROM regular_chat_messages WHERE thread_id = ? AND id = ?",
                (str(thread_id), str(value.memory_cursor)),
            ).fetchone()
            if row is None:
                raise StorageError(
                    "Memory cursor message was not found in this thread", 409
                )
            target_seq = int(row[0])
            if target_seq < current.memory_cursor_seq:
                raise StorageError(
                    "Memory cursor cannot move backwards to an earlier message", 409
                )
            if (
                current.memory_cursor == value.memory_cursor
                and current.memory_cursor_seq == target_seq
            ):
                return current
            updated = current.model_copy(
                update={
                    "memory_cursor": value.memory_cursor,
                    "memory_cursor_seq": target_seq,
                }
            )
            # Update internal tracking metadata in place without bumping thread
            # version or updated_at so activity ordering and concurrent sends are unaffected.
            db.execute(
                "UPDATE regular_chat_threads SET memory_cursor = ?, data = ? WHERE id = ?",
                (str(value.memory_cursor), updated.model_dump_json(), str(thread_id)),
            )
            return updated
