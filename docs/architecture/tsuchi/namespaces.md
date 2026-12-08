# Agent namespaces

Tsuchi scopes resources, revisions, search entries, assets, [regular chat threads](regular-chat.md) (with messages and FTS5 index), [sites](sites.md) (with version manifests and `site_state`), [ChatGPT import jobs and ledger](chatgpt-import.md), runs, image jobs, pet jobs, runner assignments and activity records to an agent namespace identified by `agents.key`. Global configuration tables (`mcp_servers`, `mcp_oauth_states` and `runners`) are shared across the installation and are not owned by any single agent.

## Permanent deletion

`DELETE /api/agents/{key}` returns `204 No Content` (or `404` when the namespace does not exist) and permanently removes the agent and every record owned by `key` inside a single SQLite write transaction:

1. Verify the agent exists and record all `assets.id` and `sites.id` values scoped to `key`.
2. Clear `agents.persona_id` and `agents.selected_pet_id` before removing referenced rows so circular references cannot block deletion.
3. Delete dependent rows in foreign-key-safe order: `site_state`, `site_versions`, `sites`, `image_jobs`, `plugin_jobs`, `agent_runs`, `agent_routine_runs`, `agent_routines`, `agent_heartbeat_state`, `chatgpt_import_jobs`, `chatgpt_import_ledger`, `regular_chat_search`, `regular_chat_messages`, `regular_chat_threads`, `pet_jobs`, `t3_thread_watches` and `plugin_watches` matching `json_extract(data, '$.origin_agent_key') = key`, `runner_assignments`, `memory_observations`, `memory_links`, `memory_entities`, `memory_vectors`, `memory_fts`, `resource_search`, `revisions`, `resources`, `assets`, `activity`, and finally `agents`.
4. After the transaction commits, unlink each collected asset blob file from `files/{asset_id}`, remove each collected site bundle directory under `sites/{site_id}` (ignoring missing files safely), and clear any in-memory run drafts for `key`.

Because blob removal runs only after SQLite commits, a failed or rolled-back transaction leaves files on disk intact. Global `mcp_servers`, `mcp_oauth_states`, `runners` rows and all other agents' records and files remain untouched. Deleting an agent frees its key immediately for fresh creation (including Kadan's default-agent auto-bootstrap).

Kadan shows one agent at a time; [Settings › Your agent](../../user-expectations/settings/your-agent.md) covers what users see of its stored content.
