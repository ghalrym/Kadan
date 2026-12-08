# Sites storage

Tsuchi owns durable persistence for [Sites](../../user-expectations/kadan/sites.md): site metadata, immutable version manifests, on-disk static bundles, per-site key-value state, retention pruning, and backup/restore integrity. See [Kadan Sites architecture](../kadan/sites.md) for sandboxing, capability tokens, and the `window.kadanSite` bridge.

## SQLite schema

Sites are scoped to an agent namespace (`agents.key`) across three tables in `services/tsuchi/tsuchi/repository.py`:

- **`sites`:** `id` (UUID primary key), `agent_key` (`REFERENCES agents(key)`), `slug` (`^[a-z0-9](?:[a-z0-9_-]{0,62}[a-z0-9])?$`), `title`, `description`, `current_version_id`, `latest_version_number`, `state_revision`, `state_updated_at`, `created_at`, `updated_at`, with `UNIQUE(agent_key, slug)` and indexes on `(agent_key, updated_at DESC, id)` and `(slug)`.
- **`site_versions`:** `id` (UUID primary key), `site_id` (`REFERENCES sites(id) ON DELETE CASCADE`), `version_number` (`>= 1`, `UNIQUE(site_id, version_number)`), `summary`, `entry_file` (default `index.html`), `file_count`, `total_bytes`, `source` (`agent`, `work`, `import`, or `manual`), `files_json` (JSON list of `{path, size_bytes, sha256, media_type}`), `created_at`.
- **`site_state`:** `site_id` (`REFERENCES sites(id) ON DELETE CASCADE`), `key`, `value_json`, `size_bytes`, `updated_at`, with `PRIMARY KEY (site_id, key)` and index on `(site_id, updated_at DESC)`.

When an agent namespace is permanently deleted (`DELETE /api/agents/{key}`), `site_state`, `site_versions`, and `sites` rows are deleted inside the same SQLite transaction, and each collected `<data_dir>/sites/{site_id}` directory is removed only after commit.

## Cross-platform bundle storage (`site_storage.py`)

`SiteBundleStorage` (`services/tsuchi/tsuchi/site_storage.py`) stores each version's files immutably under:

```text
<data_dir>/sites/{site_id}/versions/{version_id}/{rel_path}
```

- **Atomic writes:** `write_version_bundle()` stages files inside a unique directory under `<data_dir>/temporary/site-stage-*`, flushes and calls `os.fsync()` on every file, atomically commits the directory into `versions/{version_id}` with `os.replace()`, and calls `fsync` on the parent directory where `os.O_DIRECTORY` is supported. If writing fails or SQLite rolls back, the staged directory is cleaned up (`shutil.rmtree(..., onexc=_handle_remove_readonly)` so Windows read-only bits cannot block cleanup).
- **Path validation (`validate_site_file_path`):** Enforces POSIX relative paths safe on both Linux and Windows: max path length 512 chars, max depth 32 segments, max segment length 255 UTF-8 bytes; rejects empty paths, leading/trailing/double slashes, `.` and `..`, backslashes, NUL bytes, control characters, Windows forbidden characters (`<>:"|?*`), trailing spaces/dots, and Windows reserved device names (`CON`, `PRN`, `AUX`, `NUL`, `CONIN$`, `CONOUT$`, `COM0`–`COM9`, `LPT0`–`LPT9`, and superscript variants).
- **Bundle invariants (`prepare_site_bundle`):** Rejects empty bundles, missing `entry_file`, case-insensitive path collisions (`casefold()`), and file paths colliding with directory prefixes. Computes SHA-256 digests and deterministic web MIME types (`DETERMINISTIC_WEB_MIME_TYPES`, independent of host OS MIME registries).
- **Symlink-safe reads:** `read_version_file()` walks path segments checking `is_symlink()`, verifies `resolve().is_relative_to(version_root.resolve())`, and opens files with `O_RDONLY | O_BINARY | O_NOFOLLOW` (where available) plus `os.fstat()` regular-file verification.

## Limits, retention, and state concurrency

Configured on `Settings` (`services/tsuchi/tsuchi/config.py`) and model constants (`services/tsuchi/tsuchi/models.py`):

| Limit | Default | Notes |
| --- | --- | --- |
| `site_max_file_bytes` | 10 MiB | Per-file cap (`413` on overflow). |
| `site_max_total_bytes` | 50 MiB | Per-version bundle total cap (`413` on overflow). |
| `site_max_file_count` | 500 | Max files per version (`413` on overflow). |
| `site_max_retained_versions` | 20 | Retained versions per site (`>= 1`). Pruning keeps `current_version_id` plus the newest remaining versions, deleting pruned bundle directories after commit. |
| `SITE_STATE_MAX_KEY_LENGTH` | 128 chars | Non-empty, no NUL or control characters. |
| `SITE_STATE_MAX_VALUE_BYTES` | 64 KiB | Strict JSON (`allow_nan=False`, UTF-8 byte length). |
| `SITE_STATE_MAX_KEYS` | 256 | Max keys per site. |
| `SITE_STATE_MAX_TOTAL_BYTES` | 1 MiB | Total serialized state bytes per site. |

Every state mutation (`PUT /state`, `PATCH /state`, `DELETE /state`, `PUT /state/{key}`, `DELETE /state/{key}`) increments `sites.state_revision` monotonically inside a write transaction and accepts an optional `expected_revision` query/body field, returning `409` on mismatch so concurrent writers do not silently clobber each other.

Rollback (`POST .../sites/{site_id}/rollback`) updates `sites.current_version_id` to an existing retained version (by `version_id` or `version_number`) without deleting newer versions or resetting `site_state`.

## Export and restore

- **Agent export (`FileStorage.export`):** `ExportManifest.sites` (`list[ExportSite]`) serializes each site's metadata, retained `versions`, and `state` entries into `manifest.json`, and `SiteBundleStorage.export_version_to_zip()` writes every file under `sites/{site_id}/versions/{version_id}/{rel_path}` after verifying file existence, byte length, and SHA-256 digest (failing export with `500` on any missing or corrupted file).
- **Archive restore (`FileStorage.restore_sites_from_archive`):** Parses `manifest.json`, extracts every version via `extract_version_from_zip()` (rejecting symlinks via ZIP `external_attr`, oversize files/totals, path collisions, missing entry files, and SHA-256 mismatches), checks for existing site ID or slug collisions (`409`) before touching disk, stages version bundles atomically, restores SQLite rows via `Repository.restore_exported_site()`, and cleans up written bundles/rows if any step fails.
- **Full store backup:** Archiving `<data_dir>/tsuchi` preserves both SQLite and `<data_dir>/tsuchi/sites/`. See [Export and backup](backup.md).

## HTTP routes (`site_routes.py`)

Tsuchi registers matching agent-scoped (`/api/agents/{key}/sites...`) and direct site-ID (`/api/sites...`) routes for CRUD, version publishing/listing, file reads (`Cache-Control: private, no-store`, `X-Content-Type-Options: nosniff`), rollback, and full/key-level `site_state` operations. Direct `GET /api/sites/by-slug/{slug}` without `agent_key` returns `409` if multiple agents share the same slug.
