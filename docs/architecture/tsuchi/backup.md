# Export and backup

**Export** in the website downloads a ZIP for the selected namespace. It includes a JSON manifest with resources, revisions, metadata, trash, activity, [Regular Chat](regular-chat.md) (`regular_chat_threads` and `regular_chat_messages`), [Sites](sites.md) (metadata, retained versions, and saved `site_state`), original files under `files/{asset-id}`, and retained site bundles under `sites/{site-id}/versions/{version-id}/`. This is a portable export; there is no ZIP import endpoint in v1 (though `FileStorage.restore_sites_from_archive()` validates and restores Sites from an export archive programmatically).

For a complete backup of all namespaces, stop Kadan from Settings › Advanced (so the
SQLite database, uploaded files, and `<data_dir>/tsuchi/sites/` bundles cannot change during the copy) and archive the `tsuchi`
folder inside your Kadan data directory (`<data_dir>/tsuchi`):

```sh
tar -czf tsuchi-backup.tar.gz -C "$KADAN_DATA_DIR/tsuchi" .
```

Check that the archive is readable before relying on it:

```sh
tar -tzf tsuchi-backup.tar.gz
```

Restore your own trusted backup into a **new empty folder**, preserving the original:

```sh
mkdir -p "$RESTORE_DIR" && test -z "$(ls -A "$RESTORE_DIR")" && \
  tar -xzf tsuchi-backup.tar.gz -C "$RESTORE_DIR"
```

Point Kadan's data folder at a copy of the restored store (or inspect it separately) before switching over. The original folder stays untouched.
