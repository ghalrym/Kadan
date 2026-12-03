import assert from "node:assert/strict";
import test from "node:test";
import { builtinStatusLabel, builtinStatusTone } from "./integrations.ts";
import { cancellablePluginJob, pluginJobStatus, visiblePluginJobs } from "./agentRuns.ts";

test("builtin plugin status labels reflect off, ready, downloading, and missing model states", () => {
  const base = {
    slug: "images",
    name: "Images",
    description: "Create images.",
    model_requirement: "You must have the Images model downloaded in Settings › AI models to use this plugin.",
    enabled: false,
    supports_wake: true,
    model_state: "model_required",
    model_download_state: "not_downloaded",
    model_message: "Download Images in AI models.",
    tools: [],
    version: null,
    updated_at: null,
  };

  assert.equal(builtinStatusLabel(base), "Off");
  assert.equal(builtinStatusTone(base), "warn");

  const enabledMissing = { ...base, enabled: true };
  assert.equal(builtinStatusLabel(enabledMissing), "Model needed");
  assert.equal(builtinStatusTone(enabledMissing), "problem");

  const enabledDownloading = { ...base, enabled: true, model_state: "downloading" };
  assert.equal(builtinStatusLabel(enabledDownloading), "Downloading model");
  assert.equal(builtinStatusTone(enabledDownloading), "muted");

  const enabledReady = { ...base, enabled: true, model_state: "ready" };
  assert.equal(builtinStatusLabel(enabledReady), "On");
  assert.equal(builtinStatusTone(enabledReady), "ok");
});

test("plugin job status and visibility work for both image and future 3D model jobs", () => {
  const convo = {
    id: "convo-1",
    version: 1,
    messages: [{ id: "m1", role: "user", content: "Make a fox", created_at: "2026-12-03T10:00:00Z" }],
  };

  const imageRunning = {
    id: "job-1",
    plugin_slug: "images",
    job_kind: "image",
    label: "image",
    conversation_id: "convo-1",
    prompt: "Fox",
    status: "running",
    error: null,
    delivered_message_id: null,
    created_at: "2026-12-03T10:00:05Z",
    updated_at: "2026-12-03T10:00:06Z",
  };
  const modelCancelling = {
    id: "job-2",
    plugin_slug: "3d-assets",
    job_kind: "3d_asset",
    label: "3D model",
    conversation_id: "convo-1",
    prompt: "Lighthouse",
    status: "cancelling",
    error: null,
    delivered_message_id: null,
    created_at: "2026-12-03T10:00:10Z",
    updated_at: "2026-12-03T10:00:11Z",
  };
  const delivered = {
    ...imageRunning,
    id: "job-3",
    status: "completed",
    delivered_message_id: "m2",
  };

  assert.equal(cancellablePluginJob(imageRunning), true);
  assert.equal(cancellablePluginJob(modelCancelling), false);
  assert.deepEqual(pluginJobStatus(imageRunning), { text: "Making your picture…", tone: "busy" });
  assert.deepEqual(pluginJobStatus(modelCancelling), { text: "Stopping your 3D model…", tone: "busy" });
  assert.equal(pluginJobStatus(delivered), null);

  const visible = visiblePluginJobs(convo, [imageRunning, modelCancelling, delivered]);
  assert.deepEqual(visible.map((j) => j.id), ["job-1", "job-2"]);
});
