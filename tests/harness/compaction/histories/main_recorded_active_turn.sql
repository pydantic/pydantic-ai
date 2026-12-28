BEGIN TRANSACTION;
CREATE TABLE application_versions (
    version_id TEXT NOT NULL PRIMARY KEY,
    version_name TEXT NOT NULL UNIQUE,
    version_timestamp INTEGER NOT NULL DEFAULT (unixepoch('subsec') * 1000),
    created_at INTEGER NOT NULL DEFAULT (unixepoch('subsec') * 1000)
, "application_name" TEXT DEFAULT NULL);
INSERT INTO "application_versions" VALUES('943cbd2c-1097-4760-8122-49dfef1915c9','9cefeeb7852d1ca4b1e6b472440b4454',1798463572273,1798463572273,'compaction_main_recorded_active_turn');
CREATE TABLE dbos_migrations (version INTEGER NOT NULL PRIMARY KEY);
INSERT INTO "dbos_migrations" VALUES(125);
CREATE TABLE notifications (
    message_uuid TEXT NOT NULL DEFAULT (hex(randomblob(16))) PRIMARY KEY,
    destination_uuid TEXT NOT NULL,
    topic TEXT,
    message TEXT NOT NULL,
    created_at_epoch_ms INTEGER NOT NULL DEFAULT (unixepoch('subsec') * 1000), "serialization" TEXT DEFAULT NULL, "consumed" BOOLEAN NOT NULL DEFAULT FALSE, consumed_by_function_id INTEGER,
    FOREIGN KEY (destination_uuid) REFERENCES workflow_status(workflow_uuid)
        ON UPDATE CASCADE ON DELETE CASCADE
);
CREATE TABLE "operation_outputs" (
    workflow_uuid TEXT NOT NULL,
    function_id INTEGER NOT NULL,
    function_name TEXT NOT NULL DEFAULT '',
    output TEXT,
    error TEXT,
    child_workflow_id TEXT,
    started_at_epoch_ms INTEGER,
    completed_at_epoch_ms INTEGER,
    serialization TEXT,
    application_name TEXT DEFAULT NULL,
    retention_timestamp INTEGER NOT NULL DEFAULT (unixepoch('subsec') * 1000),
    PRIMARY KEY (workflow_uuid, function_id)
);
INSERT INTO "operation_outputs" VALUES('main-recorded-active-turn',1,'compaction_dbos_main_recorded_active_turn_agent__capability__summarizing_compaction.summarize','gASVyAIAAAAAAACMLnB5ZGFudGljX2FpLmR1cmFibGVfZXhlYy5fY2FwYWJpbGl0eV9vcGVyYXRpb26UjBlDYXBhYmlsaXR5T3BlcmF0aW9uUmVzdWx0lJOUKYGUfZQojAV2YWx1ZZSMJ3B5ZGFudGljX2FpX2hhcm5lc3MuY29tcGFjdGlvbi5fc3VtbWFyeZSMDldyaXR0ZW5TdW1tYXJ5lJOUKYGUfZQojAR0ZXh0lIwHU1VNTUFSWZSMCmNyZWF0ZWRfYXSUjAhkYXRldGltZZSMCGRhdGV0aW1llJOUQwoH6gwcDQw0BgFYlGgOjAh0aW1lem9uZZSTlGgOjAl0aW1lZGVsdGGUk5RLAEsASwCHlFKUhZRSlIaUUpSMDXN1bW1hcnlfY2FsbHOUSwGMBXVzYWdllIwRcHlkYW50aWNfYWkudXNhZ2WUjAxSZXF1ZXN0VXNhZ2WUk5QpgZR9lCiMB2RldGFpbHOUfZSMDGlucHV0X3Rva2Vuc5RNpAGMEmNhY2hlX3dyaXRlX3Rva2Vuc5RLAIwVY2FjaGVfd3JpdGVfMWhfdG9rZW5zlEsAjBFjYWNoZV9yZWFkX3Rva2Vuc5RLAIwNb3V0cHV0X3Rva2Vuc5RLAYwTdW5tZWFzdXJlZF9yZXF1ZXN0c5RLAIwXb3V0cHV0X3JlYXNvbmluZ190b2tlbnOUSwCMEmlucHV0X2F1ZGlvX3Rva2Vuc5RLAIwXY2FjaGVfYXVkaW9fcmVhZF90b2tlbnOUSwCME291dHB1dF9hdWRpb190b2tlbnOUSwCMDWF1ZGlvX3NlY29uZHOUSwCMBGNvc3SUTnVidWKMC3VzYWdlX2RlbHRhlGgejAhSdW5Vc2FnZZSTlCmBlH2UKGgjfZSMCHJlcXVlc3RzlEsBjAp0b29sX2NhbGxzlEsAaDBOdWKMDHNpZGVfZWZmZWN0c5ROdWIu',NULL,NULL,1798463572378,1798463572393,'py_pickle','compaction_main_recorded_active_turn',1798463572397);
INSERT INTO "operation_outputs" VALUES('main-recorded-active-turn',2,'DBOS.patch-pydantic_ai:compacted_size',NULL,NULL,NULL,1798463572450,1798463572450,NULL,'compaction_main_recorded_active_turn',1798463572451);
INSERT INTO "operation_outputs" VALUES('main-recorded-active-turn',3,'compaction_dbos_main_recorded_active_turn_agent__model.request','gASVzgIAAAAAAACMFHB5ZGFudGljX2FpLm1lc3NhZ2VzlIwNTW9kZWxSZXNwb25zZZSTlCmBlH2UKIwFcGFydHOUXZRoAIwIVGV4dFBhcnSUk5QpgZR9lCiMB2NvbnRlbnSUjARkb25llIwCaWSUTowNcHJvdmlkZXJfbmFtZZROjBBwcm92aWRlcl9kZXRhaWxzlE6MCWNpdGF0aW9uc5ROjAlwYXJ0X2tpbmSUjAR0ZXh0lHViYYwFdXNhZ2WUjBFweWRhbnRpY19haS51c2FnZZSMDFJlcXVlc3RVc2FnZZSTlCmBlH2UKIwHZGV0YWlsc5R9lIwMaW5wdXRfdG9rZW5zlEtajA1vdXRwdXRfdG9rZW5zlEsBdWKMCm1vZGVsX25hbWWUjBBmdW5jdGlvbjphbnN3ZXI6lIwIbW9kZWxfaWSUTowJdGltZXN0YW1wlIwIZGF0ZXRpbWWUjAhkYXRldGltZZSTlEMKB+oMHA0MNAd7zZRoIYwIdGltZXpvbmWUk5RoIYwJdGltZWRlbHRhlJOUSwBLAEsAh5RSlIWUUpSGlFKUjBFyZXF1ZXN0X3RpbWVzdGFtcJRoI0MKB+oMHA0MNAd6hJRoLIaUUpSMCGR1cmF0aW9ulGgoSwBLAE3dAYeUUpSMBGtpbmSUjAhyZXNwb25zZZRoDk6MDHByb3ZpZGVyX3VybJROjBBwcmljaW5nX3Byb3ZpZGVylE6MEGNhbm9uaWNhbF9zeXN0ZW2UTmgPTowUcHJvdmlkZXJfcmVzcG9uc2VfaWSUTowNZmluaXNoX3JlYXNvbpROjAZydW5faWSUTowPY29udmVyc2F0aW9uX2lklE6MCG1ldGFkYXRhlE6MDXdvcmtzcGFjZV9yZWaUTowOaGlzdG9yeV9kaWdlc3SUTowPZmFpbGVkX2F0dGVtcHRzlE6MBXN0YXRllIwIY29tcGxldGWUdWIu',NULL,NULL,1798463572488,1798463572490,'py_pickle','compaction_main_recorded_active_turn',1798463572491);
CREATE TABLE queues (
    queue_id TEXT PRIMARY KEY DEFAULT (hex(randomblob(16))),
    name TEXT NOT NULL UNIQUE,
    concurrency INTEGER,
    worker_concurrency INTEGER,
    rate_limit_max INTEGER,
    rate_limit_period_sec REAL,
    priority_enabled BOOLEAN NOT NULL DEFAULT FALSE,
    partition_queue BOOLEAN NOT NULL DEFAULT FALSE,
    polling_interval_sec REAL NOT NULL DEFAULT 1.0,
    created_at INTEGER NOT NULL DEFAULT (unixepoch('subsec') * 1000),
    updated_at INTEGER NOT NULL DEFAULT (unixepoch('subsec') * 1000)
, "application_name" TEXT DEFAULT NULL, "partition_concurrency" INTEGER DEFAULT NULL, "partition_worker_concurrency" INTEGER DEFAULT NULL, "partition_rate_limit_max" INTEGER DEFAULT NULL, "partition_rate_limit_period_sec" REAL DEFAULT NULL);
CREATE TABLE streams (
    workflow_uuid TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    "offset" INTEGER NOT NULL, function_id INTEGER NOT NULL DEFAULT 0, "serialization" TEXT DEFAULT NULL,
    PRIMARY KEY (workflow_uuid, key, "offset"),
    FOREIGN KEY (workflow_uuid) REFERENCES workflow_status(workflow_uuid)
        ON UPDATE CASCADE ON DELETE CASCADE
);
CREATE TABLE workflow_events (
    workflow_uuid TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL, "serialization" TEXT DEFAULT NULL,
    PRIMARY KEY (workflow_uuid, key),
    FOREIGN KEY (workflow_uuid) REFERENCES workflow_status(workflow_uuid)
        ON UPDATE CASCADE ON DELETE CASCADE
);
CREATE TABLE workflow_events_history (
    workflow_uuid TEXT NOT NULL,
    function_id INTEGER NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL, "serialization" TEXT DEFAULT NULL,
    PRIMARY KEY (workflow_uuid, function_id, key),
    FOREIGN KEY (workflow_uuid) REFERENCES workflow_status(workflow_uuid)
        ON UPDATE CASCADE ON DELETE CASCADE
);
CREATE TABLE workflow_input (
    workflow_uuid TEXT NOT NULL PRIMARY KEY,
    inputs TEXT,
    retention_timestamp INTEGER NOT NULL DEFAULT (unixepoch('subsec') * 1000)
);
INSERT INTO "workflow_input" VALUES('main-recorded-active-turn','gASVGAAAAAAAAAB9lCiMBGFyZ3OUKYwGa3dhcmdzlH2UdS4=',1798463572333);
CREATE TABLE workflow_output (
    workflow_uuid TEXT NOT NULL PRIMARY KEY,
    output TEXT,
    error TEXT,
    retention_timestamp INTEGER NOT NULL DEFAULT (unixepoch('subsec') * 1000)
);
INSERT INTO "workflow_output" VALUES('main-recorded-active-turn','gASVCAAAAAAAAACMBGRvbmWULg==',NULL,1798463572537);
CREATE TABLE workflow_schedules (
    schedule_id TEXT PRIMARY KEY,
    schedule_name TEXT NOT NULL UNIQUE,
    workflow_name TEXT NOT NULL,
    workflow_class_name TEXT,
    schedule TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    context TEXT NOT NULL
, "last_fired_at" TEXT DEFAULT NULL, "automatic_backfill" BOOLEAN NOT NULL DEFAULT FALSE, "cron_timezone" TEXT DEFAULT NULL, "queue_name" TEXT DEFAULT NULL, "application_name" TEXT DEFAULT NULL);
CREATE TABLE workflow_status (
    workflow_uuid TEXT PRIMARY KEY,
    status TEXT,
    name TEXT,
    authenticated_user TEXT,
    assumed_role TEXT,
    authenticated_roles TEXT,
    request TEXT,
    output TEXT,
    error TEXT,
    executor_id TEXT,
    created_at INTEGER NOT NULL DEFAULT (unixepoch('subsec') * 1000),
    updated_at INTEGER NOT NULL DEFAULT (unixepoch('subsec') * 1000),
    application_version TEXT,
    application_id TEXT,
    class_name TEXT DEFAULT NULL,
    config_name TEXT DEFAULT NULL,
    recovery_attempts INTEGER DEFAULT 0,
    queue_name TEXT,
    workflow_timeout_ms INTEGER,
    workflow_deadline_epoch_ms INTEGER,
    inputs TEXT,
    started_at_epoch_ms INTEGER,
    deduplication_id TEXT,
    priority INTEGER NOT NULL DEFAULT 0
, queue_partition_key TEXT, forked_from TEXT, "owner_xid" TEXT DEFAULT NULL, "parent_workflow_id" TEXT DEFAULT NULL, "serialization" TEXT DEFAULT NULL, "delay_until_epoch_ms" BIGINT DEFAULT NULL, "was_forked_from" BOOLEAN NOT NULL DEFAULT FALSE, "rate_limited" BOOLEAN NOT NULL DEFAULT FALSE, "completed_at" BIGINT, "attributes" TEXT, "schedule_name" TEXT, "debounce_deadline_epoch_ms" BIGINT DEFAULT NULL, "is_debounced" BOOLEAN NOT NULL DEFAULT FALSE, "application_name" TEXT DEFAULT NULL, "creator_xid" TEXT DEFAULT NULL);
INSERT INTO "workflow_status" VALUES('main-recorded-active-turn','SUCCESS','compaction_main_recorded_active_turn',NULL,NULL,NULL,NULL,NULL,NULL,'local',1798463572332,1798463572536,'9cefeeb7852d1ca4b1e6b472440b4454','',NULL,NULL,1,NULL,NULL,NULL,NULL,NULL,NULL,0,NULL,NULL,NULL,NULL,'py_pickle',NULL,0,0,1798463572536,'null',NULL,NULL,0,'compaction_main_recorded_active_turn','8a272dfb-44ce-47a6-9f6c-596c889e54f0');
CREATE INDEX workflow_status_created_at_index ON workflow_status (created_at);
CREATE INDEX idx_workflow_topic ON notifications (destination_uuid, topic);
CREATE INDEX "idx_workflow_status_delayed" ON "workflow_status" ("delay_until_epoch_ms") WHERE status = 'DELAYED';
CREATE INDEX "idx_workflow_status_forked_from" ON "workflow_status" ("forked_from") WHERE "forked_from" IS NOT NULL;
CREATE INDEX "idx_workflow_status_parent_workflow_id" ON "workflow_status" ("parent_workflow_id") WHERE "parent_workflow_id" IS NOT NULL;
CREATE UNIQUE INDEX "uq_workflow_status_dedup_id" ON "workflow_status" ("queue_name", "deduplication_id") WHERE "deduplication_id" IS NOT NULL;
CREATE INDEX "idx_workflow_status_pending" ON "workflow_status" ("created_at") WHERE "status" = 'PENDING';
CREATE INDEX "idx_workflow_status_failed" ON "workflow_status" ("status", "created_at") WHERE "status" IN ('ERROR', 'CANCELLED', 'MAX_RECOVERY_ATTEMPTS_EXCEEDED');
CREATE INDEX "idx_workflow_status_rate_limited" ON "workflow_status" ("queue_name", "started_at_epoch_ms") WHERE "rate_limited" = TRUE;
CREATE INDEX "idx_workflow_status_completed_at" ON "workflow_status" ("completed_at") WHERE "completed_at" IS NOT NULL;
CREATE INDEX "idx_workflow_status_started_at" ON "workflow_status" ("started_at_epoch_ms") WHERE "started_at_epoch_ms" IS NOT NULL;
CREATE INDEX "idx_workflow_status_schedule_name" ON "workflow_status" ("schedule_name") WHERE "schedule_name" IS NOT NULL;
CREATE UNIQUE INDEX "uq_application_versions_owner_version"
    ON application_versions ("application_name", "version_name")
    WHERE "application_name" IS NOT NULL;
CREATE UNIQUE INDEX "uq_application_versions_unclaimed_version"
    ON application_versions ("version_name")
    WHERE "application_name" IS NULL;
CREATE INDEX idx_workflow_input_retention
    ON workflow_input (retention_timestamp);
CREATE INDEX idx_workflow_output_retention
    ON workflow_output (retention_timestamp);
CREATE INDEX idx_operation_outputs_retention
    ON operation_outputs (retention_timestamp);
CREATE INDEX "idx_workflow_status_in_flight_v2" ON "workflow_status" ("queue_name", "status", "priority", "created_at", "application_name") WHERE "status" IN ('ENQUEUED', 'PENDING');
CREATE INDEX "idx_workflow_status_partition_dequeue_v3" ON "workflow_status" ("queue_name", "status", "queue_partition_key", "priority", "created_at", "workflow_uuid", "application_name") WHERE "status" IN ('ENQUEUED', 'PENDING') AND "queue_partition_key" IS NOT NULL;
CREATE INDEX "idx_operation_outputs_completed_at_function_name_v2" ON "operation_outputs" ("completed_at_epoch_ms", "function_name", "application_name");
CREATE INDEX "idx_workflow_status_deadline" ON "workflow_status" ("workflow_deadline_epoch_ms") WHERE "status" IN ('ENQUEUED', 'PENDING', 'DELAYED') AND "workflow_deadline_epoch_ms" IS NOT NULL;
CREATE INDEX "idx_application_versions_timestamp" ON "application_versions" ("version_timestamp" DESC);
CREATE INDEX "idx_application_versions_owner_timestamp" ON "application_versions" ("application_name", "version_timestamp" DESC);
COMMIT;
