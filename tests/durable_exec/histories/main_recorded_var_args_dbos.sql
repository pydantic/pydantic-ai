BEGIN TRANSACTION;
CREATE TABLE application_versions (
    version_id TEXT NOT NULL PRIMARY KEY,
    version_name TEXT NOT NULL UNIQUE,
    version_timestamp INTEGER NOT NULL DEFAULT (unixepoch('subsec') * 1000),
    created_at INTEGER NOT NULL DEFAULT (unixepoch('subsec') * 1000)
, "application_name" TEXT DEFAULT NULL);
INSERT INTO "application_versions" VALUES('01a2d216-051f-733e-9064-3872f7826f96','var-args',1798820988191,1798820988191,'pydantic_dbos_var_args_tests');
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
INSERT INTO "operation_outputs" VALUES('main-recorded-var-args-function_tool',1,'dbos_var_args_function_tool__model.request','gAWVMwMAAAAAAACMFHB5ZGFudGljX2FpLm1lc3NhZ2VzlIwNTW9kZWxSZXNwb25zZZSTlCmBlH2UKIwFcGFydHOUXZRoAIwMVG9vbENhbGxQYXJ0lJOUKYGUfZQojAl0b29sX25hbWWUjAZyZWNvcmSUjARhcmdzlH2UjAVsYWJlbJSMAWGUc4wMdG9vbF9jYWxsX2lklIwGY2FsbC0xlIwJdG9vbF9raW5klE6MDXVpX3Zpc2liaWxpdHmUTowCaWSUTowNcHJvdmlkZXJfbmFtZZROjBBwcm92aWRlcl9kZXRhaWxzlE6MCXBhcnRfa2luZJSMCXRvb2wtY2FsbJSMDW90ZWxfbWV0YWRhdGGUTnViYYwFdXNhZ2WUjBFweWRhbnRpY19haS51c2FnZZSMDFJlcXVlc3RVc2FnZZSTlCmBlH2UKIwHZGV0YWlsc5R9lIwMaW5wdXRfdG9rZW5zlEszjA1vdXRwdXRfdG9rZW5zlEsFdWKMCm1vZGVsX25hbWWUjBhmdW5jdGlvbjpfZnVuY3Rpb25fdG9vbDqUjAhtb2RlbF9pZJROjAl0aW1lc3RhbXCUjAhkYXRldGltZZSMCGRhdGV0aW1llJOUQwoH6wEBEB0wBN0MlGgpjAh0aW1lem9uZZSTlGgpjAl0aW1lZGVsdGGUk5RLAEsASwCHlFKUhZRSlIaUUpSMEXJlcXVlc3RfdGltZXN0YW1wlGgrQwoH6wEBEB0wBNq6lGg0hpRSlIwIZHVyYXRpb26UaDBLAEsATe0Ch5RSlIwEa2luZJSMCHJlc3BvbnNllGgWTowMcHJvdmlkZXJfdXJslE6MEHByaWNpbmdfcHJvdmlkZXKUTowQY2Fub25pY2FsX3N5c3RlbZROaBdOjBRwcm92aWRlcl9yZXNwb25zZV9pZJROjA1maW5pc2hfcmVhc29ulE6MBnJ1bl9pZJROjA9jb252ZXJzYXRpb25faWSUTowIbWV0YWRhdGGUTowNd29ya3NwYWNlX3JlZpROjA5oaXN0b3J5X2RpZ2VzdJROjA9mYWlsZWRfYXR0ZW1wdHOUTowFc3RhdGWUjAhjb21wbGV0ZZR1Yi4=',NULL,NULL,1798820988314,1798820988319,'py_pickle','pydantic_dbos_var_args_tests',1798820988320);
INSERT INTO "operation_outputs" VALUES('main-recorded-var-args-function_tool',2,'dbos_var_args_function_tool__model.request','gAWV1gIAAAAAAACMFHB5ZGFudGljX2FpLm1lc3NhZ2VzlIwNTW9kZWxSZXNwb25zZZSTlCmBlH2UKIwFcGFydHOUXZRoAIwIVGV4dFBhcnSUk5QpgZR9lCiMB2NvbnRlbnSUjARkb25llIwCaWSUTowNcHJvdmlkZXJfbmFtZZROjBBwcm92aWRlcl9kZXRhaWxzlE6MCWNpdGF0aW9uc5ROjAlwYXJ0X2tpbmSUjAR0ZXh0lHViYYwFdXNhZ2WUjBFweWRhbnRpY19haS51c2FnZZSMDFJlcXVlc3RVc2FnZZSTlCmBlH2UKIwHZGV0YWlsc5R9lIwMaW5wdXRfdG9rZW5zlEtEjA1vdXRwdXRfdG9rZW5zlEsGdWKMCm1vZGVsX25hbWWUjBhmdW5jdGlvbjpfZnVuY3Rpb25fdG9vbDqUjAhtb2RlbF9pZJROjAl0aW1lc3RhbXCUjAhkYXRldGltZZSMCGRhdGV0aW1llJOUQwoH6wEBEB0wBU0MlGghjAh0aW1lem9uZZSTlGghjAl0aW1lZGVsdGGUk5RLAEsASwCHlFKUhZRSlIaUUpSMEXJlcXVlc3RfdGltZXN0YW1wlGgjQwoH6wEBEB0wBUwLlGgshpRSlIwIZHVyYXRpb26UaChLAEsATZQBh5RSlIwEa2luZJSMCHJlc3BvbnNllGgOTowMcHJvdmlkZXJfdXJslE6MEHByaWNpbmdfcHJvdmlkZXKUTowQY2Fub25pY2FsX3N5c3RlbZROaA9OjBRwcm92aWRlcl9yZXNwb25zZV9pZJROjA1maW5pc2hfcmVhc29ulE6MBnJ1bl9pZJROjA9jb252ZXJzYXRpb25faWSUTowIbWV0YWRhdGGUTowNd29ya3NwYWNlX3JlZpROjA5oaXN0b3J5X2RpZ2VzdJROjA9mYWlsZWRfYXR0ZW1wdHOUTowFc3RhdGWUjAhjb21wbGV0ZZR1Yi4=',NULL,NULL,1798820988345,1798820988347,'py_pickle','pydantic_dbos_var_args_tests',1798820988348);
INSERT INTO "operation_outputs" VALUES('main-recorded-var-args-tool_output',1,'dbos_var_args_tool_output__model.request','gAWVNwMAAAAAAACMFHB5ZGFudGljX2FpLm1lc3NhZ2VzlIwNTW9kZWxSZXNwb25zZZSTlCmBlH2UKIwFcGFydHOUXZRoAIwMVG9vbENhbGxQYXJ0lJOUKYGUfZQojAl0b29sX25hbWWUjAxmaW5hbF9yZXN1bHSUjARhcmdzlH2UjAVsYWJlbJSMAWGUc4wMdG9vbF9jYWxsX2lklIwGY2FsbC0xlIwJdG9vbF9raW5klE6MDXVpX3Zpc2liaWxpdHmUTowCaWSUTowNcHJvdmlkZXJfbmFtZZROjBBwcm92aWRlcl9kZXRhaWxzlE6MCXBhcnRfa2luZJSMCXRvb2wtY2FsbJSMDW90ZWxfbWV0YWRhdGGUTnViYYwFdXNhZ2WUjBFweWRhbnRpY19haS51c2FnZZSMDFJlcXVlc3RVc2FnZZSTlCmBlH2UKIwHZGV0YWlsc5R9lIwMaW5wdXRfdG9rZW5zlEszjA1vdXRwdXRfdG9rZW5zlEsFdWKMCm1vZGVsX25hbWWUjBZmdW5jdGlvbjpfdG9vbF9vdXRwdXQ6lIwIbW9kZWxfaWSUTowJdGltZXN0YW1wlIwIZGF0ZXRpbWWUjAhkYXRldGltZZSTlEMKB+sBARAdMAancpRoKYwIdGltZXpvbmWUk5RoKYwJdGltZWRlbHRhlJOUSwBLAEsAh5RSlIWUUpSGlFKUjBFyZXF1ZXN0X3RpbWVzdGFtcJRoK0MKB+sBARAdMAamm5RoNIaUUpSMCGR1cmF0aW9ulGgwSwBLAE06AYeUUpSMBGtpbmSUjAhyZXNwb25zZZRoFk6MDHByb3ZpZGVyX3VybJROjBBwcmljaW5nX3Byb3ZpZGVylE6MEGNhbm9uaWNhbF9zeXN0ZW2UTmgXTowUcHJvdmlkZXJfcmVzcG9uc2VfaWSUTowNZmluaXNoX3JlYXNvbpROjAZydW5faWSUTowPY29udmVyc2F0aW9uX2lklE6MCG1ldGFkYXRhlE6MDXdvcmtzcGFjZV9yZWaUTowOaGlzdG9yeV9kaWdlc3SUTowPZmFpbGVkX2F0dGVtcHRzlE6MBXN0YXRllIwIY29tcGxldGWUdWIu',NULL,NULL,1798820988434,1798820988436,'py_pickle','pydantic_dbos_var_args_tests',1798820988437);
INSERT INTO "operation_outputs" VALUES('main-recorded-var-args-tool_output',2,'dbos_var_args_tool_output__model.request','gAWVRgMAAAAAAACMFHB5ZGFudGljX2FpLm1lc3NhZ2VzlIwNTW9kZWxSZXNwb25zZZSTlCmBlH2UKIwFcGFydHOUXZRoAIwMVG9vbENhbGxQYXJ0lJOUKYGUfZQojAl0b29sX25hbWWUjAxmaW5hbF9yZXN1bHSUjARhcmdzlH2UKIwFbGFiZWyUjAFhlIwGdmFsdWVzlF2USwFhdYwMdG9vbF9jYWxsX2lklIwGY2FsbC0zlIwJdG9vbF9raW5klE6MDXVpX3Zpc2liaWxpdHmUTowCaWSUTowNcHJvdmlkZXJfbmFtZZROjBBwcm92aWRlcl9kZXRhaWxzlE6MCXBhcnRfa2luZJSMCXRvb2wtY2FsbJSMDW90ZWxfbWV0YWRhdGGUTnViYYwFdXNhZ2WUjBFweWRhbnRpY19haS51c2FnZZSMDFJlcXVlc3RVc2FnZZSTlCmBlH2UKIwHZGV0YWlsc5R9lIwMaW5wdXRfdG9rZW5zlEtEjA1vdXRwdXRfdG9rZW5zlEsLdWKMCm1vZGVsX25hbWWUjBZmdW5jdGlvbjpfdG9vbF9vdXRwdXQ6lIwIbW9kZWxfaWSUTowJdGltZXN0YW1wlIwIZGF0ZXRpbWWUjAhkYXRldGltZZSTlEMKB+sBARAdMAcSwJRoK4wIdGltZXpvbmWUk5RoK4wJdGltZWRlbHRhlJOUSwBLAEsAh5RSlIWUUpSGlFKUjBFyZXF1ZXN0X3RpbWVzdGFtcJRoLUMKB+sBARAdMAcRgpRoNoaUUpSMCGR1cmF0aW9ulGgySwBLAE3IAYeUUpSMBGtpbmSUjAhyZXNwb25zZZRoGE6MDHByb3ZpZGVyX3VybJROjBBwcmljaW5nX3Byb3ZpZGVylE6MEGNhbm9uaWNhbF9zeXN0ZW2UTmgZTowUcHJvdmlkZXJfcmVzcG9uc2VfaWSUTowNZmluaXNoX3JlYXNvbpROjAZydW5faWSUTowPY29udmVyc2F0aW9uX2lklE6MCG1ldGFkYXRhlE6MDXdvcmtzcGFjZV9yZWaUTowOaGlzdG9yeV9kaWdlc3SUTowPZmFpbGVkX2F0dGVtcHRzlE6MBXN0YXRllIwIY29tcGxldGWUdWIu',NULL,NULL,1798820988461,1798820988463,'py_pickle','pydantic_dbos_var_args_tests',1798820988465);
INSERT INTO "operation_outputs" VALUES('main-recorded-var-args-prompted_output',1,'dbos_var_args_prompted_output__model.request','gAWV4gIAAAAAAACMFHB5ZGFudGljX2FpLm1lc3NhZ2VzlIwNTW9kZWxSZXNwb25zZZSTlCmBlH2UKIwFcGFydHOUXZRoAIwIVGV4dFBhcnSUk5QpgZR9lCiMB2NvbnRlbnSUjA57ImxhYmVsIjogImEifZSMAmlklE6MDXByb3ZpZGVyX25hbWWUTowQcHJvdmlkZXJfZGV0YWlsc5ROjAljaXRhdGlvbnOUTowJcGFydF9raW5klIwEdGV4dJR1YmGMBXVzYWdllIwRcHlkYW50aWNfYWkudXNhZ2WUjAxSZXF1ZXN0VXNhZ2WUk5QpgZR9lCiMB2RldGFpbHOUfZSMDGlucHV0X3Rva2Vuc5RLM4wNb3V0cHV0X3Rva2Vuc5RLBHVijAptb2RlbF9uYW1llIwaZnVuY3Rpb246X3Byb21wdGVkX291dHB1dDqUjAhtb2RlbF9pZJROjAl0aW1lc3RhbXCUjAhkYXRldGltZZSMCGRhdGV0aW1llJOUQwoH6wEBEB0wCCd+lGghjAh0aW1lem9uZZSTlGghjAl0aW1lZGVsdGGUk5RLAEsASwCHlFKUhZRSlIaUUpSMEXJlcXVlc3RfdGltZXN0YW1wlGgjQwoH6wEBEB0wCCaJlGgshpRSlIwIZHVyYXRpb26UaChLAEsATUkBh5RSlIwEa2luZJSMCHJlc3BvbnNllGgOTowMcHJvdmlkZXJfdXJslE6MEHByaWNpbmdfcHJvdmlkZXKUTowQY2Fub25pY2FsX3N5c3RlbZROaA9OjBRwcm92aWRlcl9yZXNwb25zZV9pZJROjA1maW5pc2hfcmVhc29ulE6MBnJ1bl9pZJROjA9jb252ZXJzYXRpb25faWSUTowIbWV0YWRhdGGUTowNd29ya3NwYWNlX3JlZpROjA5oaXN0b3J5X2RpZ2VzdJROjA9mYWlsZWRfYXR0ZW1wdHOUTowFc3RhdGWUjAhjb21wbGV0ZZR1Yi4=',NULL,NULL,1798820988532,1798820988534,'py_pickle','pydantic_dbos_var_args_tests',1798820988535);
INSERT INTO "operation_outputs" VALUES('main-recorded-var-args-prompted_output',2,'dbos_var_args_prompted_output__model.request','gAWV8QIAAAAAAACMFHB5ZGFudGljX2FpLm1lc3NhZ2VzlIwNTW9kZWxSZXNwb25zZZSTlCmBlH2UKIwFcGFydHOUXZRoAIwIVGV4dFBhcnSUk5QpgZR9lCiMB2NvbnRlbnSUjB17ImxhYmVsIjogImEiLCAidmFsdWVzIjogWzFdfZSMAmlklE6MDXByb3ZpZGVyX25hbWWUTowQcHJvdmlkZXJfZGV0YWlsc5ROjAljaXRhdGlvbnOUTowJcGFydF9raW5klIwEdGV4dJR1YmGMBXVzYWdllIwRcHlkYW50aWNfYWkudXNhZ2WUjAxSZXF1ZXN0VXNhZ2WUk5QpgZR9lCiMB2RldGFpbHOUfZSMDGlucHV0X3Rva2Vuc5RLV4wNb3V0cHV0X3Rva2Vuc5RLCXVijAptb2RlbF9uYW1llIwaZnVuY3Rpb246X3Byb21wdGVkX291dHB1dDqUjAhtb2RlbF9pZJROjAl0aW1lc3RhbXCUjAhkYXRldGltZZSMCGRhdGV0aW1llJOUQwoH6wEBEB0wCIailGghjAh0aW1lem9uZZSTlGghjAl0aW1lZGVsdGGUk5RLAEsASwCHlFKUhZRSlIaUUpSMEXJlcXVlc3RfdGltZXN0YW1wlGgjQwoH6wEBEB0wCIXElGgshpRSlIwIZHVyYXRpb26UaChLAEsATUIBh5RSlIwEa2luZJSMCHJlc3BvbnNllGgOTowMcHJvdmlkZXJfdXJslE6MEHByaWNpbmdfcHJvdmlkZXKUTowQY2Fub25pY2FsX3N5c3RlbZROaA9OjBRwcm92aWRlcl9yZXNwb25zZV9pZJROjA1maW5pc2hfcmVhc29ulE6MBnJ1bl9pZJROjA9jb252ZXJzYXRpb25faWSUTowIbWV0YWRhdGGUTowNd29ya3NwYWNlX3JlZpROjA5oaXN0b3J5X2RpZ2VzdJROjA9mYWlsZWRfYXR0ZW1wdHOUTowFc3RhdGWUjAhjb21wbGV0ZZR1Yi4=',NULL,NULL,1798820988557,1798820988558,'py_pickle','pydantic_dbos_var_args_tests',1798820988559);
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
INSERT INTO "workflow_input" VALUES('main-recorded-var-args-function_tool','gAWVKQAAAAAAAAB9lCiMBGFyZ3OUjA1mdW5jdGlvbl90b29slIWUjAZrd2FyZ3OUfZR1Lg==',1798820988257);
INSERT INTO "workflow_input" VALUES('main-recorded-var-args-tool_output','gAWVJwAAAAAAAAB9lCiMBGFyZ3OUjAt0b29sX291dHB1dJSFlIwGa3dhcmdzlH2UdS4=',1798820988393);
INSERT INTO "workflow_input" VALUES('main-recorded-var-args-prompted_output','gAWVKwAAAAAAAAB9lCiMBGFyZ3OUjA9wcm9tcHRlZF9vdXRwdXSUhZSMBmt3YXJnc5R9lHUu',1798820988510);
CREATE TABLE workflow_output (
    workflow_uuid TEXT NOT NULL PRIMARY KEY,
    output TEXT,
    error TEXT,
    retention_timestamp INTEGER NOT NULL DEFAULT (unixepoch('subsec') * 1000)
);
INSERT INTO "workflow_output" VALUES('main-recorded-var-args-function_tool','gAWVxAAAAAAAAACMJXRlc3RzLmR1cmFibGVfZXhlYy52YXJfYXJnc19zY2VuYXJpb3OUjAdPdXRjb21llJOUKYGUfZQojAZvdXRwdXSUjARkb25llIwHcmV0dXJuc5RdlIxndG9vbC1yZXR1cm46IFt7J3R5cGUnOiAnbWlzc2luZycsICdsb2MnOiBbJ3ZhbHVlcyddLCAnbXNnJzogJ0ZpZWxkIHJlcXVpcmVkJywgJ2lucHV0JzogeydsYWJlbCc6ICdhJ319XZRhdWIu',NULL,1798820988372);
INSERT INTO "workflow_output" VALUES('main-recorded-var-args-tool_output','gAWV7wAAAAAAAACMJXRlc3RzLmR1cmFibGVfZXhlYy52YXJfYXJnc19zY2VuYXJpb3OUjAdPdXRjb21llJOUKYGUfZQojAZvdXRwdXSUjAdhOiAoMSwplIwHcmV0dXJuc5RdlCiMZ3Rvb2wtcmV0dXJuOiBbeyd0eXBlJzogJ21pc3NpbmcnLCAnbG9jJzogWyd2YWx1ZXMnXSwgJ21zZyc6ICdGaWVsZCByZXF1aXJlZCcsICdpbnB1dCc6IHsnbGFiZWwnOiAnYSd9fV2UjCR0b29sLXJldHVybjogRmluYWwgcmVzdWx0IHByb2Nlc3NlZC6UZXViLg==',NULL,1798820988489);
INSERT INTO "workflow_output" VALUES('main-recorded-var-args-prompted_output','gAWVywAAAAAAAACMJXRlc3RzLmR1cmFibGVfZXhlYy52YXJfYXJnc19zY2VuYXJpb3OUjAdPdXRjb21llJOUKYGUfZQojAZvdXRwdXSUjAdhOiAoMSwplIwHcmV0dXJuc5RdlIxrcmV0cnktZmVlZGJhY2s6IFt7J3R5cGUnOiAnbWlzc2luZycsICdsb2MnOiAoJ3ZhbHVlcycsKSwgJ21zZyc6ICdGaWVsZCByZXF1aXJlZCcsICdpbnB1dCc6IHsnbGFiZWwnOiAnYSd9fV2UYXViLg==',NULL,1798820988582);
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
INSERT INTO "workflow_status" VALUES('main-recorded-var-args-function_tool','SUCCESS','var_args_workflow',NULL,NULL,NULL,NULL,NULL,NULL,'var-args-recorder',1798820988257,1798820988371,'var-args','',NULL,NULL,1,NULL,NULL,NULL,NULL,NULL,NULL,0,NULL,NULL,NULL,NULL,'py_pickle',NULL,0,0,1798820988371,'null',NULL,NULL,0,'pydantic_dbos_var_args_tests','42e0fed1-a560-4b23-aa73-3b276a5e2e70');
INSERT INTO "workflow_status" VALUES('main-recorded-var-args-tool_output','SUCCESS','var_args_workflow',NULL,NULL,NULL,NULL,NULL,NULL,'var-args-recorder',1798820988393,1798820988488,'var-args','',NULL,NULL,1,NULL,NULL,NULL,NULL,NULL,NULL,0,NULL,NULL,NULL,NULL,'py_pickle',NULL,0,0,1798820988488,'null',NULL,NULL,0,'pydantic_dbos_var_args_tests','089f84c0-2e39-4a86-9537-5da3a8aba9e4');
INSERT INTO "workflow_status" VALUES('main-recorded-var-args-prompted_output','SUCCESS','var_args_workflow',NULL,NULL,NULL,NULL,NULL,NULL,'var-args-recorder',1798820988509,1798820988581,'var-args','',NULL,NULL,1,NULL,NULL,NULL,NULL,NULL,NULL,0,NULL,NULL,NULL,NULL,'py_pickle',NULL,0,0,1798820988581,'null',NULL,NULL,0,'pydantic_dbos_var_args_tests','b0afece5-56bb-4ee1-b10e-2128b144bf3b');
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
