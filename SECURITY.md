# Security policy

## Reporting a vulnerability

Do not open a public issue for a security problem. Report it privately: open this repository's **Security** tab and click **Report a vulnerability**.

Include the affected version, your configuration, and a minimal reproduction. Say which input you control and what it lets you reach.

## What we treat as a vulnerability

A security advisory is for a broken security boundary that Pydantic AI documents, with a clear and realistic path for an attacker to exploit it: from input the attacker controls to infrastructure, credentials, or other people's data. For example:

- a request that gets past a documented address block into an internal network or a cloud-metadata endpoint;
- code or file access outside a sandbox whose documentation promises isolation;
- a credential sent to a service other than the one it was issued for, or to end users;
- an action that skips an authorization check the library enforces, such as a tool approval.

When there is no clear exploitation path, we harden the code as a bug instead, even when the affected code is security-related. We fix these as ordinary bugs, in public pull requests listed in the release notes:

- denial of service and resource exhaustion;
- your own secrets or content appearing in your own traces or logs;
- an address, range, or encoding that an existing block list does not cover yet;
- browser traffic that an egress policy's documentation says it doesn't cover, such as DNS rebinding where the documentation says it stays open;
- prompt injection, including text that imitates the application's instructions or a chat-template turn, that gets past none of the controls above;
- reports that need the attacker to already hold a secret, such as an unguessable identifier;
- reports that need a secure default turned off, or a configuration the documentation advises against;
- reports that get past a filter the threat model says is not a boundary, such as `ToolCallJudge`, `ApprovalReviewer`, `Permissions` rules or shell command filters;
- reports against a beta package's own code, such as Pax before its 1.0 release, or against an example or documentation snippet, unless the library code it calls breaks a documented boundary.

[THREAT_MODEL.md](THREAT_MODEL.md#what-we-treat-as-a-vulnerability) has the full bar and the boundaries it applies to. If you are not sure, report privately. If a report falls outside the bar, we close it and ask you to open a public issue, or open one ourselves with your agreement.

## Advisories and CVEs

The same bar applies to every report, including problems we find ourselves. We publish a GitHub security advisory once patched releases are available, and Pydantic's CVE Numbering Authority assigns its CVE. Where several reports share an attack vector and are fixed in the same release, we publish one advisory that covers them and credit every reporter.

Fixes, for vulnerabilities and bugs alike, ship in new V2 releases: upgrade to the latest release to receive them. V1 receives security fixes for at least 6 months after V2's stable release, as the [version policy](docs/version-policy.md) describes.

## Severity

We score advisories with CVSS 3.1 for the library itself, assuming the reasonable worst-case deployment and stating that assumption in the advisory. [How we score](THREAT_MODEL.md#how-we-score) explains each metric.
