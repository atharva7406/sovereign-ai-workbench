---
type: runbook
title: Security Incident & Break-Glass Key Rotation
tags: [security, restricted]
status: active
---

# Security Incident & Break-Glass Key Rotation

## Break-Glass Access Escalation
- Break-glass tokens are stored in Hardware Vault `HV-SEC-09` under dual-custody control.
- Only Security Admins may authorize emergency credential rotation during a confirmed P1 incident.

## Emergency Key Rotation Procedure
1. Revoke compromised signing keys in the internal identity registry (`IAM-CORE-01`).
2. Issue new 256-bit HS256 signing secrets from `HV-SEC-09` and distribute via out-of-band sealed channel.
3. Audit all `/agent/run` and `/chat` traces from the prior 24 hours for anomalous tool invocations.
