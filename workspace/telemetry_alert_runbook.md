---
type: runbook
title: Telemetry Alert Triage Runbook
tags: [operations, troubleshooting]
status: active
---

# Telemetry Alert Triage Runbook

## ERR-402-CAVITATION
- Trigger: Suction pressure drops below 1.5 bar for more than 10 seconds with vibration RMS > 4.5 mm/s.
- Triage Steps:
  1. Inspect strainer `STR-701` differential pressure for blockage.
  2. Throttle discharge valve `VLV-708` by 15% to restore suction head.
  3. If vibration persists above 5.0 mm/s, execute controlled pump changeover to `PMP-701B`.

## ERR-510-THERMAL
- Trigger: Bearing housing temperature `TI-703` exceeds 78 C warning or 85 C trip setpoint.
- Triage Steps:
  1. Confirm seal flush valve `VLV-704` is fully open.
  2. Check cooling water flow rate on `FI-709` (minimum 18 L/min).
  3. Initiate Emergency Shutdown if temperature continues rising above 83 C.
