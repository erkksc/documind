---
title: "Payments service runbook"
team: platform
acl: platform,eng
---

# Payments service runbook

## Rollback

This sample procedure assumes approved operator access and a confirmed deployment incident.

1. Identify the last stable revision: `kubectl rollout history deployment/payments -n prod`.
2. Run `kubectl rollout undo deployment/payments -n prod --to-revision=N` with the reviewed revision.
3. Verify status: `kubectl rollout status deployment/payments -n prod`.
4. Monitor the payments error dashboard for 15 minutes.
5. If errors persist, follow the incident escalation procedure and notify the incident channel.

## Deployment

CI/CD deploys the service after changes merge into `main`. Approved manual deployments use
`make deploy SERVICE=payments ENV=prod` from the infrastructure repository.

## Common alerts

- `PaymentsErrorRate > 2%`: inspect the payment connector logs.
- `PaymentsLatency p95 > 800ms`: inspect the PostgreSQL connection pool.
