---
title: "New service onboarding guide"
team: platform
acl: platform,eng
---

# New service onboarding

## Steps

1. Create the service repository from `service-template`, including CI, Dockerfile, and Helm chart.
2. Register the service in `catalog/services.yaml` with its owner and tier.
3. Copy `grafana/standard-dashboard.json` and update the service name.
4. Configure baseline alerts in `alerting/`: p95 latency, error rate, and availability.
5. Request a security review before the first production deployment.

## Production checklist

- [ ] Implement `/healthz` and `/readyz` checks.
- [ ] Define CPU and memory limits in the Helm chart.
- [ ] Create a runbook in `docs/runbooks/`.
