---
title: "ADR-012: Kafka vs RabbitMQ"
team: platform
acl: platform,eng,data
---

# ADR-012: Messaging broker selection

## Context

The sample platform needs domain events across services, peak throughput of 50,000 messages
per second, and 30-day retention for audit and replay.

## Decision

Choose **Kafka** for this workload:

- Per-topic retention supports replay independently of consumer progress.
- Partitioning matches the expected throughput and consumer scaling model.
- Kafka Connect and Schema Registry integrate with the data pipeline.

RabbitMQ remains a valid option for work queues and flexible message routing. Queue messages
are normally removed after acknowledgement; RabbitMQ streams offer different retention semantics.

## Consequences

- Operating Kafka introduces complexity; a managed service can reduce that burden.
- Teams serialize events with Avro and register schemas.
