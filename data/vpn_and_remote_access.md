---
policy_id: POL-IT-002
category: it_access
title: VPN and Remote Access Policy
owner: Network Engineering
last_reviewed: 2026-07-15
---

# VPN and Remote Access Policy

## Scope

This policy covers remote connectivity to Acme Corp internal networks,
including the corporate VPN client, split tunnelling rules, and access from
personal devices.

## Requesting VPN access

VPN access is granted automatically to all full-time employees on their start
date. Contractors must request VPN access through a ticket approved by their
engagement manager; contractor VPN grants expire after 90 days and must be
renewed.

## Connection problems

The most common cause of a failed VPN connection is an expired device
certificate. Device certificates are valid for 12 months and renew silently
when the laptop is connected to the office network at least once per year.

If the VPN client reports "certificate expired" or "authentication failed",
the employee should connect to the office network or a guest network and run
the Acme Device Refresh tool. If the error persists after a refresh, the IT
Service Desk should collect the client log bundle before escalating to Network
Engineering.

## Split tunnelling and restricted destinations

Split tunnelling is enabled by default so that personal traffic does not
traverse Acme infrastructure. Access to production databases and the finance
network is excluded from split tunnelling and always routes through the VPN.

Production database access additionally requires membership in the relevant
access group and is not granted by VPN access alone.

## Personal devices

Personal devices may connect to the VPN only through the browser-based portal,
which provides access to web applications only. Full network access from a
personal device is not permitted under any circumstances.
