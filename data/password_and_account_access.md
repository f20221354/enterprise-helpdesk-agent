---
policy_id: POL-IT-001
category: it_access
title: Password and Account Access Policy
owner: IT Service Desk
last_reviewed: 2026-09-01
---

# Password and Account Access Policy

## Scope

This policy covers Acme Corp single sign-on (SSO) accounts, including password
resets, forgotten passwords, and account lockouts. It applies to all employees
and contractors with an active Acme directory account.

## Resetting a forgotten password

Employees may reset their own password at any time via the self-service portal
at reset.acme.internal. The reset link is valid for 15 minutes. Self-service
reset requires a previously enrolled second factor.

If the employee has not enrolled a second factor, the reset must be performed
by the IT Service Desk after identity verification. Identity verification
requires a live video call with a manager present. The Service Desk must never
reset a password based on an email or chat request alone.

## Account lockouts

Accounts lock automatically after 5 consecutive failed sign-in attempts. A
locked account unlocks automatically after 30 minutes with no further attempts.

Employees who need immediate access before the 30-minute window expires may
request a manual unlock from the IT Service Desk. Manual unlocks are logged and
reviewed monthly by the Security team.

## Password requirements

Passwords must be at least 14 characters and must not reuse any of the previous
10 passwords. Passwords expire every 365 days. Acme does not require periodic
rotation more frequently than annually, in line with current NIST guidance.

## Shared and service accounts

Shared human-use accounts are prohibited. Service accounts are provisioned only
through a ticket approved by the system owner and are reviewed each quarter.
Service account credentials are stored in the Acme secret manager and must
never be shared over email or chat.
