"""Notification adapters: Slack and Microsoft Teams incoming webhooks.

Subscribed to workflow.awaiting_approval / workflow.completed events so
reviewers get pinged when a gate needs them.
"""

from __future__ import annotations

import logging

import httpx

from codeforge.integrations.base import Notifier, register_notifier
from codeforge.integrations.manifest import ConfigField, ConnectorManifest, connector

log = logging.getLogger("codeforge.notify")


@register_notifier("slack")
@connector(ConnectorManifest(
    id="slack", kind="notify", title="Slack",
    capabilities=("notify",),
    config=(ConfigField("slack_webhook_url", secret=True),)))
class SlackNotifier(Notifier):
    name = "slack"

    def __init__(self, settings=None, webhook_url: str = ""):
        self.webhook_url = webhook_url or (settings.slack_webhook_url if settings else "")

    def notify(self, title: str, message: str, url: str = "") -> bool:
        text = f"*{title}*\n{message}" + (f"\n<{url}>" if url else "")
        try:
            resp = httpx.post(self.webhook_url, json={"text": text}, timeout=15)
            return resp.status_code < 300
        except httpx.HTTPError as exc:
            log.warning("slack notify failed: %s", exc)
            return False


@register_notifier("teams")
@connector(ConnectorManifest(
    id="teams", kind="notify", title="Microsoft Teams",
    capabilities=("notify",),
    config=(ConfigField("teams_webhook_url", secret=True),)))
class TeamsNotifier(Notifier):
    name = "teams"

    def __init__(self, settings=None, webhook_url: str = ""):
        self.webhook_url = webhook_url or (settings.teams_webhook_url if settings else "")

    def notify(self, title: str, message: str, url: str = "") -> bool:
        card = {"@type": "MessageCard", "@context": "https://schema.org/extensions",
                "summary": title, "title": title, "text": message}
        if url:
            card["potentialAction"] = [{"@type": "OpenUri", "name": "Open",
                                        "targets": [{"os": "default", "uri": url}]}]
        try:
            resp = httpx.post(self.webhook_url, json=card, timeout=15)
            return resp.status_code < 300
        except httpx.HTTPError as exc:
            log.warning("teams notify failed: %s", exc)
            return False
