"""Notification adapters: Slack / Microsoft Teams / Google Chat webhooks and
SMTP email.

Subscribed to workflow.awaiting_approval / workflow.completed events so
reviewers get pinged when a gate needs them. Flow-run gates additionally send
`notify_approval` — one-click approve/reject links (email and Google Chat
render real buttons; Slack/Teams fall back to plain links).
"""

from __future__ import annotations

import html as _html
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
            if resp.status_code >= 300:
                self.last_error = f"webhook returned HTTP {resp.status_code}"
                log.warning("slack notify failed: %s", self.last_error)
                return False
            self.last_error = ""
            return True
        except httpx.HTTPError as exc:
            self.last_error = str(exc)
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
            if resp.status_code >= 300:
                self.last_error = f"webhook returned HTTP {resp.status_code}"
                log.warning("teams notify failed: %s", self.last_error)
                return False
            self.last_error = ""
            return True
        except httpx.HTTPError as exc:
            self.last_error = str(exc)
            log.warning("teams notify failed: %s", exc)
            return False


@register_notifier("google_chat")
@connector(ConnectorManifest(
    id="google_chat", kind="notify", title="Google Chat",
    capabilities=("notify", "notify_approval"),
    config=(ConfigField("google_chat_webhook_url", secret=True),)))
class GoogleChatNotifier(Notifier):
    name = "google_chat"

    def __init__(self, settings=None, webhook_url: str = ""):
        self.webhook_url = webhook_url or (settings.google_chat_webhook_url
                                           if settings else "")

    def _post(self, payload: dict) -> bool:
        try:
            resp = httpx.post(self.webhook_url, json=payload, timeout=15)
            if resp.status_code >= 300:
                self.last_error = f"webhook returned HTTP {resp.status_code}"
                log.warning("google chat notify failed: %s", self.last_error)
                return False
            self.last_error = ""
            return True
        except httpx.HTTPError as exc:
            self.last_error = str(exc)
            log.warning("google chat notify failed: %s", exc)
            return False

    def notify(self, title: str, message: str, url: str = "") -> bool:
        text = f"*{title}*\n{message}" + (f"\n{url}" if url else "")
        return self._post({"text": text})

    def notify_approval(self, title: str, message: str, approve_url: str,
                        reject_url: str, details_url: str = "") -> bool:
        buttons = [{"text": "Approve",
                    "onClick": {"openLink": {"url": approve_url}}},
                   {"text": "Reject",
                    "onClick": {"openLink": {"url": reject_url}}}]
        if details_url:
            buttons.append({"text": "Details",
                            "onClick": {"openLink": {"url": details_url}}})
        card = {"cardsV2": [{"cardId": "approval", "card": {
            "header": {"title": title},
            "sections": [{"widgets": [
                {"textParagraph": {"text": message}},
                {"buttonList": {"buttons": buttons}}]}]}}]}
        return self._post(card)


@register_notifier("email")
@connector(ConnectorManifest(
    id="email", kind="notify", title="Email (SMTP)",
    capabilities=("notify", "notify_approval"),
    config=(ConfigField("smtp_host"), ConfigField("smtp_port", required=False),
            ConfigField("smtp_username", required=False),
            ConfigField("smtp_password", secret=True, required=False),
            ConfigField("smtp_from", required=False),
            ConfigField("smtp_to"))))
class EmailNotifier(Notifier):
    name = "email"

    def __init__(self, settings=None):
        self.host = settings.smtp_host
        self.port = int(settings.smtp_port or 587)
        self.username = settings.smtp_username
        self.password = settings.smtp_password
        self.sender = settings.smtp_from or settings.smtp_username or "codeforge@localhost"
        self.recipients = [r.strip() for r in (settings.smtp_to or "").split(",")
                           if r.strip()]
        self.starttls = bool(getattr(settings, "smtp_starttls", True))

    def _send(self, subject: str, text: str, html: str = "") -> bool:
        import smtplib
        from email.mime.multipart import MIMEMultipart
        from email.mime.text import MIMEText
        if not self.recipients:
            self.last_error = "no recipients configured (smtp_to)"
            return False
        msg = MIMEMultipart("alternative")
        msg["Subject"], msg["From"], msg["To"] = subject, self.sender, ", ".join(self.recipients)
        msg.attach(MIMEText(text, "plain"))
        if html:
            msg.attach(MIMEText(html, "html"))
        try:
            with smtplib.SMTP(self.host, self.port, timeout=20) as smtp:
                if self.starttls:
                    smtp.starttls()
                if self.username:
                    smtp.login(self.username, self.password)
                smtp.sendmail(self.sender, self.recipients, msg.as_string())
            self.last_error = ""
            return True
        except (smtplib.SMTPException, OSError) as exc:
            self.last_error = str(exc)
            log.warning("email notify failed: %s", exc)
            return False
        except UnicodeEncodeError as exc:
            # smtplib's AUTH/DATA framing encodes to ascii internally; a stray
            # non-breaking space or other invisible char in a copy-pasted
            # credential raises here with a byte position, not a field name.
            # reconfigure_connectors now strips these on save, but this stays
            # as a clear diagnosis instead of a bare traceback for any value
            # set another way (env var, direct settings edit).
            self.last_error = (
                f"smtp_password or another email field contains a non-ASCII "
                f"character ({exc.reason} at position {exc.start}) — likely an "
                f"invisible character from a copy-paste. Re-enter the "
                f"credential by typing it or pasting into a plain-text editor "
                f"first.")
            log.warning("email notify failed: %s", self.last_error)
            return False

    def notify(self, title: str, message: str, url: str = "") -> bool:
        text = message + (f"\n\n{url}" if url else "")
        if not url:
            return self._send(title, text)
        # a plain-text-only part leaves the URL dead in most mail clients —
        # attach an HTML alternative with a real anchor (plus the visible
        # link for clients that strip button styling)
        safe = _html.escape(url, quote=True)
        label = "View report" if "/api/reports/" in url else "Open link"
        button = ("display:inline-block;padding:10px 22px;border-radius:6px;"
                  "color:#fff;text-decoration:none;font-weight:600;"
                  "background:#4F46E5")
        html = (f"<p>{_html.escape(message)}</p>"
                f'<p><a href="{safe}" style="{button}">{label}</a></p>'
                f'<p style="font-size:12px;color:#6b7280">If the button does '
                f'not work, copy this link:<br>'
                f'<a href="{safe}">{safe}</a></p>')
        return self._send(title, text, html)

    def notify_approval(self, title: str, message: str, approve_url: str,
                        reject_url: str, details_url: str = "") -> bool:
        text = f"{message}\n\nApprove: {approve_url}\nReject: {reject_url}"
        button = ("display:inline-block;padding:10px 22px;border-radius:6px;"
                  "color:#fff;text-decoration:none;font-weight:600")
        html = (f"<p>{_html.escape(message)}</p>"
                f'<p><a href="{_html.escape(approve_url, quote=True)}" '
                f'style="{button};background:#16a34a">Approve</a>&nbsp;&nbsp;'
                f'<a href="{_html.escape(reject_url, quote=True)}" '
                f'style="{button};background:#dc2626">Reject</a></p>')
        if details_url:
            text += f"\nDetails: {details_url}"
            html += (f'<p><a href="{_html.escape(details_url, quote=True)}">'
                     f'View run details</a></p>')
        return self._send(title, text, html)
