"""
meridian_bridge.py — Meridian Deal Partners integration for call-me.

Adds two endpoints:

  POST /meridian/call
    Initiates an outreach call to a prospect. Accepts deal context which gets
    injected into Ashley's system prompt so she knows who she's calling and why.

  POST /meridian/transcript
    Called internally when a Meridian call ends (hooked from call-status).
    Collects the full call transcript and POSTs it to Slack (#mdp-pipeline).

Flow:
  Ashley (Slack) → POST /meridian/call → Twilio dials prospect
  Twilio answers  → /twiml?persona=ashley_meridian&call_sid=<sid>
  Call ends       → /call-status fires → meridian_bridge.on_call_complete()
                  → transcript → Slack deal card
"""

import asyncio
import json
import os
import threading
import time
from datetime import datetime

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import Response
from pydantic import BaseModel

import sessions
import telephony
import transcript_socket
import audio_cache

router = APIRouter(prefix="/meridian")

# call_sid → deal context dict. Populated before the call is placed, consumed
# when the Brain initialises and again when the call ends.
_call_contexts: dict[str, dict] = {}

# Slack webhook for pipeline channel — set via env var
SLACK_PIPELINE_WEBHOOK = os.environ.get("MERIDIAN_SLACK_WEBHOOK", "")
# OR post directly to Ashley's API endpoint on the VPS
ASHLEY_VPS_URL = os.environ.get("ASHLEY_VPS_URL", "")  # e.g. http://63.141.255.49:3000/internal/slack


class MeridianCallRequest(BaseModel):
    phone: str                  # E.164 format e.g. +14155552671
    prospect_name: str          # First name for greeting
    company: str                # Company name
    industry: str = ""          # Sector / industry
    raise_size: str = ""        # e.g. "$8M" — what they filed
    location: str = ""          # City, State
    deal_source: str = ""       # "form_d", "google_maps", "notion_crm"
    extra_notes: str = ""       # Any additional context Ashley should know


def get_call_context(call_sid: str) -> dict | None:
    return _call_contexts.get(call_sid)


def clear_call_context(call_sid: str):
    _call_contexts.pop(call_sid, None)


def build_deal_context_block(req: MeridianCallRequest) -> str:
    """Build the {{DEAL_CONTEXT}} block injected into Ashley's system prompt."""
    lines = [f"Prospect name: {req.prospect_name}",
             f"Company: {req.company}"]
    if req.industry:
        lines.append(f"Sector: {req.industry}")
    if req.raise_size:
        lines.append(f"Raise size: {req.raise_size}")
    if req.location:
        lines.append(f"Location: {req.location}")
    if req.deal_source:
        src_map = {"form_d": "SEC Form D filing", "google_maps": "business listing",
                   "notion_crm": "existing CRM contact"}
        lines.append(f"How we found them: {src_map.get(req.deal_source, req.deal_source)}")
    if req.extra_notes:
        lines.append(f"Notes: {req.extra_notes}")
    return "\n".join(lines)


@router.post("/call")
async def start_meridian_call(req: MeridianCallRequest):
    """Place an outreach call to a prospect with deal context injected."""
    deal_context = build_deal_context_block(req)

    # Place the call — persona=ashley_meridian, deal_context passed via query param
    # (telephony.place_call_with_context stores it and passes call_sid back)
    call_sid = await telephony.place_call_with_context(
        to_number=req.phone,
        persona="ashley_meridian",
        deal_context=deal_context,
        prospect_name=req.prospect_name,
    )

    # Store full context for post-call transcript + CRM update
    _call_contexts[call_sid] = {
        "prospect_name": req.prospect_name,
        "company": req.company,
        "industry": req.industry,
        "raise_size": req.raise_size,
        "phone": req.phone,
        "deal_context": deal_context,
        "started_at": datetime.utcnow().isoformat(),
    }

    # Pre-warm greeting
    asyncio.create_task(
        asyncio.to_thread(audio_cache.prewarm_greeting, call_sid, "ashley_meridian")
    )

    print(f"[meridian] call placed → {req.phone} ({req.company}) SID={call_sid}")
    return {"call_sid": call_sid, "status": "dialing"}


def on_call_complete(call_sid: str, duration_s: int):
    """
    Called from telephony.call_status when a Meridian call ends.
    Collects transcript, classifies outcome, posts to Slack.
    Run in a background thread (called from the FastAPI event loop via to_thread).
    """
    ctx = _call_contexts.get(call_sid)
    if not ctx:
        return  # not a Meridian call

    # Pull transcript from history
    history = transcript_socket._history.get(call_sid, [])
    user_lines = []
    ashley_lines = []
    for raw in history:
        try:
            ev = json.loads(raw)
            if ev.get("event") == "user_transcript":
                user_lines.append(ev.get("text", ""))
            elif ev.get("event") == "assistant_sentence":
                ashley_lines.append(ev.get("text", ""))
        except Exception:
            pass

    full_transcript = ""
    # interleave: ashley tends to go first (greeting), then user, alternating
    # simplified: just label each block
    if ashley_lines or user_lines:
        full_transcript = "\n".join(
            [f"Ashley: {t}" for t in ashley_lines[:3]] +
            [f"Prospect: {t}" for t in user_lines[:3]]
        )

    # Classify outcome from transcript keywords
    prospect_text = " ".join(user_lines).lower()
    if any(w in prospect_text for w in ["yes", "interested", "sure", "love to", "sounds good", "tell me more", "open to it"]):
        outcome = "interested"
        outcome_label = "Interested — follow up today"
        next_step = "Tan to email today. Add to pipeline at Call Booked."
    elif any(w in prospect_text for w in ["no", "not interested", "not right now", "wrong", "don't", "stop"]):
        outcome = "not_interested"
        outcome_label = "Not interested"
        next_step = "Mark no_response. Re-engage in 60 days."
    elif any(w in prospect_text for w in ["maybe", "later", "busy", "bad time", "call back"]):
        outcome = "callback"
        outcome_label = "Bad timing — call back"
        next_step = "Schedule callback in 2 weeks."
    elif duration_s < 15:
        outcome = "no_answer"
        outcome_label = "No answer / voicemail"
        next_step = "Try again tomorrow. Send email follow-up."
    else:
        outcome = "unclear"
        outcome_label = "Unclear — review transcript"
        next_step = "Read transcript and decide next step."

    company = ctx.get("company", "Unknown")
    prospect = ctx.get("prospect_name", "")
    industry = ctx.get("industry", "")
    raise_size = ctx.get("raise_size", "")

    slack_msg = (
        f"*Call complete — {company}*"
        + (f" ({prospect})" if prospect else "")
        + (f" · {industry}" if industry else "")
        + (f" · {raise_size}" if raise_size else "")
        + f"\n*Outcome:* {outcome_label}"
        + (f"\n*Transcript snippet:*\n>{full_transcript[:400].replace(chr(10), chr(10)+'>')}" if full_transcript else "")
        + f"\n*Next step:* {next_step}"
        + f"\n_Duration: {duration_s}s · SID: {call_sid}_"
    )

    # Post to Slack
    _post_to_slack(slack_msg)

    # Clean up
    clear_call_context(call_sid)
    print(f"[meridian] call complete — {company} — {outcome}")


def _post_to_slack(text: str):
    """Post to #mdp-pipeline via webhook or Ashley VPS endpoint."""
    if SLACK_PIPELINE_WEBHOOK:
        try:
            with httpx.Client(timeout=10) as client:
                client.post(SLACK_PIPELINE_WEBHOOK, json={"text": text})
        except Exception as e:
            print(f"[meridian] Slack webhook error: {e}")
    elif ASHLEY_VPS_URL:
        try:
            with httpx.Client(timeout=10) as client:
                client.post(ASHLEY_VPS_URL, json={"channel": "pipeline", "text": text})
        except Exception as e:
            print(f"[meridian] Ashley VPS post error: {e}")
    else:
        print(f"[meridian] No Slack target set. Message:\n{text}")
