"""
generate_dataset.py
--------------------
Builds data/dataset.json: 150 synthetic (past email, sent reply) pairs for
a fictional B2B SaaS, Nimbus Cloud.

WHY SUB-INTENTS (the fix in this version):
Earlier versions of this dataset gave each of the 15 top-level categories
(Account, Billing, ...) exactly ONE shared policy snippet. That's too
coarse: a category like "Account" really contains several distinct
customer issues (password-reset delivery, ownership transfer, email
change) that each need their OWN accurate policy fact -- lumping them
under one snippet meant an email about issue A could get grounded in
issue B's policy just because they share a category.

So every category here is split into 2 SUB-INTENTS, each with its own:
  - subject/body template pool (so wording is specific to that sub-issue)
  - accurate company_policy_context (not shared with the other sub-intent)
  - its own expected_points checklist
  - its own sent_reply template

5 variants per sub-intent x 2 sub-intents x 15 categories = 150 examples,
matching the original dataset size.

Each record keeps a `sub_intent` field (in addition to `category`) so the
retriever/generator/evaluator can reason at the more precise level when
useful, while `category` is kept for backwards-compatible category-level
reporting (see evaluator.py's mean_by_category).

This is still synthetic, template-parameterized data (see README for the
representativeness discussion) -- this change improves how ACCURATE the
ground truth is per example, not the general nature of the dataset.

Run: python data/generate_dataset.py
"""
import json
import os
import random

random.seed(42)

OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset.json")

FIRST_NAMES = ["Jordan", "Priya", "Sam", "Alex", "Tunde", "Maria", "Chen", "Fatima",
               "Liam", "Aisha", "Noah", "Yuki", "Carlos", "Grace", "Omar", "Elena",
               "Ravi", "Sofia", "Ethan", "Ngozi"]
LAST_NAMES = ["Kim", "Shah", "Lee", "Okafor", "Novak", "Rossi", "Wang", "Ahmed",
              "Byrne", "Khan", "Silva", "Tanaka", "Diaz", "Murphy", "Haddad", "Petrov"]

SENTIMENTS = ["neutral", "frustrated", "angry", "anxious", "positive"]
PRIORITIES = ["low", "medium", "high"]
CUSTOMER_TYPES = ["Free", "Pro", "Enterprise"]


def name():
    return f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"


def amount():
    return random.choice([9, 19, 29, 49, 99, 149, 199])


def days_ago():
    return random.choice([3, 5, 8, 12, 20, 30, 45])


def ticket_num():
    return f"#{random.randint(10000, 99999)}"


# ---------------------------------------------------------------------
# CATEGORY DEFINITIONS
# Each category -> list of exactly 2 sub-intents.
# Each sub-intent -> subject_templates, body_template, policy, points,
# reply_template. Templates use {name}, {amount}, {days}, {ticket} where
# relevant; filled in per variant.
# ---------------------------------------------------------------------
CATEGORIES = {

    "Account": [
        {
            "sub_intent": "password_reset_not_received",
            "subjects": ["Unable to receive password reset email",
                         "Password reset link never arrives",
                         "Reset email not showing up"],
            "body": ("Hello Support,\n\nI've requested a password reset {n} times but nothing has "
                     "arrived in my inbox or spam folder. Could you help me regain access?\n\nThanks"),
            "policy": ("If a password reset email is not received: first check spam/junk folders and "
                       "add no-reply@nimbuscloud.com to safe senders; delivery can take up to 15 minutes; "
                       "if still missing after 30 minutes, support can trigger a manual reset link once "
                       "identity is verified via the account's registered phone or backup email."),
            "points": ["mentions checking spam/junk folder", "mentions the 15-30 minute delivery window",
                       "offers a manual reset after identity verification"],
            "reply": ("Hi {name}, please check spam/junk and add us to safe senders first — delivery can "
                      "take up to 15 minutes. If it's still missing after 30 minutes, I can trigger a "
                      "manual reset once we verify your identity. Best, Nimbus Cloud Support"),
        },
        {
            "sub_intent": "ownership_transfer",
            "subjects": ["Transferring workspace ownership to a colleague",
                         "How do I hand off account ownership",
                         "Need to change who owns our workspace"],
            "body": ("Hi, I'm leaving the company in {days} days and need to transfer ownership of our "
                     "workspace to a colleague before I lose access. What's the process?"),
            "policy": ("Workspace ownership transfers require written confirmation from the CURRENT owner's "
                       "registered email, naming the new owner's email; a 24-hour security hold is applied "
                       "before the transfer completes, during which either party can cancel it."),
            "points": ["explains confirmation must come from current owner's registered email",
                       "mentions the 24-hour hold before completion"],
            "reply": ("Hi {name}, we just need written confirmation from your registered email naming the "
                      "new owner. A 24-hour security hold applies before it completes. Best, Nimbus Cloud Support"),
        },
    ],

    "Billing": [
        {
            "sub_intent": "duplicate_charge",
            "subjects": ["Charged twice this month", "Duplicate charge on my card",
                         "Double billing issue"],
            "body": ("I noticed two charges of ${amt} on my card this month for the same subscription "
                     "(ticket {ticket}). Can you confirm this is an error and refund the duplicate?"),
            "policy": ("Confirmed duplicate charges (two identical charges within the same billing cycle) "
                       "are refunded automatically within 5-7 business days once verified in the payment "
                       "processor logs; no manager approval is needed for a confirmed duplicate."),
            "points": ["confirms duplicate charges are refunded once verified",
                       "gives the 5-7 business day refund timeline"],
            "reply": ("Hi {name}, I can see the duplicate charge and confirmed duplicates are refunded "
                      "within 5-7 business days once verified in our payment logs. Best, Nimbus Cloud Support"),
        },
        {
            "sub_intent": "unexpected_price_increase",
            "subjects": ["Why did my subscription price go up", "Unexpected price increase",
                         "My bill is higher than usual"],
            "body": ("My last invoice was ${amt} more than usual and I don't recall being told about a "
                     "price change. Can you explain why?"),
            "policy": ("Price changes take effect only after 30 days' advance email notice to the "
                       "account's billing contact; if no notice was sent, the increase is reversed and the "
                       "prior rate is honored for the current cycle."),
            "points": ["mentions the 30-day advance notice requirement",
                       "states the increase is reversed if no notice was sent"],
            "reply": ("Hi {name}, price changes require 30 days' advance notice — if none was sent to you, "
                      "we'll reverse the increase and honor your prior rate this cycle. Best, Nimbus Cloud Support"),
        },
    ],

    "Technical": [
        {
            "sub_intent": "app_not_loading",
            "subjects": ["App stuck on loading screen", "Dashboard won't load",
                         "Nimbus Cloud not loading at all"],
            "body": ("The dashboard has been stuck on a loading spinner for {days} minutes now on Chrome. "
                     "I've refreshed and cleared cache with no luck."),
            "policy": ("For a stuck loading screen: first ask the customer to try an incognito window (rules "
                       "out extensions) and confirm current status at status.nimbuscloud.com; if both are "
                       "clean, escalate to on-call engineering with browser + OS + timestamp."),
            "points": ["suggests trying an incognito window", "points to the status page",
                       "offers escalation with browser/OS/timestamp details"],
            "reply": ("Hi {name}, could you try an incognito window and check status.nimbuscloud.com? If it's "
                      "still stuck, send me your browser, OS, and the time it happened and I'll escalate to "
                      "engineering. Best, Nimbus Cloud Support"),
        },
        {
            "sub_intent": "export_failing",
            "subjects": ["CSV export not downloading", "Can't export my tasks",
                         "Export button does nothing"],
            "body": ("I've been trying to export my project tasks to CSV for the last hour and nothing "
                     "downloads. This is blocking a report I owe today."),
            "policy": ("Exports over 5,000 rows are generated asynchronously and emailed as a download link "
                       "within 10 minutes rather than downloading instantly; under 5,000 rows should download "
                       "immediately, and if it doesn't, clearing the export queue via support usually resolves it."),
            "points": ["explains the 5,000-row async/email threshold",
                       "offers to clear the export queue if under that threshold"],
            "reply": ("Hi {name}, exports over 5,000 rows get emailed as a link within 10 minutes instead of "
                      "downloading instantly. If yours is smaller and still stuck, I can clear the export "
                      "queue for you. Best, Nimbus Cloud Support"),
        },
    ],

    "Security": [
        {
            "sub_intent": "suspicious_login",
            "subjects": ["Got an alert about a login I don't recognize", "Suspicious login notification",
                         "Unknown device accessed my account"],
            "body": ("I received an email saying my account was accessed from a new device/location I don't "
                     "recognize. Should I be worried?"),
            "policy": ("On any unrecognized-login report: immediately force-expire all active sessions, "
                       "require a password reset, and enable MFA prompt on next login; no waiting period, "
                       "this happens the moment the customer reports it."),
            "points": ["confirms sessions will be force-expired immediately",
                       "mentions requiring a password reset and enabling MFA"],
            "reply": ("Hi {name}, I've force-expired all active sessions right away and you'll be prompted "
                      "to reset your password and enable MFA on next login. Best, Nimbus Cloud Support"),
        },
        {
            "sub_intent": "two_factor_locked_out",
            "subjects": ["Lost my 2FA device, can't log in", "Locked out after losing phone",
                         "Two-factor authentication device lost"],
            "body": ("I lost the phone with my authenticator app and now can't get past the 2FA prompt to "
                     "log in. How do I regain access?"),
            "policy": ("Losing a 2FA device requires identity verification via a government ID match against "
                       "account records before MFA is reset; backup codes (given at MFA setup) can bypass this "
                       "entirely if the customer still has them."),
            "points": ["asks whether the customer has backup codes",
                       "explains the government-ID verification path if not"],
            "reply": ("Hi {name}, do you still have your backup codes from setup? Those work instantly. "
                      "If not, we'll need a quick government ID match to reset MFA. Best, Nimbus Cloud Support"),
        },
    ],

    "API": [
        {
            "sub_intent": "rate_limit_errors",
            "subjects": ["Getting 429 rate limit errors", "API rate limited constantly",
                         "Too many requests error from your API"],
            "body": ("Our integration keeps hitting 429 errors even though we're well under what I thought "
                     "the limit was. Ticket {ticket}."),
            "policy": ("API rate limit is 600 requests/minute per API key on the Pro plan and 2,000/minute "
                       "on Enterprise; 429s beyond that reflect burst traffic, not a bug, and are resolved by "
                       "adding exponential backoff or requesting a temporary limit increase for migrations."),
            "points": ["states the correct requests/minute limit for the plan",
                       "suggests exponential backoff or a temporary increase"],
            "reply": ("Hi {name}, your plan's limit is 600 requests/minute (2,000 on Enterprise) — 429s past "
                      "that are burst traffic. I'd suggest exponential backoff, or I can request a temporary "
                      "increase if you're mid-migration. Best, Nimbus Cloud Support"),
        },
        {
            "sub_intent": "webhook_not_firing",
            "subjects": ["Webhooks stopped firing", "Not receiving webhook events",
                         "Webhook endpoint isn't getting called"],
            "body": ("Our webhook endpoint stopped receiving events {days} days ago with no changes on our "
                     "end. Is something wrong on your side?"),
            "policy": ("Webhooks are automatically disabled after 20 consecutive delivery failures (e.g. "
                       "endpoint returning non-2xx) to avoid retry storms; re-enabling requires confirming the "
                       "endpoint now returns 2xx, then a manual re-enable from the dashboard or support."),
            "points": ["explains the 20-consecutive-failure auto-disable rule",
                       "asks to confirm the endpoint now returns 2xx before re-enabling"],
            "reply": ("Hi {name}, webhooks auto-disable after 20 consecutive failures to prevent retry storms "
                      "— that's likely what happened. Once your endpoint returns 2xx again, I can re-enable "
                      "it. Best, Nimbus Cloud Support"),
        },
    ],

    "Subscription": [
        {
            "sub_intent": "downgrade_timing",
            "subjects": ["When does my downgrade take effect", "Downgrading plan, when does it apply",
                         "Confused about downgrade timing"],
            "body": ("I downgraded from Pro to Free but I'm still being charged the Pro rate. When does the "
                     "downgrade actually apply?"),
            "policy": ("Downgrades take effect at the START of the next billing cycle, not immediately; the "
                       "customer keeps Pro features and is billed at the Pro rate until that cycle ends, then "
                       "moves to Free automatically with no further charge."),
            "points": ["explains downgrade applies at next billing cycle, not immediately",
                       "confirms no further charge after that"],
            "reply": ("Hi {name}, downgrades apply at the start of your next billing cycle, so you'll keep "
                      "Pro until then with no further charge after. Best, Nimbus Cloud Support"),
        },
        {
            "sub_intent": "seat_count_change",
            "subjects": ["How do I add more seats", "Need to reduce number of seats",
                         "Changing seat count mid-cycle"],
            "body": ("We need to go from 10 to 15 seats on our plan. Is that prorated or do we pay full "
                     "price for the extra seats this month?"),
            "policy": ("Adding seats mid-cycle is prorated for the remaining days in the current billing "
                       "cycle and charged immediately; removing seats mid-cycle takes effect at the next "
                       "renewal with no partial refund for the current cycle."),
            "points": ["explains added seats are prorated and charged immediately",
                       "explains removed seats take effect next renewal, no partial refund"],
            "reply": ("Hi {name}, adding seats is prorated for the rest of this cycle and charged now; "
                      "removals apply at next renewal with no partial refund. Best, Nimbus Cloud Support"),
        },
    ],

    "Integrations": [
        {
            "sub_intent": "slack_integration_broken",
            "subjects": ["Slack integration stopped posting", "Notifications not showing in Slack",
                         "Slack connection seems broken"],
            "body": ("Our Slack channel stopped getting task notifications about {days} days ago. Nothing "
                     "changed on our Slack side."),
            "policy": ("Slack integration tokens expire after 90 days of the connecting user having no "
                       "Nimbus Cloud login activity; fix is reconnecting via Settings > Integrations > Slack, "
                       "which refreshes the token without losing channel configuration."),
            "points": ["explains the 90-day inactive-token expiry",
                       "gives the reconnect path that preserves channel config"],
            "reply": ("Hi {name}, Slack tokens expire after 90 days of inactivity on the connecting login — "
                      "reconnecting via Settings > Integrations > Slack refreshes it without losing your "
                      "channel setup. Best, Nimbus Cloud Support"),
        },
        {
            "sub_intent": "calendar_sync_issue",
            "subjects": ["Google Calendar sync missing events", "Calendar integration out of date",
                         "Tasks not showing in my calendar"],
            "body": ("Tasks with due dates aren't showing up in my synced Google Calendar anymore. Ticket "
                     "{ticket}."),
            "policy": ("Calendar sync runs on a 15-minute polling interval, not real-time; if events are "
                       "missing beyond that window, the fix is disconnecting and reconnecting the calendar "
                       "under Settings > Integrations > Calendar, which forces a full re-sync."),
            "points": ["explains the 15-minute polling interval",
                       "gives the disconnect/reconnect fix for a full re-sync"],
            "reply": ("Hi {name}, sync runs every 15 minutes rather than instantly — if it's been longer than "
                      "that, disconnecting and reconnecting your calendar under Settings > Integrations forces "
                      "a full re-sync. Best, Nimbus Cloud Support"),
        },
    ],

    "Bug Reports": [
        {
            "sub_intent": "ui_visual_glitch",
            "subjects": ["Sidebar overlapping content", "Visual bug on task board",
                         "Layout looks broken on my screen"],
            "body": ("The sidebar is overlapping the task cards, making some of them unreadable, since "
                     "your last update."),
            "policy": ("Cosmetic/visual bugs are logged with browser + OS + screenshot and triaged within 2 "
                       "business days; no workaround is promised for purely visual issues since they don't "
                       "block functionality, only a fix timeline."),
            "points": ["asks for browser/OS/screenshot to log it",
                       "gives the 2-business-day triage timeline, not a fix promise"],
            "reply": ("Hi {name}, could you send your browser, OS, and a screenshot? I'll log it — visual "
                      "bugs like this get triaged within 2 business days. Best, Nimbus Cloud Support"),
        },
        {
            "sub_intent": "data_loss_bug",
            "subjects": ["My task descriptions got wiped", "Lost data after an update",
                         "Content disappeared from my tasks"],
            "body": ("After the app updated this morning, several of my task descriptions are now empty. "
                     "This looks like real data loss."),
            "policy": ("Any reported data-loss bug is treated as P0: engineering is paged immediately, and "
                       "the customer's workspace is restored from the most recent nightly backup (max 24 "
                       "hours of data at risk) while the root cause is investigated."),
            "points": ["confirms this is treated as P0/urgent, engineering paged immediately",
                       "explains restoration from nightly backup and the 24-hour risk window"],
            "reply": ("Hi {name}, I've flagged this as P0 and paged engineering immediately. We'll restore "
                      "your workspace from last night's backup — at most 24 hours of data is at risk. Best, "
                      "Nimbus Cloud Support"),
        },
    ],

    "Feature Requests": [
        {
            "sub_intent": "requesting_new_feature",
            "subjects": ["Would love a dark mode option", "Feature request: recurring tasks",
                         "Any plans for a mobile app"],
            "body": ("Is there any plan to add recurring tasks as a feature? It would save our team a lot "
                     "of manual work."),
            "policy": ("All feature requests are logged in the public roadmap board and voted on by "
                       "customers; product reviews the top-voted items quarterly, but no specific feature "
                       "is ever promised a ship date in a support reply."),
            "points": ["explains requests go on the public roadmap board for voting",
                       "avoids promising a specific ship date"],
            "reply": ("Hi {name}, I've logged this on our public roadmap board where customers can vote — "
                      "product reviews top items quarterly. I can't promise a ship date, but I'll make sure "
                      "it's tracked. Best, Nimbus Cloud Support"),
        },
        {
            "sub_intent": "requesting_existing_feature_visibility",
            "subjects": ["Does Nimbus Cloud support subtasks", "Can you filter tasks by multiple tags",
                         "Is there a way to bulk-edit tasks"],
            "body": ("Is there currently a way to bulk-edit multiple tasks at once? I couldn't find it in "
                     "the UI."),
            "policy": ("Some requested capabilities already exist but are not prominently surfaced in the "
                       "UI (e.g. bulk-edit is available via multi-select + right-click); support should point "
                       "to the existing feature and its exact location before treating it as a gap."),
            "points": ["confirms whether the feature already exists",
                       "gives the exact UI location to find it"],
            "reply": ("Hi {name}, good news — bulk-edit already exists: select multiple tasks then "
                      "right-click for the option. Best, Nimbus Cloud Support"),
        },
    ],

    "Sales": [
        {
            "sub_intent": "enterprise_pricing_inquiry",
            "subjects": ["Pricing for 200+ seats", "Enterprise plan quote request",
                         "Need volume pricing info"],
            "body": ("We're evaluating Nimbus Cloud for about 200 users. Can you share Enterprise pricing "
                     "or connect me with sales?"),
            "policy": ("Deals above 50 seats are routed to the sales team for custom volume pricing (not "
                       "published rates); support's job is to collect seat count + timeline and hand off to "
                       "sales within 1 business day, not to quote a number."),
            "points": ["explains this is routed to sales for custom pricing, not a published rate",
                       "commits to a 1-business-day handoff"],
            "reply": ("Hi {name}, at that seat count our sales team handles custom pricing directly — I've "
                      "passed along your seat count and they'll follow up within 1 business day. Best, Nimbus "
                      "Cloud Support"),
        },
        {
            "sub_intent": "trial_extension_request",
            "subjects": ["Can I get a trial extension", "Need more time on my free trial",
                         "Trial ending before we finish evaluating"],
            "body": ("Our 14-day trial ends tomorrow but our team hasn't finished evaluating yet. Can we "
                     "get an extension?"),
            "policy": ("A one-time 14-day trial extension is granted automatically on request, no approval "
                       "needed, as long as the account hasn't already received one; a second extension "
                       "requires sales approval."),
            "points": ["grants the extension without requiring approval, if first request",
                       "notes a second extension needs sales approval"],
            "reply": ("Hi {name}, happy to extend your trial another 14 days, no approval needed on a first "
                      "request. Just flagging a second extension would need sales sign-off. Best, Nimbus "
                      "Cloud Support"),
        },
    ],

    "Onboarding": [
        {
            "sub_intent": "import_data_from_competitor",
            "subjects": ["How do I import from Asana", "Migrating data from Trello",
                         "Bringing over our existing project data"],
            "body": ("We're switching from Asana and have about 300 tasks. What's the best way to import "
                     "them into Nimbus Cloud?"),
            "policy": ("Imports from Asana, Trello, and Monday.com are supported via a CSV template "
                       "(Settings > Import) for up to 5,000 rows; above that, the onboarding team runs a "
                       "one-time assisted migration at no extra cost on Pro/Enterprise plans."),
            "points": ["mentions the CSV template import path",
                       "offers assisted migration above 5,000 rows at no extra cost"],
            "reply": ("Hi {name}, for 300 tasks the CSV template under Settings > Import will work great. "
                      "If you ever go above 5,000 rows, our onboarding team does an assisted migration at no "
                      "extra cost. Best, Nimbus Cloud Support"),
        },
        {
            "sub_intent": "team_invite_not_working",
            "subjects": ["Teammates aren't getting invite emails", "Invite link expired",
                         "Can't get my team set up"],
            "body": ("I invited 5 teammates {days} days ago and none of them received the invite email."),
            "policy": ("Invite links expire after 7 days; if teammates haven't accepted within that window, "
                       "the fix is resending (not re-creating) the invite from the Members page, which issues "
                       "a fresh 7-day link without needing the invitee to do anything different."),
            "points": ["explains the 7-day invite expiry",
                       "gives the resend (not re-create) fix from the Members page"],
            "reply": ("Hi {name}, invite links expire after 7 days — since it's been a while, just hit resend "
                      "(not re-invite) on the Members page for a fresh link. Best, Nimbus Cloud Support"),
        },
    ],

    "Refunds": [
        {
            "sub_intent": "refund_outside_window",
            "subjects": ["Requesting a refund, past the 14 days", "Refund for a plan I no longer use",
                         "Can I get money back after 14 days"],
            "body": ("I'd like a refund for this billing cycle, though I know it's past your normal 14-day "
                     "window. My situation: {reason}."),
            "policy": ("Refunds outside the standard 14-day window require a manager exception; while that's "
                       "reviewed, support can offer account credit equal to the requested amount as an "
                       "immediate alternative, which does not require approval."),
            "points": ["explains the manager-exception process for the timing",
                       "offers account credit as an immediate, no-approval alternative"],
            "reply": ("Hi {name}, that's outside our standard window so it needs a manager exception — while "
                      "that's reviewed, I can offer account credit for the amount right away, no approval "
                      "needed. Best, Nimbus Cloud Support"),
        },
        {
            "sub_intent": "refund_for_service_outage",
            "subjects": ["Refund due to the outage last week", "Service was down, want a refund",
                         "Downtime affected our team, refund request"],
            "body": ("Your service was down for several hours during the outage on {days} days ago and it "
                     "affected our team's deadlines. Can we get a refund for that time?"),
            "policy": ("For any outage exceeding the published 99.9% uptime SLA, affected customers receive "
                       "an automatic prorated credit for the downtime — no request or manager approval "
                       "needed, applied to the next invoice automatically."),
            "points": ["confirms this is automatic per the uptime SLA, not something to request",
                       "explains the prorated credit is applied to the next invoice"],
            "reply": ("Hi {name}, that outage did breach our uptime SLA, so a prorated credit is applied "
                      "automatically to your next invoice — no request needed on your end. Best, Nimbus "
                      "Cloud Support"),
        },
    ],

    "Cancellation": [
        {
            "sub_intent": "cancel_subscription",
            "subjects": ["I want to cancel my subscription", "How do I close my account",
                         "Cancelling our plan"],
            "body": ("We've decided to cancel our subscription. What's the process and will we lose our "
                     "data right away?"),
            "policy": ("Cancelling stops future billing immediately but the account and its data remain "
                       "accessible in read-only mode for 30 days before deletion, giving time to export "
                       "anything needed."),
            "points": ["confirms billing stops immediately",
                       "explains the 30-day read-only grace period before deletion"],
            "reply": ("Hi {name}, cancelling stops billing right away, and your data stays accessible "
                      "read-only for 30 days so you have time to export anything you need. Best, Nimbus Cloud "
                      "Support"),
        },
        {
            "sub_intent": "pause_instead_of_cancel",
            "subjects": ["Can I pause instead of cancelling", "Temporary pause on our account",
                         "Not ready to cancel, but need a break"],
            "body": ("We don't need Nimbus Cloud for the next couple of months but don't want to fully "
                     "cancel and lose our setup. Is there a pause option?"),
            "policy": ("Accounts on Pro/Enterprise can be paused for up to 3 months at a reduced "
                       "data-retention-only rate (no feature access), fully preserving configuration; "
                       "reactivating at any point during the pause restores full access instantly with no "
                       "setup needed."),
            "points": ["explains the pause option and that it preserves configuration",
                       "explains reactivation restores full access instantly"],
            "reply": ("Hi {name}, you can pause for up to 3 months at a reduced retention-only rate — your "
                      "setup stays fully intact and reactivating restores everything instantly. Best, Nimbus "
                      "Cloud Support"),
        },
    ],

    "General Inquiry": [
        {
            "sub_intent": "data_export_ownership_question",
            "subjects": ["Who owns the data we put into Nimbus Cloud", "Data ownership question",
                         "Can we always export our own data"],
            "body": ("Quick question before we commit further: if we ever leave, do we fully own and can "
                     "export all our data?"),
            "policy": ("Customers retain full ownership of all data entered into Nimbus Cloud at all times; "
                       "full export (CSV and JSON) is available on-demand at any time, including during an "
                       "active subscription or the 30-day post-cancellation window, with no extra fee."),
            "points": ["confirms the customer retains full data ownership",
                       "confirms on-demand export is available anytime with no fee"],
            "reply": ("Hi {name}, you fully own your data at all times, and full CSV/JSON export is available "
                      "on-demand any time, no extra fee. Best, Nimbus Cloud Support"),
        },
        {
            "sub_intent": "compliance_certification_question",
            "subjects": ["Do you have SOC 2 certification", "Compliance documentation request",
                         "Need your security certifications for procurement"],
            "body": ("Our procurement team needs to know if Nimbus Cloud is SOC 2 certified before we can "
                     "move forward."),
            "policy": ("Nimbus Cloud holds a current SOC 2 Type II report, available under NDA via the "
                       "Trust Center at trust.nimbuscloud.com; support can send the NDA directly rather than "
                       "routing this to sales."),
            "points": ["confirms SOC 2 Type II status",
                       "explains it's available under NDA via the Trust Center, sent directly"],
            "reply": ("Hi {name}, yes — we hold a current SOC 2 Type II report, available under NDA via our "
                      "Trust Center. I can send the NDA over directly. Best, Nimbus Cloud Support"),
        },
    ],
    "Complaints": [
        {
            "sub_intent": "poor_support_experience",
            "subjects": ["Very unhappy with my last support interaction", "Bad experience with your team",
                         "Complaint about how my ticket was handled"],
            "body": ("My last support ticket was left unanswered for {days} days and when I finally got a "
                     "reply it didn't even address my question. This isn't the service I'm paying for."),
            "policy": ("Any complaint about response quality or delay is escalated to a team lead for direct "
                       "follow-up within 4 business hours, and the customer's original unresolved issue is "
                       "re-opened and prioritized as high, not treated as a separate ticket."),
            "points": ["confirms escalation to a team lead within 4 business hours",
                       "confirms the original issue is re-opened as high priority"],
            "reply": ("Hi {name}, I'm sorry about that experience — I'm escalating this to a team lead who'll "
                      "follow up within 4 business hours, and I'm re-opening your original issue as high "
                      "priority. Best, Nimbus Cloud Support"),
        },
        {
            "sub_intent": "product_not_as_advertised",
            "subjects": ["This feature doesn't work like your marketing said", "Misleading feature description",
                         "Product doesn't match what was advertised"],
            "body": ("The automation feature was advertised as working across all integrations, but it "
                     "clearly doesn't work with Slack. I feel misled."),
            "policy": ("When a customer reports a documented feature gap versus marketing claims, support "
                       "confirms the actual current scope in writing, files a documentation-accuracy ticket "
                       "with the marketing/docs team, and offers a partial account credit for the affected "
                       "billing cycle as goodwill, without needing manager approval."),
            "points": ["confirms the actual current feature scope in writing",
                       "offers a goodwill account credit without needing approval"],
            "reply": ("Hi {name}, you're right that it doesn't currently cover Slack — I've flagged this to "
                      "our docs team to fix the description, and I'd like to credit your account for this "
                      "cycle as an apology. Best, Nimbus Cloud Support"),
        },
    ],
}


def make_dataset():
    records = []
    counter = 100
    for category, sub_intents in CATEGORIES.items():
        for sub in sub_intents:
            for i in range(5):
                counter += 1
                cust_name = name()
                first = cust_name.split()[0]
                subject = sub["subjects"][i % len(sub["subjects"])]
                body = sub["body"].format(
                    n=random.choice([2, 3, 4]),
                    days=days_ago(),
                    amt=amount(),
                    ticket=ticket_num(),
                    reason=random.choice(["billing mix-up on our end", "double subscription by mistake",
                                           "budget got cut this quarter"]),
                )
                incoming_email = f"Subject: {subject}\n\n{body}\n\n- {first}"
                sent_reply = sub["reply"].format(name=first)
                records.append({
                    "id": f"TCK-{counter}",
                    "category": category,
                    "sub_intent": sub["sub_intent"],
                    "customer_name": cust_name,
                    "customer_type": random.choice(CUSTOMER_TYPES),
                    "sentiment": random.choice(SENTIMENTS),
                    "priority": random.choice(PRIORITIES),
                    "subject": subject,
                    "incoming_email": incoming_email,
                    "company_policy_context": sub["policy"],
                    "expected_points": sub["points"],
                    "sent_reply": sent_reply,
                })
    return records


def main():
    records = make_dataset()
    with open(OUT_PATH, "w") as f:
        json.dump(records, f, indent=2)
    print(f"Wrote {len(records)} examples to {OUT_PATH}")
    cats = {}
    for r in records:
        cats.setdefault(r["category"], set()).add(r["sub_intent"])
    for c, subs in cats.items():
        print(f"  {c}: {len(subs)} sub-intents")


if __name__ == "__main__":
    main()
