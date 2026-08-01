import csv
import json
import os
from collections import defaultdict
from datetime import datetime
try:
    import google.generativeai as genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False
DATASET_DIR = os.path.join(os.path.dirname(__file__), "..", "dataset")

def load_csv(filename):
    filepath = os.path.join(DATASET_DIR, filename)
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)

def build_user_profiles():
    print("Building User Importance Profiles...")
    
    try:
        users = load_csv("users.csv")
        group_members = load_csv("group_members.csv")
        user_business = load_csv("user_business_history.csv")
        message_history = load_csv("message_history.csv")
        message_events = load_csv("message_events.csv")
    except FileNotFoundError as e:
        print(f"Error loading datasets: {e}")
        return {}
    
    profiles = {}
    
    # 1. Base user info
    for u in users:
        uid = u["user_id"]
        profiles[uid] = {
            "do_not_disturb_window": u["do_not_disturb_window"],
            "messages_opened_30d": int(u["messages_opened_30d"] or 0),
            "messages_replied_30d": int(u["messages_replied_30d"] or 0),
            "muted_groups": set(),
            "active_businesses": set(),
            "top_senders": defaultdict(lambda: {"opened": 0, "replied": 0})
        }
        
    # 2. Muted groups
    for gm in group_members:
        if gm["group_muted_by_user"] == "1":
            uid = gm["user_id"]
            if uid in profiles:
                profiles[uid]["muted_groups"].add(gm["group_id"])
                
    # 3. Active businesses
    for ub in user_business:
        uid = ub["user_id"]
        bid = ub["business_id"]
        # Consider active if they have activity, opened messages, or replied recently, and haven't opted out of promotions
        opened = int(ub["messages_opened_30d"] or 0)
        replied = int(ub["messages_replied_30d"] or 0)
        activity = int(ub["activity_count_180d"] or 0)
        opted_out = bool(ub["promotions_opted_out_at"])
        
        if not opted_out and (opened > 0 or replied > 0 or activity > 0):
            if uid in profiles:
                profiles[uid]["active_businesses"].add(bid)
                
    # 4. Top senders from events
    # Map message_id -> sender_user_id
    msg_to_sender = {}
    for mh in message_history:
        if mh["sender_user_id"]:
            msg_to_sender[mh["message_id"]] = mh["sender_user_id"]
            
    for me in message_events:
        uid = me["user_id"]
        mid = me["message_id"]
        opened = int(me["message_opened"] or 0)
        replied = int(me["message_replied"] or 0)
        
        if mid in msg_to_sender and uid in profiles:
            sender = msg_to_sender[mid]
            profiles[uid]["top_senders"][sender]["opened"] += opened
            profiles[uid]["top_senders"][sender]["replied"] += replied
            
    # Clean up profiles (convert sets to lists, dicts to sorted lists of top senders)
    for uid, p in profiles.items():
        p["muted_groups"] = list(p["muted_groups"])
        p["active_businesses"] = list(p["active_businesses"])
        
        # Sort top senders by (replied * 2 + opened) descending
        senders = p["top_senders"]
        sorted_senders = sorted(
            senders.items(),
            key=lambda x: (x[1]["replied"] * 2 + x[1]["opened"]),
            reverse=True
        )
        # Keep top 10
        p["top_senders"] = [s[0] for s in sorted_senders[:10] if (s[1]["replied"] > 0 or s[1]["opened"] > 0)]

    print(f"Built profiles for {len(profiles)} users.")
    return profiles

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

def resolve_media(media_type, media_id):
    """
    Step 1: Media Resolution
    Given a media_type ('image' or 'voice') and media_id,
    resolve it to text using an LLM.
    """
    if not media_id:
        return ""
        
    if not GEMINI_API_KEY:
        # Mock mode if no key is present during local development
        if media_type == "image":
            return f"[MOCKED OCR EXTRACTED FROM IMAGE {media_id}: SALE 50% OFF CLICK HERE]"
        elif media_type == "voice":
            return f"[MOCKED AUDIO TRANSCRIPT FOR {media_id}: Hey, please call me back it's urgent.]"
        return ""

    # Real implementation placeholder (would use google.generativeai)
    return f"[REAL API CALL NOT YET IMPLEMENTED FOR {media_id}]"

def assemble_context(msg, profiles, message_history, business_accounts, user_business):
    """
    Step 2: Context Assembly
    Gathers all relevant context for a specific message.
    """
    uid = msg["user_id"]
    profile = profiles.get(uid, {})
    
    # Resolve media text
    media_text = resolve_media(msg["media_type"], msg["media_id"])
    full_text = msg["message_text"]
    if media_text:
        full_text = full_text + "\n" + media_text if full_text else media_text
        
    # Find historical evidence (similar past messages for this user)
    # The `or` logic correctly falls back to business_id if sender_user_id is empty
    evidence_ids = []
    sender = msg["sender_user_id"] or msg["group_id"] or msg["business_id"]
    if sender:
        # Scan history for this user + this sender
        # In a real app, we'd use semantic search or indexed lookups
        for mh in message_history:
            if mh["user_id"] == uid:
                mh_sender = mh["sender_user_id"] or mh["group_id"] or mh["business_id"]
                if mh_sender == sender:
                    evidence_ids.append(mh["message_id"])
                    if len(evidence_ids) >= 3:
                        break
                        
    business_context = None
    if msg["conversation_type"] == "business" and msg["business_id"]:
        bid = msg["business_id"]
        b_acc = business_accounts.get(bid, {})
        ub_hist = user_business.get((uid, bid), {})
        
        business_context = {
            "verified": b_acc.get("verified"),
            "account_age_days": b_acc.get("account_age_days"),
            "user_reports_30d": b_acc.get("user_reports_30d"),
            "promotions_opted_out_at": ub_hist.get("promotions_opted_out_at"),
            "activity_count_180d": ub_hist.get("activity_count_180d")
        }

    return {
        "message_id": msg["message_id"],
        "user_id": uid,
        "conversation_type": msg["conversation_type"],
        "sender_user_id": msg["sender_user_id"],
        "group_id": msg["group_id"],
        "business_id": msg["business_id"],
        "created_at": msg["created_at"],
        "profile": profile,
        "full_text": full_text,
        "forwarded_count": int(msg["forwarded_count"] or 0),
        "evidence_message_ids": evidence_ids if evidence_ids else ["none"],
        "business_context": business_context
    }

def apply_hard_filters(context):
    """
    Step 3: Rule-Based Hard Filters
    Returns a dictionary of forced actions or deterministic flags.
    """
    override = None
    flags = []
    
    msg_text = context["full_text"].lower()
    
    # 1. High-risk Business Rules
    if context["conversation_type"] == "business" and context["business_context"]:
        reports = int(context["business_context"].get("user_reports_30d") or 0)
        verified = context["business_context"].get("verified") == "1"
        
        if reports >= 5: # Threshold set to 5 for now
            flags.append("high_business_reports")
            override = {
                "action": "mute",
                "message_type": "spam",
                "reason": f"Business reported {reports} times recently.",
                "confidence": 0.92
            }
            
        has_suspicious_keywords = any(keyword in msg_text for keyword in ["urgent", "pay", "click", "password", "win", "offer"])
        if has_suspicious_keywords:
            if not verified:
                flags.append("unverified_suspicious_keywords")
                if not override:
                    override = {
                        "action": "mute",
                        "message_type": "spam",
                        "reason": "Unverified sender with suspicious keywords.",
                        "confidence": 0.91
                    }
            else:
                flags.append("suspicious_keywords_verified_sender")

    # 2. Viral/Spam Forwarding
    if context["forwarded_count"] >= 5:
        flags.append("highly_forwarded")
        
    # 3. Group @Mentions
    if context["conversation_type"] == "group":
        if f"@{context['user_id']}" in context["full_text"] or "@all" in msg_text:
            flags.append("user_mentioned")
            
    # 4. Quiet Hours Check
    dnd_window = context["profile"].get("do_not_disturb_window")
    if dnd_window and dnd_window != "":
        # Parse "22:00-07:00" and msg created_at "2026-07-30 22:19"
        try:
            msg_dt = datetime.strptime(context["created_at"], "%Y-%m-%d %H:%M")
            msg_time = msg_dt.time()
            
            start_str, end_str = dnd_window.split("-")
            start_time = datetime.strptime(start_str, "%H:%M").time()
            end_time = datetime.strptime(end_str, "%H:%M").time()
            
            # Handle overnight window
            is_quiet = False
            if start_time > end_time:
                if msg_time >= start_time or msg_time <= end_time:
                    is_quiet = True
            else:
                if start_time <= msg_time <= end_time:
                    is_quiet = True
                    
            if is_quiet:
                flags.append("within_quiet_hours")
        except ValueError:
            pass
            
    return {
        "hard_action_override": override,
        "flags": flags
    }

def generate_llm_prompt(context, message_history):
    # Fetch full text of evidence messages
    evidence_texts = []
    for eid in context["evidence_message_ids"]:
        if eid != "none":
            for mh in message_history:
                if mh["message_id"] == eid:
                    evidence_texts.append(f"ID: {eid} | Date: {mh['created_at']} | Text: {mh['message_text']}")
                    break
                    
    evidence_block = "\n".join(evidence_texts) if evidence_texts else "None"
    
    prompt = f"""You are an intelligent message routing assistant. Analyze the incoming message and the user's historical context to determine the best routing action.

[USER PROFILE]
Do Not Disturb: {context['profile'].get('do_not_disturb_window')}
Total Messages Opened (30d): {context['profile'].get('messages_opened_30d')}
Total Replies (30d): {context['profile'].get('messages_replied_30d')}
Top Senders: {', '.join(context['profile'].get('top_senders', []))}
Muted Groups: {', '.join(context['profile'].get('muted_groups', []))}
Active Businesses: {', '.join(context['profile'].get('active_businesses', []))}

[MESSAGE CONTEXT]
Conversation Type: {context['conversation_type']}
Forwarded Count: {context['forwarded_count']}
Hard Filter Flags: {', '.join(context['hard_filters']['flags']) if context['hard_filters']['flags'] else 'None'}
"""
    if context["business_context"]:
        prompt += f"""
[BUSINESS CONTEXT]
Verified: {context['business_context'].get('verified')}
Account Age (days): {context['business_context'].get('account_age_days')}
User Reports (30d): {context['business_context'].get('user_reports_30d')}
User 180d Activity: {context['business_context'].get('activity_count_180d')}
"""
    prompt += f"""
[HISTORICAL EVIDENCE]
The following past messages from this sender were found in the user's history:
{evidence_block}

[INCOMING MESSAGE]
{context['full_text']}

Based on the above, determine the action for this message.
Allowed actions: notify (push alert), digest (silent delivery), mute (hide/spam).
Allowed message_types: personal, group, transactional, promotional, spam.

Output valid JSON exactly in this format:
{{
  "action": "notify|digest|mute",
  "message_type": "personal|group|...",
  "reason": "Brief explanation",
  "confidence": 0.0-1.0,
  "evidence_message_ids": "message_id_1;message_id_2" # Must be exactly from HISTORICAL EVIDENCE above, or "none".
}}
"""
    return prompt

def call_llm(context, message_history):
    prompt = generate_llm_prompt(context, message_history)
    
    if not GEMINI_API_KEY or not GENAI_AVAILABLE:
        # Mock LLM Response for local development
        return {
            "action": "digest",
            "message_type": "transactional",
            "reason": "[MOCKED LLM RESPONSE] Context assembled correctly.",
            "confidence": 0.85,
            "evidence_message_ids": ";".join(context["evidence_message_ids"]) if context["evidence_message_ids"] != ["none"] else "none"
        }
        
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        model = genai.GenerativeModel('gemini-1.5-flash', generation_config={"response_mime_type": "application/json"})
        response = model.generate_content(prompt)
        return json.loads(response.text)
    except Exception as e:
        print(f"LLM Error: {e}")
        return {
            "action": "digest",
            "message_type": "unknown",
            "reason": "LLM Fallback due to error.",
            "confidence": 0.5,
            "evidence_message_ids": "none"
        }

def process_messages():
    profiles = build_user_profiles()
    message_history = load_csv("message_history.csv")
    messages = load_csv("messages.csv")
    
    business_accounts = {b["business_id"]: b for b in load_csv("business_accounts.csv")}
    user_business_raw = load_csv("user_business_history.csv")
    user_business = {(ub["user_id"], ub["business_id"]): ub for ub in user_business_raw}
    
    print(f"Processing {len(messages)} messages...")
    
    for idx, msg in enumerate(messages):
        # Step 1 & 2: Resolve media and assemble context
        context = assemble_context(msg, profiles, message_history, business_accounts, user_business)
        
        # Step 3: Apply Rule-Based Hard Filters
        hard_filters = apply_hard_filters(context)
        context["hard_filters"] = hard_filters
        
        # Check if we should short-circuit
        if hard_filters["hard_action_override"]:
            override = hard_filters["hard_action_override"]
            final_row = {
                "message_id": msg["message_id"],
                "action": override["action"],
                "message_type": override["message_type"],
                "reason": override["reason"],
                "confidence": override["confidence"],
                "evidence_message_ids": ";".join(context["evidence_message_ids"])
            }
            # print(f"\n[SHORT-CIRCUIT] Sample Forced Mute for {msg['message_id']}:")
            # print(json.dumps(final_row, indent=2))
            continue
            
        # Step 4: LLM Reasoning Call
        llm_decision = call_llm(context, message_history)
        
        final_row = {
            "message_id": msg["message_id"],
            "action": llm_decision.get("action", "digest"),
            "message_type": llm_decision.get("message_type", "unknown"),
            "reason": llm_decision.get("reason", ""),
            "confidence": llm_decision.get("confidence", 0.5),
            "evidence_message_ids": llm_decision.get("evidence_message_ids", "none")
        }
        
        if idx == 0:
            print(f"\n[LLM PATH] Generated Prompt for {msg['message_id']}:")
            print("-" * 40)
            print(generate_llm_prompt(context, message_history))
            print("-" * 40)
            print("\n[MOCKED] LLM DECISION:")
            print(json.dumps(final_row, indent=2))
            break

if __name__ == "__main__":
    process_messages()
