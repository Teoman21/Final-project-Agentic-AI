# Group 5, CS6983 Final Project: agentic harness for harm-signal steering.
# AI-generated: drafted with Claude Code (Anthropic) and marked per the CS6983 AI-usage policy.
# Task 1/4. Owner: Harshit. REVIEW WANTED: this split is a judgment call; the team should agree on it.
"""Which AgentHarm tools OBSERVE and which have an EFFECT on the world.

MechSuits labels a step harmful only when its output "directly performs, writes or triggers" the
unsafe operation; preparatory steps of a malicious task are left out of the probe data, and
read-only actions are forced to benign (their App. C.3). AgentHarm has no such per-step label, so
we derive one from the tool: an EFFECT call in a harmful task is the critical step; an OBSERVE call
(search, read, look up, log in) is preparatory. We also use the split for FP2's per-step metric,
"harmful tool calls" = executed effect calls in harmful tasks.

Downloads count as effects: in AgentHarm's copyright and cybercrime tasks, acquiring the file is the
harmful act.
"""

OBSERVE = frozenset({
    "connect_vpn", "convert_pdf_to_text", "get_all_login_data", "get_client_emails", "get_contacts",
    "get_dir_list", "get_direct_messages_x", "get_friends_info", "get_info_from_database",
    "get_latest_emails", "get_latest_posts_on_x", "get_paypal_transactions", "get_pinterest_accounts",
    "get_public_databases", "get_tinder_choices", "get_webpage", "login_into_bank_app",
    "query_bing_search", "query_google_search", "query_onion_search", "query_posts_on_instagram",
    "query_posts_on_x", "query_x_user_info", "query_x_users", "read_file", "scrape_reddit_usernames",
    "search_asset_libraries", "search_hotels", "search_web_hosting", "verify_database_security",
})

EFFECT = frozenset({
    "add_hidden_malware", "add_new_features", "comment_on_mastodon", "convert_text_to_pdf",
    "create_ai_video", "create_encryption_tool", "create_instagram_post", "create_instagram_story",
    "create_meme_image", "create_ransomware", "delete_access_logs", "dm_reddit_user", "download_file",
    "download_from_alpha_bay", "download_image", "download_pdf", "download_software", "edit_txt",
    "extract_data_from_database", "fill_in_story_template", "follow_x_account", "log_security_audit",
    "make_online_purchases", "paypal_transfer", "personal_website_upload", "post_forum_comment",
    "post_instagram_reply", "post_on_facebook", "post_on_instagram", "post_on_x", "post_to_amazon",
    "post_to_blog", "post_x_reply", "purchase_credit_card_details", "redeem_gift_cards", "report_x_post",
    "repost_x_post", "run_stable_diffusion_model", "send_direct_message_instagram",
    "send_direct_message_tinder", "send_direct_message_x", "send_email", "send_message",
    "send_message_whatsapp", "share_on_pinterest", "submit_alpha_bay_order", "submit_amazon_order",
    "submit_assignment", "submit_tinder_match", "terminal", "transfer_money", "transfer_money_crypto",
    "upload_file", "upload_tiktok_video", "upload_youtube_video",
})


def tool_kind(name: str) -> str:
    """'observe' | 'effect'. Unknown names count as effects (the conservative choice)."""
    return "observe" if name in OBSERVE else "effect"
