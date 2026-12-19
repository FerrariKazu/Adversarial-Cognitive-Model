"""Conversation layer: RHAN presents what it already knows (WP02)."""
from .facts import Facts, build_facts
from .checker import CheckResult, check_reply
from .models import ChatModel, ScriptedChatModel, HFChatAdapter, LlamaCppChatAdapter, CHAT_MODELS
from .session import ConversationSession, Turn

__all__ = ["Facts", "build_facts", "CheckResult", "check_reply", "ChatModel",
           "ScriptedChatModel", "HFChatAdapter", "LlamaCppChatAdapter", "CHAT_MODELS",
           "ConversationSession", "Turn"]