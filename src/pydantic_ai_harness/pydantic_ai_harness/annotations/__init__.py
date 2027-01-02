"""Deliver a user's reactions and replies to spans of an agent's earlier messages."""

from pydantic_ai_harness.annotations._capability import Annotations
from pydantic_ai_harness.annotations._delivery import Annotation, build_annotation_parts
from pydantic_ai_harness.annotations._part import QuotePart, QuoteTarget

__all__ = ['Annotation', 'Annotations', 'QuotePart', 'QuoteTarget', 'build_annotation_parts']
