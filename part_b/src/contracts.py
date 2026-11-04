"""Contracts reject incomplete documents and malformed model replies."""
from typing import Literal  # Literal restricts labels to known values.
from pydantic import BaseModel, ConfigDict, Field, HttpUrl  # Validate every external field.
class Document(BaseModel):  # Group the related settings and behaviour.
    model_config = ConfigDict(extra='forbid', strict=True)  # Reject unexpected fields.
    doc_id: str = Field(pattern=r'^energy_\d{3}$')  # IDs are assigned in sources.json.
    title: str = Field(min_length=1)  # Titles come from the source list.
    source_url: HttpUrl  # Validate the publisher URL.
    page: int = Field(ge=1)  # Preserve PDF page numbers.
    text: str = Field(min_length=1)  # Empty pages cannot become evidence.
    jurisdiction: Literal['ACT', 'Australia']  # This label comes from code.
class Metadata(BaseModel):  # Group the related settings and behaviour.
    model_config = ConfigDict(extra='forbid', strict=True)  # Apply the same schema to all prompts.
    topic: Literal['heating_cooling', 'hot_water', 'appliances', 'statistics', 'other']  # Main evaluation label.
    terms: list[str] = Field(max_length=5)  # Each term must also occur in the passage.
    evidence: str = Field(min_length=12, max_length=350)  # Require a useful exact quote.
class Route(BaseModel):  # Group the related settings and behaviour.
    model_config = ConfigDict(extra='forbid', strict=True)  # Check the model's routing decision.
    action: Literal['search', 'general', 'chat', 'clarify']  # The model chooses whether to retrieve.
    query: str  # A self-contained query can resolve follow-ups.
    reply: str  # Direct replies are used for chat, general or clarification.
class Citation(BaseModel):  # Group the related settings and behaviour.
    model_config = ConfigDict(extra='forbid', strict=True)  # Bind each quote to one source.
    chunk_id: str  # Must identify a retrieved chunk.
    quote: str = Field(min_length=12)  # Short empty quotes cannot pass.
class Answer(BaseModel):  # Group the related settings and behaviour.
    model_config = ConfigDict(extra='forbid', strict=True)  # Reject invented fields.
    status: Literal['answered', 'insufficient_evidence', 'needs_clarification']  # Report the app's answer state.
    answer: str = Field(min_length=1)  # Display the response text.
    citations: list[Citation] = Field(max_length=4)  # Keep evidence linked to its source.
