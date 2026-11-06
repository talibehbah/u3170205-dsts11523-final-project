"""Contracts reject incomplete documents and malformed model replies."""
from typing import Annotated, Literal  # Annotated documents item constraints; Literal restricts labels.
from pydantic import BaseModel, ConfigDict, Field, HttpUrl  # Validate every external field.
class Document(BaseModel):  # Represent one cleaned source page.
    model_config = ConfigDict(extra='forbid', strict=True)  # Reject unexpected fields.
    doc_id: str = Field(pattern=r'^energy_\d{3}$')  # IDs are assigned in sources.json.
    title: str = Field(min_length=1)  # Titles come from the source list.
    source_url: HttpUrl  # Validate the publisher URL.
    page: int = Field(ge=1)  # Preserve PDF page numbers.
    text: str = Field(min_length=1)  # Empty pages cannot become evidence.
    jurisdiction: Literal['ACT', 'Australia']  # This label comes from code.
class Metadata(BaseModel):  # Define the metadata response contract.
    model_config = ConfigDict(extra='forbid', strict=True)  # Apply the same schema to all prompts.
    topic: Literal['heating_cooling', 'hot_water', 'appliances', 'statistics', 'other'] = Field(description='The main subject of the passage.')  # Main evaluation label.
    terms: list[Annotated[str, Field(min_length=1)]] = Field(max_length=5, description='Exact phrases from the passage; an empty list is allowed, but empty strings are not.')  # Each non-empty term must also occur in the passage.
    evidence: str = Field(min_length=12, max_length=350, description='One exact quote copied from the supplied passage.')  # Require a useful exact quote.
class Route(BaseModel):  # Define the app routing response.
    model_config = ConfigDict(extra='forbid', strict=True)  # Check the model's routing decision.
    action: Literal['search', 'general', 'chat', 'clarify']  # The model chooses whether to retrieve.
    query: str = Field(max_length=300, description='A short self-contained search query; do not repeat passages or add synonyms.')  # Keep search routing compact.
    reply: str = Field(max_length=500, description='A short direct reply; leave this empty for search.')  # Keep direct routing compact.
class Citation(BaseModel):  # Bind a quote to a retrieved chunk.
    model_config = ConfigDict(extra='forbid', strict=True)  # Bind each quote to one source.
    chunk_id: str  # Must identify a retrieved chunk.
    quote: str = Field(min_length=12)  # Short empty quotes cannot pass.
class Answer(BaseModel):  # Define the checked answer response.
    model_config = ConfigDict(extra='forbid', strict=True)  # Reject invented fields.
    status: Literal['answered', 'insufficient_evidence', 'needs_clarification']  # Report the app's answer state.
    answer: str = Field(min_length=1)  # Display the response text.
    citations: list[Citation] = Field(max_length=4)  # Keep evidence linked to its source.
