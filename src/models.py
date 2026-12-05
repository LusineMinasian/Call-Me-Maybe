"""Pydantic models of the input and the output data."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ParameterType(BaseModel):
    """Type of a parameter or of a return value, such as number."""

    type: str


class FunctionDefinition(BaseModel):
    """A function the model may call, as described in the input file."""

    name: str = Field(min_length=1)
    description: str
    parameters: dict[str, ParameterType]
    returns: ParameterType


class PromptItem(BaseModel):
    """One natural-language request from the prompts file."""

    prompt: str


class FunctionCall(BaseModel):
    """One result: the prompt, the chosen function and its arguments.

    Extra fields are forbidden, so the output has exactly three keys.
    """

    model_config = ConfigDict(extra="forbid")

    prompt: str
    name: str
    parameters: dict[str, Any]
