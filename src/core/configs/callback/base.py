from pydantic import BaseModel, Field
from typing import Literal

class CallbackConfig(BaseModel):
    """Common configuration shared by callbacks."""

    name: str
