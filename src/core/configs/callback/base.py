from pydantic import BaseModel, ConfigDict


class CallbackConfig(BaseModel):
    """Common configuration shared by callbacks."""

    model_config = ConfigDict(extra="forbid")

    name: str
