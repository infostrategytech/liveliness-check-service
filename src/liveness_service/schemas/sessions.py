from pydantic import AwareDatetime, BaseModel, Field


class SessionRegistration(BaseModel):
    kyc_session_id: str = Field(min_length=1, max_length=128)
    liveness_session_id: str = Field(min_length=1, max_length=128)
    token_jti: str = Field(min_length=1, max_length=128)
    expires_at: AwareDatetime
