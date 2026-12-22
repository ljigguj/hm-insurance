from uuid import UUID, uuid4

from sqlalchemy import BigInteger, ForeignKey, String
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.common.models import Base, UpdateAtMixin


class UserProfile(Base, UpdateAtMixin):
    __tablename__ = "user_profiles"

    user_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    subject: Mapped[str] = mapped_column(String(12), primary_key=True)
    fields: Mapped[dict] = mapped_column(JSONB)
    revision: Mapped[UUID] = mapped_column(default=uuid4)
