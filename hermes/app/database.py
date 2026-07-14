"""SQLAlchemy models and session helpers for sync state."""

from contextlib import contextmanager
from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Integer, String, create_engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from app.config import settings

Base = declarative_base()


def _utcnow() -> datetime:
    """Timezone-aware now() for column defaults."""
    return datetime.now(timezone.utc)


class ProcessedPaper(Base):
    """A paper that has been ingested into the vector store."""
    __tablename__ = "processed_papers"

    id = Column(String, primary_key=True)  # Zotero item key
    version = Column(Integer, nullable=False, default=0)  # Zotero item version
    title = Column(String, nullable=True)
    pdf_path = Column(String, nullable=True)
    processed_at = Column(DateTime(timezone=True), default=_utcnow)


class SyncState(Base):
    """Key-value store for sync bookkeeping (e.g. last Zotero library version)."""

    __tablename__ = "sync_state"

    key = Column(String, primary_key=True)
    value = Column(String, nullable=False)


_connect_args = (
    {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
)
engine = create_engine(settings.database_url, connect_args=_connect_args)
SessionLocal = sessionmaker(bind=engine)


def init_db() -> None:
    """Create tables if they don't exist."""
    Base.metadata.create_all(engine)


@contextmanager
def session_scope():
    """Session context manager that commits, or rolls back on error."""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def get_sync_value(db: Session, key: str, default: str | None = None) -> str | None:
    """Read a sync-state value, or the default if the key is absent."""
    row = db.get(SyncState, key)
    return row.value if row else default


def set_sync_value(db: Session, key: str, value: str) -> None:
    """Insert or update a sync-state key/value pair."""
    row = db.get(SyncState, key)
    if row:
        row.value = value
    else:
        db.add(SyncState(key=key, value=value))
