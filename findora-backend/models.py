from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, DateTime
from database import Base


class DetectedObject(Base):
    __tablename__ = "detected_objects"

    id = Column(Integer, primary_key=True, index=True)
    object_name = Column(String, index=True)        # "keys" or "wallet"
    image_path = Column(String)                     # e.g. uploads/abc.jpg
    confidence = Column(Float, nullable=True)       # YOLO confidence (optional)
    timestamp = Column(DateTime, default=datetime.now, index=True)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(64), unique=True, index=True, nullable=False)
    salt = Column(String(32), nullable=False)
    password_hash = Column(String(128), nullable=False)
    created_at = Column(DateTime, default=datetime.now)
