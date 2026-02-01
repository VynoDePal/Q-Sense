"""
Database Models
SQLAlchemy ORM models for Q-Sense
"""
from datetime import datetime
from typing import Optional, List

from sqlalchemy import (
		create_engine, Column, Integer, String, Float, 
		DateTime, ForeignKey, Text, Index
)
from sqlalchemy.orm import declarative_base, sessionmaker, relationship, Session
from sqlalchemy.pool import StaticPool

from src.config import DATABASE_URL

Base = declarative_base()


class Rayon(Base):
	"""Category/department for products"""
	__tablename__ = 'rayons'

	id = Column(Integer, primary_key=True)
	nom = Column(String(100), nullable=False, unique=True)
	description = Column(Text)
	created_at = Column(DateTime, default=datetime.utcnow)
	updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

	# Relationships
	produits = relationship("Produit", back_populates="rayon")

	__table_args__ = (
		Index('idx_rayon_nom', 'nom'),
	)

	def __repr__(self):
		return f"<Rayon(id={self.id}, nom='{self.nom}')>"


class Produit(Base):
	"""Product model with all extracted fields"""
	__tablename__ = 'produits'

	id = Column(Integer, primary_key=True)
	nom_produit = Column(String(200), nullable=False)
	description = Column(Text)
	prix_vente = Column(Float, nullable=False)
	prix_achat = Column(Float, nullable=False)
	marge = Column(Float)  # Can be calculated or extracted
	stock_minimum = Column(Integer, default=0)
	
	# Foreign key to rayon
	rayon_id = Column(Integer, ForeignKey('rayons.id'), nullable=True)
	
	# Metadata
	created_at = Column(DateTime, default=datetime.utcnow)
	updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
	source_file = Column(String(255))  # Original Excel file name
	extracted_at = Column(DateTime)  # When extracted from Excel
	validation_status = Column(String(20), default='pending')  # pending, validated, rejected

	# Relationships
	rayon = relationship("Rayon", back_populates="produits")

	__table_args__ = (
		Index('idx_produit_nom', 'nom_produit'),
		Index('idx_produit_rayon', 'rayon_id'),
		Index('idx_validation_status', 'validation_status'),
	)

	def __repr__(self):
		return f"<Produit(id={self.id}, nom='{self.nom_produit}', prix_vente={self.prix_vente})>"

	@property
	def marge_calculee(self) -> Optional[float]:
		"""Calculate margin if not provided"""
		if self.marge is not None:
			return self.marge
		if self.prix_vente and self.prix_achat:
			return self.prix_vente - self.prix_achat
		return None

	@property
	def pourcentage_marge(self) -> Optional[float]:
		"""Calculate margin percentage"""
		if self.prix_achat and self.prix_achat > 0:
			marge = self.marge_calculee
			if marge is not None:
				return (marge / self.prix_achat) * 100
		return None


class ExtractionTask(Base):
	"""Track extraction tasks from uploaded files"""
	__tablename__ = 'extraction_tasks'

	id = Column(Integer, primary_key=True)
	task_id = Column(String(50), unique=True, nullable=False, index=True)
	filename = Column(String(255), nullable=False)
	status = Column(String(20), default='pending')  # pending, processing, completed, failed
	progress = Column(Integer, default=0)  # 0-100
	error_message = Column(Text)
	result_summary = Column(Text)
	created_at = Column(DateTime, default=datetime.utcnow)
	completed_at = Column(DateTime)

	__table_args__ = (
		Index('idx_task_status', 'status'),
	)

	def __repr__(self):
		return f"<ExtractionTask(task_id='{self.task_id}', status='{self.status}')>"


# Database engine and session setup
def get_engine():
	"""Create database engine with proper configuration"""
	if DATABASE_URL.startswith('sqlite'):
		# SQLite specific configuration for thread safety
		return create_engine(
				DATABASE_URL,
				connect_args={"check_same_thread": False},
				poolclass=StaticPool,
		)
	return create_engine(DATABASE_URL)


def get_session_factory():
	"""Get session factory bound to engine"""
	engine = get_engine()
	return sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Session:
	"""Get database session (for dependency injection)"""
	SessionLocal = get_session_factory()
	db = SessionLocal()
	try:
		yield db
	finally:
		db.close()


def init_database():
	"""Initialize database tables"""
	engine = get_engine()
	Base.metadata.create_all(bind=engine)
