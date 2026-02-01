"""
Repository Pattern for Database Operations
"""
from typing import List, Optional, Dict, Any
from sqlalchemy.orm import Session
from sqlalchemy import func

from src.database.models import Produit, Rayon, ExtractionTask


class RayonRepository:
	"""Repository for Rayon operations"""

	def __init__(self, db: Session):
		self.db = db

	def get_by_id(self, rayon_id: int) -> Optional[Rayon]:
		return self.db.query(Rayon).filter(Rayon.id == rayon_id).first()

	def get_by_name(self, nom: str) -> Optional[Rayon]:
		return self.db.query(Rayon).filter(func.lower(Rayon.nom) == func.lower(nom)).first()

	def get_all(self, skip: int = 0, limit: int = 100) -> List[Rayon]:
		return self.db.query(Rayon).offset(skip).limit(limit).all()

	def create(self, nom: str, description: Optional[str] = None) -> Rayon:
		rayon = Rayon(nom=nom, description=description)
		self.db.add(rayon)
		self.db.commit()
		self.db.refresh(rayon)
		return rayon

	def get_or_create(self, nom: str, description: Optional[str] = None) -> Rayon:
		rayon = self.get_by_name(nom)
		if rayon:
			return rayon
		return self.create(nom, description)


class ProduitRepository:
	"""Repository for Produit operations"""

	def __init__(self, db: Session):
		self.db = db

	def get_by_id(self, produit_id: int) -> Optional[Produit]:
		return self.db.query(Produit).filter(Produit.id == produit_id).first()

	def get_all(
		self,
		skip: int = 0,
		limit: int = 100,
		rayon_id: Optional[int] = None,
		validation_status: Optional[str] = None
	) -> List[Produit]:
		query = self.db.query(Produit)
		
		if rayon_id:
			query = query.filter(Produit.rayon_id == rayon_id)
		if validation_status:
			query = query.filter(Produit.validation_status == validation_status)
		
		return query.offset(skip).limit(limit).all()

	def create(self, produit_data: Dict[str, Any]) -> Produit:
		produit = Produit(**produit_data)
		self.db.add(produit)
		self.db.commit()
		self.db.refresh(produit)
		return produit

	def update(self, produit_id: int, update_data: Dict[str, Any]) -> Optional[Produit]:
		produit = self.get_by_id(produit_id)
		if not produit:
			return None
		
		for key, value in update_data.items():
			if hasattr(produit, key):
				setattr(produit, key, value)
		
		self.db.commit()
		self.db.refresh(produit)
		return produit

	def delete(self, produit_id: int) -> bool:
		produit = self.get_by_id(produit_id)
		if not produit:
			return False
		
		self.db.delete(produit)
		self.db.commit()
		return True

	def get_by_name(self, nom_produit: str) -> List[Produit]:
		return self.db.query(Produit).filter(
			Produit.nom_produit.ilike(f"%{nom_produit}%")
		).all()

	def bulk_create(self, produits_data: List[Dict[str, Any]]) -> List[Produit]:
		"""Create multiple products efficiently"""
		produits = [Produit(**data) for data in produits_data]
		self.db.bulk_save_objects(produits)
		self.db.commit()
		return produits


class ExtractionTaskRepository:
	"""Repository for ExtractionTask operations"""

	def __init__(self, db: Session):
		self.db = db

	def get_by_task_id(self, task_id: str) -> Optional[ExtractionTask]:
		return self.db.query(ExtractionTask).filter(ExtractionTask.task_id == task_id).first()

	def create(self, task_id: str, filename: str) -> ExtractionTask:
		task = ExtractionTask(task_id=task_id, filename=filename)
		self.db.add(task)
		self.db.commit()
		self.db.refresh(task)
		return task

	def update_status(
		self,
		task_id: str,
		status: str,
		progress: Optional[int] = None,
		error_message: Optional[str] = None,
		result_summary: Optional[str] = None
	) -> Optional[ExtractionTask]:
		task = self.get_by_task_id(task_id)
		if not task:
			return None
		
		task.status = status
		if progress is not None:
			task.progress = progress
		if error_message:
			task.error_message = error_message
		if result_summary:
			task.result_summary = result_summary
		
		self.db.commit()
		self.db.refresh(task)
		return task

	def get_pending_tasks(self) -> List[ExtractionTask]:
		return self.db.query(ExtractionTask).filter(
			ExtractionTask.status.in_(['pending', 'processing'])
		).all()
