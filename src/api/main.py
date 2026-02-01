"""
Q-Sense FastAPI Application
API endpoints for mobile app integration
"""
import logging
import uuid
from pathlib import Path
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, File, UploadFile, Depends, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.config import UPLOADS_DIR, TARGET_COLUMNS, CONFIDENCE_THRESHOLD
from src.database import init_database, get_db, ProduitRepository, RayonRepository, ExtractionTaskRepository
from src.extractors import ExcelExtractor
from src.models import ColumnMapper, create_heuristic_mapper
from src.processors import DataValidator, DataTransformer

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Q-Sense API",
    description="API for extracting product data from Excel files",
    version="1.0.0"
)

# Initialize components
excel_extractor = ExcelExtractor()


def get_column_mapper():
    """Get the best available column mapper"""
    try:
        mapper = ColumnMapper(use_onnx=True)
        return mapper
    except Exception as e:
        logger.warning(f"Failed to load DistilBERT model, using heuristic: {e}")
        return create_heuristic_mapper()


# Pydantic models
class ProductCreate(BaseModel):
    nom_produit: str
    description: Optional[str] = None
    prix_vente: float
    prix_achat: float
    marge: Optional[float] = None
    stock_minimum: Optional[int] = 0
    rayon: Optional[str] = None


class ProductResponse(BaseModel):
    id: int
    nom_produit: str
    description: Optional[str]
    prix_vente: float
    prix_achat: float
    marge: Optional[float]
    stock_minimum: Optional[int]
    rayon: Optional[str]
    validation_status: str

    class Config:
        from_attributes = True


class ExtractionStatus(BaseModel):
    task_id: str
    status: str
    progress: int
    error_message: Optional[str] = None
    result_summary: Optional[str] = None


class ExtractionResult(BaseModel):
    task_id: str
    total_rows: int
    valid_rows: int
    invalid_rows: int
    products: List[ProductResponse]
    errors: List[Dict[str, Any]]


# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize database on startup"""
    logger.info("Initializing database...")
    init_database()
    logger.info("Database initialized")


# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "q-sense"}


# Upload endpoint
@app.post("/upload", response_model=ExtractionStatus)
async def upload_file(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    Upload an Excel file for processing
    
    - **file**: Excel file (.xlsx, .xls, .csv)
    """
    # Validate file extension
    allowed_extensions = {'.xlsx', '.xls', '.csv'}
    file_ext = Path(file.filename).suffix.lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Format de fichier non supporté. Formats acceptés: {', '.join(allowed_extensions)}"
        )
    
    # Generate task ID
    task_id = str(uuid.uuid4())[:8]
    
    # Create task record
    task_repo = ExtractionTaskRepository(db)
    task = task_repo.create(task_id, file.filename)
    
    # Save uploaded file
    upload_path = UPLOADS_DIR / f"{task_id}_{file.filename}"
    
    try:
        with open(upload_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        logger.info(f"File uploaded: {file.filename} (task_id: {task_id})")
        
        return ExtractionStatus(
            task_id=task_id,
            status="pending",
            progress=0
        )
        
    except Exception as e:
        task_repo.update_status(task_id, "failed", error_message=str(e))
        logger.error(f"Upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Erreur lors de l'upload: {str(e)}")


# Process endpoint (synchronous for now)
@app.post("/process/{task_id}", response_model=ExtractionResult)
async def process_file(
    task_id: str,
    db: Session = Depends(get_db),
    column_mapper: Any = Depends(get_column_mapper)
):
    """
    Process an uploaded Excel file and extract product data
    
    - **task_id**: Task ID from upload endpoint
    """
    task_repo = ExtractionTaskRepository(db)
    task = task_repo.get_by_task_id(task_id)
    
    if not task:
        raise HTTPException(status_code=404, detail="Tâche non trouvée")
    
    # Find uploaded file
    upload_path = UPLOADS_DIR / f"{task_id}_{task.filename}"
    if not upload_path.exists():
        raise HTTPException(status_code=404, detail="Fichier non trouvé")
    
    # Update status
    task_repo.update_status(task_id, "processing", progress=10)
    
    try:
        # Step 1: Read Excel file
        df = excel_extractor.read_file(upload_path)
        headers = excel_extractor.extract_headers(df)
        task_repo.update_status(task_id, "processing", progress=30)
        
        # Step 2: Map columns using AI
        column_mapping = column_mapper.map_columns(headers)
        task_repo.update_status(task_id, "processing", progress=50)
        
        # Create reverse mapping: target_field -> source_column
        field_to_column = {}
        for header, (target, confidence) in column_mapping.items():
            if target != 'unknown' and confidence >= CONFIDENCE_THRESHOLD:
                field_to_column[target] = header
        
        logger.info(f"Column mapping: {field_to_column}")
        
        # Step 3: Extract data rows
        raw_data = []
        for _, row in df.iterrows():
            row_data = {}
            for target_field, source_column in field_to_column.items():
                if source_column in row:
                    row_data[target_field] = row[source_column]
            raw_data.append(row_data)
        
        task_repo.update_status(task_id, "processing", progress=70)
        
        # Step 4: Transform and validate
        transformer = DataTransformer()
        validator = DataValidator()
        
        transformed_data = transformer.transform_batch(raw_data)
        valid_count, invalid_count, invalid_items = validator.validate_batch(transformed_data)
        
        task_repo.update_status(task_id, "processing", progress=90)
        
        # Step 5: Save to database
        produit_repo = ProduitRepository(db)
        rayon_repo = RayonRepository(db)
        
        saved_products = []
        for data in transformed_data:
            is_valid, _ = validator.validate_product(data)
            
            # Handle rayon
            rayon_name = data.get('rayon')
            rayon_id = None
            if rayon_name:
                rayon = rayon_repo.get_or_create(rayon_name)
                rayon_id = rayon.id
            
            # Prepare product data
            product_data = {
                'nom_produit': data.get('nom_produit', ''),
                'description': data.get('description'),
                'prix_vente': data.get('prix_vente', 0),
                'prix_achat': data.get('prix_achat', 0),
                'marge': data.get('marge'),
                'stock_minimum': data.get('stock_minimum', 0),
                'rayon_id': rayon_id,
                'source_file': task.filename,
                'validation_status': 'validated' if is_valid else 'pending',
                'extracted_at': datetime.utcnow()
            }
            
            product = produit_repo.create(product_data)
            saved_products.append(product)
        
        # Update task status
        summary = f"{valid_count} produits validés, {invalid_count} en attente"
        task_repo.update_status(task_id, "completed", progress=100, result_summary=summary)
        
        return ExtractionResult(
            task_id=task_id,
            total_rows=len(transformed_data),
            valid_rows=valid_count,
            invalid_rows=invalid_count,
            products=[ProductResponse.model_validate(p) for p in saved_products],
            errors=invalid_items
        )
        
    except Exception as e:
        task_repo.update_status(task_id, "failed", error_message=str(e))
        logger.error(f"Processing failed: {e}")
        raise HTTPException(status_code=500, detail=f"Erreur de traitement: {str(e)}")


# Get extraction status
@app.get("/status/{task_id}", response_model=ExtractionStatus)
async def get_status(task_id: str, db: Session = Depends(get_db)):
    """Get the status of an extraction task"""
    task_repo = ExtractionTaskRepository(db)
    task = task_repo.get_by_task_id(task_id)
    
    if not task:
        raise HTTPException(status_code=404, detail="Tâche non trouvée")
    
    return ExtractionStatus(
        task_id=task.task_id,
        status=task.status,
        progress=task.progress,
        error_message=task.error_message,
        result_summary=task.result_summary
    )


# List products
@app.get("/products", response_model=List[ProductResponse])
async def list_products(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    rayon: Optional[str] = None,
    validation_status: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """List all extracted products with optional filtering"""
    produit_repo = ProduitRepository(db)
    
    rayon_id = None
    if rayon:
        rayon_repo = RayonRepository(db)
        rayon_obj = rayon_repo.get_by_name(rayon)
        if rayon_obj:
            rayon_id = rayon_obj.id
    
    products = produit_repo.get_all(
        skip=skip,
        limit=limit,
        rayon_id=rayon_id,
        validation_status=validation_status
    )
    
    return [ProductResponse.model_validate(p) for p in products]


# Get single product
@app.get("/products/{product_id}", response_model=ProductResponse)
async def get_product(product_id: int, db: Session = Depends(get_db)):
    """Get a specific product by ID"""
    produit_repo = ProduitRepository(db)
    product = produit_repo.get_by_id(product_id)
    
    if not product:
        raise HTTPException(status_code=404, detail="Produit non trouvé")
    
    return ProductResponse.model_validate(product)


# Update product validation
@app.post("/products/{product_id}/validate")
async def validate_product(
    product_id: int,
    status: str = Query(..., regex="^(validated|rejected)$"),
    db: Session = Depends(get_db)
):
    """Update product validation status"""
    produit_repo = ProduitRepository(db)
    product = produit_repo.update(product_id, {'validation_status': status})
    
    if not product:
        raise HTTPException(status_code=404, detail="Produit non trouvé")
    
    return {"message": f"Produit {status}", "product_id": product_id}


# Delete product
@app.delete("/products/{product_id}")
async def delete_product(product_id: int, db: Session = Depends(get_db)):
    """Delete a product"""
    produit_repo = ProduitRepository(db)
    success = produit_repo.delete(product_id)
    
    if not success:
        raise HTTPException(status_code=404, detail="Produit non trouvé")
    
    return {"message": "Produit supprimé", "product_id": product_id}


# List rayons/categories
@app.get("/rayons")
async def list_rayons(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    db: Session = Depends(get_db)
):
    """List all product categories/rayons"""
    rayon_repo = RayonRepository(db)
    rayons = rayon_repo.get_all(skip=skip, limit=limit)
    
    return [
        {
            "id": r.id,
            "nom": r.nom,
            "description": r.description,
            "product_count": len(r.produits)
        }
        for r in rayons
    ]


from datetime import datetime

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
