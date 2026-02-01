"""
Column Mapper Model
Uses DistilBERT to map Excel column headers to target fields
"""
import json
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
from transformers import (
    DistilBertTokenizer, 
    DistilBertForSequenceClassification,
    AutoTokenizer,
    AutoModelForSequenceClassification,
    BitsAndBytesConfig
)

from src.config import (
    MODEL_PATH, BASE_MODEL_NAME, MAX_SEQUENCE_LENGTH,
    TARGET_COLUMNS, CONFIDENCE_THRESHOLD
)
from src.models.conflict_resolver import ConflictResolver

logger = logging.getLogger(__name__)


class ColumnMapper:
    """Map Excel column headers to target fields using DistilBERT"""
    
    # Mapping of labels to target column indices
    LABEL_MAP = {col: idx for idx, col in enumerate(TARGET_COLUMNS)}
    LABEL_MAP['unknown'] = len(TARGET_COLUMNS)
    
    REVERSE_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}

    def __init__(self, model_path: Optional[Path] = None, use_onnx: bool = False, 
                 use_conflict_resolver: bool = True, use_8bit: bool = False):
        """
        Initialize the column mapper
        
        Args:
            model_path: Path to the fine-tuned model
            use_onnx: Whether to use ONNX runtime for inference
            use_conflict_resolver: Whether to use conflict resolution for duplicate mappings
            use_8bit: Whether to use 8-bit quantized model
        """
        self.model_path = model_path or MODEL_PATH
        self.use_onnx = use_onnx
        self.use_conflict_resolver = use_conflict_resolver
        self.use_8bit = use_8bit
        
        self.tokenizer = None
        self.model = None
        self.session = None  # For ONNX
        self.conflict_resolver = None
        self.is_quantized = False
        
        self._load_model()
        
        if use_conflict_resolver:
            self.conflict_resolver = ConflictResolver()

    def _load_model(self):
        """Load the model and tokenizer"""
        # Check for 8-bit quantized model first
        if self.use_8bit:
            quantized_dir = Path(self.model_path) / "qsense-column-mapper-8bit"
            if quantized_dir.exists():
                self._load_8bit_model(quantized_dir)
                return
            else:
                logger.warning("8-bit model not found, falling back to standard model")
        
        model_dir = Path(self.model_path) / "qsense-column-mapper"
        
        # Find checkpoint directory if exists
        if model_dir.exists():
            checkpoints = [d for d in model_dir.iterdir() if d.is_dir() and d.name.startswith('checkpoint-')]
            if checkpoints:
                # Use latest checkpoint
                model_dir = sorted(checkpoints, key=lambda x: int(x.name.split('-')[1]))[-1]
                logger.info(f"Using checkpoint: {model_dir}")
        
        if self.use_onnx:
            self._load_onnx_model()
        elif model_dir.exists():
            logger.info(f"Loading fine-tuned model from {model_dir}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
            self.model.eval()
        else:
            logger.info(f"Fine-tuned model not found. Loading base model {BASE_MODEL_NAME}")
            self.tokenizer = DistilBertTokenizer.from_pretrained(BASE_MODEL_NAME)
            self.model = DistilBertForSequenceClassification.from_pretrained(
                BASE_MODEL_NAME,
                num_labels=len(self.LABEL_MAP)
            )
            self.model.eval()

    def _load_onnx_model(self):
        """Load ONNX model for optimized inference"""
        try:
            import onnxruntime as ort
            onnx_path = self.model_path / "qsense-column-mapper-int8.onnx"
            
            if onnx_path.exists():
                logger.info(f"Loading ONNX int8 model from {onnx_path}")
                self.session = ort.InferenceSession(
                    str(onnx_path),
                    providers=['CPUExecutionProvider']
                )
                self.tokenizer = DistilBertTokenizer.from_pretrained(
                    self.model_path
                )
            else:
                logger.warning("ONNX int8 model not found, falling back to PyTorch")
                self.use_onnx = False
                self._load_model()
        except ImportError:
            logger.warning("onnxruntime not installed, falling back to PyTorch")
            self.use_onnx = False
            self._load_model()

    def _load_8bit_model(self, model_dir: Path):
        """Load 8-bit quantized model using bitsandbytes"""
        try:
            logger.info(f"Loading 8-bit quantized model from {model_dir}")
            
            quantization_config = BitsAndBytesConfig(load_in_8bit=True)
            
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_dir,
                quantization_config=quantization_config,
                device_map="auto",
            )
            self.model.eval()
            self.is_quantized = True
            
            logger.info("8-bit model loaded successfully")
            
        except ImportError:
            logger.warning("bitsandbytes not installed, falling back to standard model")
            self.use_8bit = False
            self._load_model()
        except Exception as e:
            logger.error(f"Error loading 8-bit model: {e}")
            logger.warning("Falling back to standard model")
            self.use_8bit = False
            self._load_model()

    def predict(self, headers: List[str]) -> List[Tuple[str, float]]:
        """
        Predict target field mapping for a list of headers
        
        Args:
            headers: List of column header strings
            
        Returns:
            List of (predicted_label, confidence) tuples
        """
        if not headers:
            return []

        if self.use_onnx and self.session:
            return self._predict_onnx(headers)
        return self._predict_torch(headers)

    def _predict_torch(self, headers: List[str]) -> List[Tuple[str, float]]:
        """Predict using PyTorch model"""
        # Tokenize
        inputs = self.tokenizer(
            headers,
            padding=True,
            truncation=True,
            max_length=MAX_SEQUENCE_LENGTH,
            return_tensors="pt"
        )

        # Inference
        with torch.no_grad():
            outputs = self.model(**inputs)
            probabilities = torch.softmax(outputs.logits, dim=-1)
            predictions = torch.argmax(probabilities, dim=-1)
            confidences = torch.max(probabilities, dim=-1).values

        # Map to labels
        results = []
        for pred, conf in zip(predictions, confidences):
            label = self.REVERSE_LABEL_MAP[pred.item()]
            results.append((label, conf.item()))

        return results

    def _predict_onnx(self, headers: List[str]) -> List[Tuple[str, float]]:
        """Predict using ONNX Runtime"""
        # Tokenize
        inputs = self.tokenizer(
            headers,
            padding=True,
            truncation=True,
            max_length=MAX_SEQUENCE_LENGTH,
            return_tensors="np"
        )

        # ONNX inference
        ort_inputs = {
            'input_ids': inputs['input_ids'],
            'attention_mask': inputs['attention_mask']
        }
        ort_outputs = self.session.run(None, ort_inputs)
        
        logits = ort_outputs[0]
        probabilities = self._softmax(logits)
        predictions = np.argmax(probabilities, axis=-1)
        confidences = np.max(probabilities, axis=-1)

        # Map to labels
        results = []
        for pred, conf in zip(predictions, confidences):
            label = self.REVERSE_LABEL_MAP[pred]
            results.append((label, conf))

        return results

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        """Compute softmax values for each set of scores in x"""
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

    def map_columns(
        self, 
        headers: List[str],
        confidence_threshold: float = CONFIDENCE_THRESHOLD
    ) -> Dict[str, Tuple[str, float]]:
        """
        Map headers to target columns with confidence filtering and conflict resolution
        
        Args:
            headers: List of column headers from Excel
            confidence_threshold: Minimum confidence to accept mapping
            
        Returns:
            Dict mapping header to (target_field, confidence)
        """
        predictions = self.predict(headers)
        
        mapping = {}
        for header, (label, confidence) in zip(headers, predictions):
            if confidence >= confidence_threshold and label != 'unknown':
                mapping[header] = (label, confidence)
            else:
                mapping[header] = ('unknown', confidence)
        
        # Apply conflict resolution if enabled
        if self.use_conflict_resolver and self.conflict_resolver:
            mapping = self._resolve_conflicts(mapping)
        
        return mapping
    
    def _resolve_conflicts(
        self, 
        mapping: Dict[str, Tuple[str, float]]
    ) -> Dict[str, Tuple[str, float]]:
        """
        Resolve conflicts where multiple columns map to the same target label.
        Uses the conflict resolver to choose the best column.
        """
        from collections import defaultdict
        
        # Group by target label
        label_to_columns = defaultdict(list)
        for header, (label, confidence) in mapping.items():
            if label != 'unknown':
                label_to_columns[label].append((header, confidence))
        
        # Find conflicts (multiple columns for same label)
        conflicts = {label: cols for label, cols in label_to_columns.items() if len(cols) > 1}
        
        if not conflicts:
            return mapping
        
        logger.info(f"Resolving {len(conflicts)} conflict(s): {list(conflicts.keys())}")
        
        # Resolve each conflict
        resolved_headers = set()
        for label, columns in conflicts.items():
            if len(columns) == 2:
                # Binary conflict - use resolver
                (col1, conf1), (col2, conf2) = columns
                winner = self.conflict_resolver.resolve(col1, col2, label, conf1, conf2)
                resolved_headers.add(winner)
                logger.info(f"  Conflict for '{label}': {col1} vs {col2} → Winner: {winner}")
            else:
                # Multiple conflict - pick highest confidence
                best_col = max(columns, key=lambda x: x[1])[0]
                resolved_headers.add(best_col)
                logger.info(f"  Conflict for '{label}': {len(columns)} columns → Winner: {best_col}")
        
        # Build final mapping with only resolved columns
        final_mapping = {}
        for header, (label, confidence) in mapping.items():
            if label == 'unknown':
                final_mapping[header] = (label, confidence)
            elif label in conflicts:
                # Only keep if it's the winner
                if header in resolved_headers:
                    final_mapping[header] = (label, confidence)
                else:
                    final_mapping[header] = ('unknown', confidence)
            else:
                final_mapping[header] = (label, confidence)
        
        return final_mapping

    def get_target_column_index(
        self, 
        headers: List[str],
        target: str
    ) -> Optional[int]:
        """
        Get the index of a specific target column in headers
        
        Args:
            headers: List of column headers
            target: Target field name
            
        Returns:
            Index of the header matching target, or None
        """
        mapping = self.map_columns(headers)
        
        for idx, (header, (label, confidence)) in enumerate(zip(headers, mapping.values())):
            if label == target and confidence >= CONFIDENCE_THRESHOLD:
                return idx
        
        return None


def create_heuristic_mapper():
    """
    Create a heuristic-based mapper as fallback
    Uses keyword matching for common header variations
    """
    from typing import Dict, List, Tuple, Optional
    
    # Keyword patterns for each target column
    KEYWORD_PATTERNS = {
        'nom_produit': [
            'nom', 'produit', 'article', 'désignation', 'designation', 
            'libellé', 'libelle', 'item', 'produit'
        ],
        'description': [
            'description', 'détail', 'detail', 'info', 'commentaire', 'note'
        ],
        'prix_vente': [
            'prix vente', 'prix de vente', 'pv', 'p.v', 'vente', 'prix ttc',
            'tarif', 'prix public', 'prix unitaire', 'montant vente'
        ],
        'prix_achat': [
            'prix achat', 'coût', 'cout', 'prix d\'achat', 'pa', 'p.a',
            'achat', 'coût d\'achat', 'prix ht', 'montant achat'
        ],
        'marge': [
            'marge', 'profit', 'bénéfice', 'benefice', 'gain', 'écart', 'ecart'
        ],
        'stock_minimum': [
            'stock min', 'stock minimum', 'seuil', 'alerte stock', 
            'min stock', 'minimum', 'qté min', 'qte min'
        ],
        'rayon': [
            'rayon', 'catégorie', 'categorie', 'département', 'departement',
            'section', 'famille', 'type', 'groupe', 'classe'
        ]
    }
    
    class HeuristicColumnMapper:
        def __init__(self):
            self.patterns = KEYWORD_PATTERNS
        
        def predict(self, headers: List[str]) -> List[Tuple[str, float]]:
            results = []
            for header in headers:
                header_lower = header.lower()
                best_match = 'unknown'
                best_score = 0.0
                
                for target, keywords in self.patterns.items():
                    for keyword in keywords:
                        if keyword in header_lower:
                            # Simple scoring: longer match = higher confidence
                            score = len(keyword) / len(header_lower)
                            if score > best_score:
                                best_score = min(score + 0.3, 0.95)  # Cap at 0.95
                                best_match = target
                
                results.append((best_match, best_score))
            
            return results
        
        def map_columns(
            self, 
            headers: List[str],
            confidence_threshold: float = CONFIDENCE_THRESHOLD
        ) -> Dict[str, Tuple[str, float]]:
            predictions = self.predict(headers)
            mapping = {}
            for header, (label, confidence) in zip(headers, predictions):
                if confidence >= confidence_threshold:
                    mapping[header] = (label, confidence)
                else:
                    mapping[header] = ('unknown', confidence)
            return mapping
    
    return HeuristicColumnMapper()
