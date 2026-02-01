"""
Data Validator Module
Validates extracted product data for consistency and correctness
"""
import re
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class ValidationError:
    """Represents a validation error"""
    field: str
    message: str
    value: Any


class DataValidator:
    """Validate product data extracted from Excel"""

    # Target fields and their validation rules
    REQUIRED_FIELDS = ['nom_produit', 'prix_vente', 'prix_achat']
    NUMERIC_FIELDS = ['prix_vente', 'prix_achat', 'marge', 'stock_minimum']
    POSITIVE_FIELDS = ['prix_vente', 'prix_achat', 'stock_minimum']

    def __init__(self):
        self.errors: List[ValidationError] = []

    def validate_product(self, data: Dict[str, Any]) -> Tuple[bool, List[ValidationError]]:
        """
        Validate a single product record
        
        Args:
            data: Dictionary of field_name -> value
            
        Returns:
            Tuple of (is_valid, list_of_errors)
        """
        self.errors = []

        # Check required fields
        for field in self.REQUIRED_FIELDS:
            if field not in data or data[field] is None or data[field] == '':
                self.errors.append(ValidationError(
                    field=field,
                    message=f"Champ requis manquant: {field}",
                    value=None
                ))

        # Validate numeric fields
        for field in self.NUMERIC_FIELDS:
            if field in data and data[field] is not None:
                if not self._is_valid_number(data[field]):
                    self.errors.append(ValidationError(
                        field=field,
                        message=f"Valeur numérique invalide: {data[field]}",
                        value=data[field]
                    ))

        # Validate positive fields
        for field in self.POSITIVE_FIELDS:
            if field in data and data[field] is not None:
                value = self._to_number(data[field])
                if value is not None and value < 0:
                    self.errors.append(ValidationError(
                        field=field,
                        message=f"La valeur doit être positive: {value}",
                        value=value
                    ))

        # Business logic validation: prix_vente > prix_achat
        if 'prix_vente' in data and 'prix_achat' in data:
            prix_vente = self._to_number(data['prix_vente'])
            prix_achat = self._to_number(data['prix_achat'])
            
            if prix_vente is not None and prix_achat is not None:
                if prix_vente <= prix_achat:
                    self.errors.append(ValidationError(
                        field='prix_vente',
                        message=f"Prix de vente ({prix_vente}) doit être supérieur au prix d'achat ({prix_achat})",
                        value=prix_vente
                    ))

        # Validate marge consistency
        if 'marge' in data and data['marge'] is not None:
            marge = self._to_number(data['marge'])
            if marge is not None and prix_vente is not None and prix_achat is not None:
                expected_marge = prix_vente - prix_achat
                if abs(marge - expected_marge) > 0.01:  # Allow small rounding differences
                    self.errors.append(ValidationError(
                        field='marge',
                        message=f"Marge incohérente: {marge} vs attendu {expected_marge}",
                        value=marge
                    ))

        return len(self.errors) == 0, self.errors

    def validate_batch(
        self,
        data_list: List[Dict[str, Any]]
    ) -> Tuple[int, int, List[Dict]]:
        """
        Validate a batch of products
        
        Returns:
            Tuple of (valid_count, invalid_count, list of invalid items with errors)
        """
        valid_count = 0
        invalid_count = 0
        invalid_items = []

        for idx, data in enumerate(data_list):
            is_valid, errors = self.validate_product(data)
            
            if is_valid:
                valid_count += 1
            else:
                invalid_count += 1
                invalid_items.append({
                    'index': idx,
                    'data': data,
                    'errors': [
                        {'field': e.field, 'message': e.message, 'value': e.value}
                        for e in errors
                    ]
                })

        return valid_count, invalid_count, invalid_items

    @staticmethod
    def _is_valid_number(value: Any) -> bool:
        """Check if value can be converted to a number"""
        if isinstance(value, (int, float)):
            return True
        if isinstance(value, str):
            # Remove currency symbols and whitespace
            cleaned = re.sub(r'[^\d.,\-]', '', value.strip())
            cleaned = cleaned.replace(',', '.')
            try:
                float(cleaned)
                return True
            except ValueError:
                return False
        return False

    @staticmethod
    def _to_number(value: Any) -> Optional[float]:
        """Convert value to float"""
        if value is None:
            return None
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            # Remove currency symbols and whitespace
            cleaned = re.sub(r'[^\d.,\-]', '', value.strip())
            cleaned = cleaned.replace(',', '.')
            try:
                return float(cleaned)
            except ValueError:
                return None
        return None


class DataTransformer:
    """Transform and normalize extracted data"""

    @staticmethod
    def clean_text(value: Any) -> Optional[str]:
        """Clean and normalize text values"""
        if value is None:
            return None
        text = str(value).strip()
        # Remove extra whitespace
        text = ' '.join(text.split())
        return text if text else None

    @staticmethod
    def clean_number(value: Any) -> Optional[float]:
        """Clean and convert to number"""
        if value is None:
            return None
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            # Remove currency symbols, spaces
            cleaned = re.sub(r'[^\d.,\-]', '', value.strip())
            cleaned = cleaned.replace(',', '.')
            try:
                return float(cleaned)
            except ValueError:
                return None
        return None

    @staticmethod
    def clean_integer(value: Any) -> Optional[int]:
        """Clean and convert to integer"""
        num = DataTransformer.clean_number(value)
        if num is not None:
            return int(num)
        return None

    @classmethod
    def transform_product(cls, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Transform raw extracted data to clean format
        
        Args:
            data: Raw data from Excel
            
        Returns:
            Cleaned and typed data
        """
        transformed = {}

        # Text fields
        text_fields = ['nom_produit', 'description', 'rayon']
        for field in text_fields:
            if field in data:
                transformed[field] = cls.clean_text(data[field])

        # Numeric fields
        numeric_fields = ['prix_vente', 'prix_achat', 'marge']
        for field in numeric_fields:
            if field in data:
                transformed[field] = cls.clean_number(data[field])

        # Integer fields
        if 'stock_minimum' in data:
            transformed['stock_minimum'] = cls.clean_integer(data['stock_minimum'])

        return transformed

    @classmethod
    def transform_batch(cls, data_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Transform a batch of products"""
        return [cls.transform_product(data) for data in data_list]
