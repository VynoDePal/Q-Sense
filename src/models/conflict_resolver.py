"""
Conflict Resolver - Learning-based approach using XGBoost
Resolves column mapping conflicts using a trained classifier
"""

import json
import pickle
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import numpy as np

# Features extraction for conflict resolution
class ConflictFeatureExtractor:
    """Extract features from column pairs for conflict resolution"""
    
    # Semantic keywords for scoring
    HIGH_PRIORITY_KEYWORDS = {
        'nom_produit': ['name', 'nom', 'title', 'libelle', 'libellé', 'designation', 'désignation', 
                        'product_name', 'item_name', 'article', 'produit', 'product'],
        'description': ['description', 'desc', 'detail', 'détail', 'info', 'commentaire'],
        'prix_vente': ['sale', 'selling', 'vente', 'prix_vente', 'price', 'public', 'ttc'],
        'prix_achat': ['purchase', 'achat', 'buy', 'cost', 'coût', 'cout', 'fournisseur'],
    }
    
    LOW_PRIORITY_KEYWORDS = {
        'nom_produit': ['id', 'code', 'ref', 'reference', 'référence', 'sku', 'upc', 'ean', 
                        'number', 'numero', 'numéro', 'key', 'internal_id'],
    }
    
    @classmethod
    def extract_features(cls, col1: str, col2: str, target_label: str, 
                         conf1: float, conf2: float) -> np.ndarray:
        """
        Extract features for conflict pair
        Returns: [conf1, conf2, sem_score1, sem_score2, len_ratio, has_name_1, has_name_2, 
                  has_id_1, has_id_2, position_score_1, position_score_2]
        """
        col1_lower = col1.lower()
        col2_lower = col2.lower()
        
        # Semantic scores
        high_kw = cls.HIGH_PRIORITY_KEYWORDS.get(target_label, [])
        low_kw = cls.LOW_PRIORITY_KEYWORDS.get(target_label, [])
        
        sem_score1 = cls._calc_semantic_score(col1_lower, high_kw, low_kw)
        sem_score2 = cls._calc_semantic_score(col2_lower, high_kw, low_kw)
        
        # Length ratio
        len_ratio = len(col1) / max(len(col2), 1)
        
        # Binary features
        has_name_1 = int(any(kw in col1_lower for kw in ['name', 'nom', 'title']))
        has_name_2 = int(any(kw in col2_lower for kw in ['name', 'nom', 'title']))
        has_id_1 = int(any(kw in col1_lower for kw in ['id', 'code', 'sku', 'ref']))
        has_id_2 = int(any(kw in col2_lower for kw in ['id', 'code', 'sku', 'ref']))
        
        # Position score (prefer descriptive names at start)
        position_score_1 = cls._position_score(col1_lower, high_kw)
        position_score_2 = cls._position_score(col2_lower, high_kw)
        
        return np.array([
            conf1, conf2,
            sem_score1, sem_score2,
            len_ratio,
            has_name_1, has_name_2,
            has_id_1, has_id_2,
            position_score_1, position_score_2
        ])
    
    @classmethod
    def _calc_semantic_score(cls, col: str, high_kw: List[str], low_kw: List[str]) -> float:
        """Calculate semantic score for a column name"""
        score = 0.0
        for kw in high_kw:
            if kw in col:
                score += 0.5
                if col.startswith(kw):
                    score += 0.3
        for kw in low_kw:
            if kw in col:
                score -= 0.4
        return max(score, 0.0)
    
    @classmethod
    def _position_score(cls, col: str, keywords: List[str]) -> float:
        """Score based on position of keywords"""
        for i, kw in enumerate(keywords):
            if kw in col:
                return 1.0 - (i * 0.1)
        return 0.0


class ConflictResolver:
    """
    Learning-based conflict resolver for column mapping
    Uses XGBoost to choose between conflicting column predictions
    """
    
    def __init__(self, model_path: Optional[Path] = None):
        self.model = None
        self.model_path = model_path or Path("/app/models/conflict_resolver.pkl")
        self.is_trained = False
        
        if self.model_path.exists():
            self.load_model()
    
    def train(self, conflict_data_path: str):
        """
        Train the conflict resolver on generated conflict data
        """
        try:
            import xgboost as xgb
            from sklearn.model_selection import train_test_split
        except ImportError:
            print("XGBoost not installed. Using rule-based fallback.")
            return False
        
        # Load conflict data
        with open(conflict_data_path, 'r') as f:
            conflicts = json.load(f)
        
        X = []
        y = []
        
        for conflict in conflicts:
            cols = conflict['columns']
            if len(cols) != 2:
                continue
            
            winner = conflict['winner']
            target = conflict['target_label']
            
            # Create training example
            # Features for col1 vs col2
            features = ConflictFeatureExtractor.extract_features(
                cols[0], cols[1], target, 0.9, 0.85  # Dummy confidences
            )
            X.append(features)
            y.append(1 if winner == cols[1] else 0)  # 0 = first wins, 1 = second wins
        
        X = np.array(X)
        y = np.array(y)
        
        if len(X) < 10:
            print("Not enough training data")
            return False
        
        # Split and train
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        self.model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            random_state=42
        )
        
        self.model.fit(X_train, y_train)
        
        # Evaluate
        accuracy = self.model.score(X_test, y_test)
        print(f"✓ Conflict resolver trained - Accuracy: {accuracy:.2%}")
        
        self.is_trained = True
        self.save_model()
        return True
    
    def resolve(self, col1: str, col2: str, target_label: str, 
                conf1: float, conf2: float) -> str:
        """
        Resolve conflict between two columns
        Returns: the winning column name
        """
        if not self.is_trained or self.model is None:
            # Fallback to rule-based
            return self._rule_based_resolve(col1, col2, target_label)
        
        features = ConflictFeatureExtractor.extract_features(
            col1, col2, target_label, conf1, conf2
        ).reshape(1, -1)
        
        prediction = self.model.predict(features)[0]
        return col2 if prediction == 1 else col1
    
    def _rule_based_resolve(self, col1: str, col2: str, target_label: str) -> str:
        """Fallback rule-based resolution"""
        col1_lower = col1.lower()
        col2_lower = col2.lower()
        
        # For nom_produit, prefer name/title over id/code
        if target_label == 'nom_produit':
            name_keywords = ['name', 'nom', 'title', 'libelle', 'designation']
            id_keywords = ['id', 'code', 'sku', 'ref', 'ean', 'upc']
            
            col1_is_name = any(kw in col1_lower for kw in name_keywords)
            col2_is_name = any(kw in col2_lower for kw in name_keywords)
            col1_is_id = any(kw in col1_lower for kw in id_keywords)
            col2_is_id = any(kw in col2_lower for kw in id_keywords)
            
            if col1_is_name and not col2_is_name:
                return col1
            if col2_is_name and not col1_is_name:
                return col2
            if col1_is_id and not col2_is_id:
                return col2
            if col2_is_id and not col1_is_id:
                return col1
        
        return col1  # Default
    
    def save_model(self):
        """Save trained model"""
        if self.model is not None:
            with open(self.model_path, 'wb') as f:
                pickle.dump(self.model, f)
    
    def load_model(self):
        """Load trained model"""
        try:
            with open(self.model_path, 'rb') as f:
                self.model = pickle.load(f)
            self.is_trained = True
        except Exception as e:
            print(f"Could not load model: {e}")


if __name__ == '__main__':
    # Train the resolver
    resolver = ConflictResolver()
    success = resolver.train('/app/training/conflict_training_data.json')
    
    if success:
        # Test
        print("\n🧪 Testing conflict resolution:")
        test_cases = [
            ('product_id', 'product_name', 'nom_produit', 0.92, 0.89),
            ('sku', 'title', 'nom_produit', 0.88, 0.85),
            ('item_code', 'item_name', 'nom_produit', 0.90, 0.87),
        ]
        
        for col1, col2, target, conf1, conf2 in test_cases:
            winner = resolver.resolve(col1, col2, target, conf1, conf2)
            print(f"  {col1} vs {col2} → Winner: {winner}")
