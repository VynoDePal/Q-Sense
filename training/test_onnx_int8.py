#!/usr/bin/env python3
"""
Test du modèle ONNX int8 quantifié sur des fichiers CSV réels
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import onnxruntime as ort
from transformers import AutoTokenizer
from scipy.special import softmax

sys.path.append('/home/kevyn-odjo/Documents/Q-Sense')

from src.models.column_mapper import ColumnMapper

def test_onnx_int8(csv_path: Path):
    """Test quantized ONNX model on a CSV file with conflict resolution"""
    print(f"\n📁 Testing: {csv_path.name}")
    print("-" * 50)
    
    # Load CSV with flexible encoding
    try:
        df = pd.read_csv(csv_path, encoding='utf-8')
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding='latin-1')
    headers = df.columns.tolist()
    print(f"  Colonnes trouvées: {headers}")
    
    # Initialize ColumnMapper with ONNX and conflict resolver
    mapper = ColumnMapper(use_onnx=True, use_conflict_resolver=True)
    
    # Map columns
    start = time.time()
    mapping = mapper.map_columns(headers)
    elapsed = (time.time() - start) * 1000
    
    # Check for conflicts (should be resolved)
    label_counts = {}
    for header, (label, conf) in mapping.items():
        if label != 'unknown':
            if label not in label_counts:
                label_counts[label] = []
            label_counts[label].append((header, conf))
    
    conflicts = {k: v for k, v in label_counts.items() if len(v) > 1}
    
    print(f"\n  📊 Résultats de mapping:")
    for header, (label, conf) in mapping.items():
        status = "✓" if label != 'unknown' else "✗"
        conflict_marker = " ⚠️ CONFLIT" if label in conflicts else ""
        print(f"    {status} {header:30} → {label:20} ({conf:.2%}){conflict_marker}")
    
    if conflicts:
        print(f"\n  ⚠️  Conflits non résolus:")
        for label, cols in conflicts.items():
            print(f"    {label}: {', '.join([c[0] for c in cols])}")
    else:
        print(f"\n  ✓ Tous les conflits sont résolus")
    
    print(f"\n  ⏱️  Temps d'inférence: {elapsed:.2f} ms ({elapsed/len(headers):.2f} ms/colonne)")
    
    return mapping

if __name__ == "__main__":
    print("🧪 Test du modèle ONNX int8 quantifié")
    print("=" * 60)
    
    # Test files
    test_files = [
        Path("/home/kevyn-odjo/Documents/Q-Sense/data/superstore_sales.csv"),
        Path("/home/kevyn-odjo/Documents/Q-Sense/data/products_large.csv")
    ]
    
    for csv_file in test_files:
        if csv_file.exists():
            test_onnx_int8(csv_file)
        else:
            print(f"❌ Fichier non trouvé: {csv_file}")
    
    print("\n" + "=" * 60)
    print("✅ Tests terminés!")
