#!/usr/bin/env python3
"""Test du modèle sur products_large.csv"""
import pandas as pd
from src.models.column_mapper import ColumnMapper

# Charger le modèle
print("Chargement du modèle...")
mapper = ColumnMapper()

# Charger le fichier
print("\nChargement de products_large.csv...")
df = pd.read_csv('/app/data/products_large.csv', nrows=5)

# Afficher les colonnes détectées
print(f"\n{'='*60}")
print(f"Colonnes trouvées ({len(df.columns)}):")
print(f"{'='*60}")
for col in df.columns:
    print(f"  - {col}")

# Tester le mapping
print(f"\n{'='*60}")
print("Mapping des colonnes:")
print(f"{'='*60}")
print(f"{'Colonne détectée':<25} {'Mapping prédit':<20} {'Confiance':>10}")
print(f"{'-'*60}")

results = mapper.predict(df.columns.tolist())
for col, (label, confidence) in zip(df.columns, results):
    status = '✓' if confidence > 0.8 else '?'
    print(f"{col:<25} {label:<20} {confidence*100:>9.1f}% {status}")

print(f"\n{'='*60}")
