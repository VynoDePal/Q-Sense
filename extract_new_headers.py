#!/usr/bin/env python3
"""Extraire les headers des nouveaux datasets et mettre à jour le JSON enrichi"""
import json
import csv
from pathlib import Path

# Définition des mappings basés sur l'analyse des colonnes
NEW_HEADER_MAPPINGS = {
    'nom_produit': [
        'StockCode', 'InvoiceNo',  # UK Retail
        'Product_ID', 'Product_Name',  # Profit Margin
        'product_sku', 'product_title',  # E-commerce moderne
        'codigo_producto', 'nombre_producto',  # International
    ],
    'description': [
        'Description',  # UK Retail
    ],
    'prix_vente': [
        'UnitPrice',  # UK Retail
        'Sale_Price', 'selling_price',  # Profit Margin & E-commerce
        'precio_venta',  # International
    ],
    'prix_achat': [
        'Cost_Price', 'unit_cost',  # Profit Margin & E-commerce
        'precio_costo',  # International
    ],
    'marge': [
        'Profit', 'Margin_Percent',  # Profit Margin
        'margen',  # International
        'MarkDown1', 'MarkDown2',  # US Retail
    ],
    'stock_minimum': [
        'Quantity', 'Stock_Qty', 'Reorder_Point',  # Multiple datasets
        'available_stock', 'cantidad_stock', 'punto_reorden',  # E-commerce & International
    ],
    'rayon': [
        'Country',  # UK Retail
        'Category',  # Profit Margin
        'Dept',  # US Retail
        'category_name', 'territory', 'state',  # E-commerce moderne
        'categoria', 'zona',  # International
    ]
}

# Charger le JSON existant
data_dir = Path('/home/kevyn-odjo/Documents/Q-Sense/data')
training_dir = Path('/home/kevyn-odjo/Documents/Q-Sense/training')

json_path = training_dir / 'header_variations_enriched.json'

if json_path.exists():
    with open(json_path, 'r', encoding='utf-8') as f:
        existing = json.load(f)
    print(f"✓ JSON existant chargé avec {len(existing)} catégories")
else:
    existing = {}
    print("✓ Nouveau JSON créé")

# Fusionner les nouvelles variations
for target, new_headers in NEW_HEADER_MAPPINGS.items():
    if target not in existing:
        existing[target] = []
    
    # Ajouter uniquement les headers qui n'existent pas déjà
    for header in new_headers:
        if header not in existing[target]:
            existing[target].append(header)
            print(f"  + Ajouté '{header}' → {target}")

# Sauvegarder le JSON mis à jour
with open(json_path, 'w', encoding='utf-8') as f:
    json.dump(existing, f, indent=2, ensure_ascii=False)

print(f"\n✓ header_variations_enriched.json mis à jour")
print(f"  Total variations: {sum(len(v) for v in existing.values())}")

# Afficher le résumé
print("\n📊 Résumé des variations par catégorie:")
for target, headers in existing.items():
    print(f"  {target}: {len(headers)} variations")
