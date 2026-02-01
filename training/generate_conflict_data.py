#!/usr/bin/env python3
"""
Génère des données d'entraînement pour le résolveur de conflits.
Crée des paires de colonnes en conflit avec annotation du "winner".
"""

import pandas as pd
import json
import random
from typing import List, Dict, Tuple

# Colonnes sources et leurs labels cibles attendus
COLUMN_PATTERNS = {
    # ID/Code columns (moins prioritaires pour nom_produit)
    'id': {'target': 'nom_produit', 'priority': 'low', 'keywords': ['id', 'code', 'ref', 'sku', 'upc', 'ean']},
    'product_id': {'target': 'nom_produit', 'priority': 'low', 'keywords': ['id', 'product_id', 'item_id']},
    'sku': {'target': 'nom_produit', 'priority': 'low', 'keywords': ['sku', 'stock', 'keeping']},
    
    # Name columns (haute priorité pour nom_produit)
    'name': {'target': 'nom_produit', 'priority': 'high', 'keywords': ['name', 'nom', 'title', 'libelle', 'designation', 'product_name']},
    'product_name': {'target': 'nom_produit', 'priority': 'high', 'keywords': ['name', 'product_name', 'item_name']},
    
    # Description
    'description': {'target': 'description', 'priority': 'high', 'keywords': ['description', 'desc', 'detail']},
    
    # Prix
    'price': {'target': 'prix_vente', 'priority': 'high', 'keywords': ['price', 'prix', 'cost', 'montant']},
    'sale_price': {'target': 'prix_vente', 'priority': 'high', 'keywords': ['sale', 'selling', 'vente']},
    'purchase_price': {'target': 'prix_achat', 'priority': 'high', 'keywords': ['purchase', 'achat', 'buy', 'cost']},
}

def generate_conflict_data_from_products(filepath: str) -> List[Dict]:
    """
    Génère des données de conflit à partir du fichier products-10000.csv
    """
    df = pd.read_csv(filepath)
    conflicts = []
    
    # Colonnes qui pourraient être en conflit
    conflict_groups = [
        ['Name', 'Internal ID'],  # nom_produit conflit
        ['Name', 'EAN'],          # nom_produit conflit
        ['Description', 'Name'],  # description vs nom
    ]
    
    for _, row in df.head(1000).iterrows():  # Prendre 1000 premiers
        for group in conflict_groups:
            if all(col in row and pd.notna(row[col]) for col in group):
                # Déterminer le winner selon les règles sémantiques
                winner = determine_winner(group)
                
                conflict = {
                    'columns': group,
                    'target_label': 'nom_produit' if 'Name' in group else 'description',
                    'values': {col: str(row[col])[:50] for col in group},
                    'winner': winner,
                    'context': {
                        'brand': str(row.get('Brand', '')),
                        'category': str(row.get('Category', '')),
                    }
                }
                conflicts.append(conflict)
    
    return conflicts

def determine_winner(columns: List[str]) -> str:
    """
    Détermine quelle colonne est le "winner" selon les règles sémantiques.
    """
    # Règle: préférer Name sur ID/Code
    if 'Name' in columns:
        return 'Name'
    if 'product_name' in columns:
        return 'product_name'
    if 'title' in columns:
        return 'title'
    
    # Règle: préférer Description sur Name pour description
    if 'Description' in columns and 'Name' in columns:
        return 'Description'
    
    # Par défaut, première colonne
    return columns[0]

def generate_synthetic_conflicts(num_samples: int = 500) -> List[Dict]:
    """
    Génère des conflits synthétiques avec variations de noms de colonnes.
    """
    conflicts = []
    
    # Paires de conflits typiques
    conflict_patterns = [
        (['product_id', 'product_name'], 'nom_produit', 'product_name'),
        (['item_code', 'item_name'], 'nom_produit', 'item_name'),
        (['sku', 'title'], 'nom_produit', 'title'),
        (['ref', 'designation'], 'nom_produit', 'designation'),
        (['upc', 'product_title'], 'nom_produit', 'product_title'),
        (['ean', 'name'], 'nom_produit', 'name'),
        (['code', 'libelle'], 'nom_produit', 'libelle'),
        (['id', 'nom'], 'nom_produit', 'nom'),
        (['item_id', 'description'], 'description', 'description'),
        (['purchase_price', 'sale_price'], 'prix_vente', 'sale_price'),
        (['cost', 'price'], 'prix_vente', 'price'),
        (['buy_price', 'sell_price'], 'prix_vente', 'sell_price'),
    ]
    
    for _ in range(num_samples):
        pattern = random.choice(conflict_patterns)
        columns, target, winner = pattern
        
        conflict = {
            'columns': columns,
            'target_label': target,
            'values': {},  # Valeurs fictives
            'winner': winner,
            'context': {}
        }
        conflicts.append(conflict)
    
    return conflicts

def save_conflict_data(conflicts: List[Dict], output_path: str):
    """Sauvegarde les données de conflit."""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(conflicts, f, indent=2, ensure_ascii=False)
    print(f"✓ {len(conflicts)} conflits sauvegardés dans {output_path}")

if __name__ == '__main__':
    print("Génération des données de conflits...")
    
    # Générer à partir du fichier products
    print("\n1. Extraction des conflits du dataset Products...")
    product_conflicts = generate_conflict_data_from_products('/app/data/products-10000.csv')
    
    # Générer des conflits synthétiques
    print("\n2. Génération de conflits synthétiques...")
    synthetic_conflicts = generate_synthetic_conflicts(800)
    
    # Combiner
    all_conflicts = product_conflicts + synthetic_conflicts
    
    # Sauvegarder
    save_conflict_data(all_conflicts, '/app/training/conflict_training_data.json')
    
    print(f"\n📊 Total: {len(all_conflicts)} exemples de conflits")
    print(f"  - Depuis products-10000.csv: {len(product_conflicts)}")
    print(f"  - Synthétiques: {len(synthetic_conflicts)}")
    
    # Afficher un exemple
    if all_conflicts:
        print("\n📝 Exemple de conflit:")
        print(json.dumps(all_conflicts[0], indent=2, ensure_ascii=False))
