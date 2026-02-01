#!/usr/bin/env python3
"""
Test du résolveur de conflits sur superstore_sales.csv et products_large.csv
"""

import sys
sys.path.append('/app')

import pandas as pd
from src.models.column_mapper import ColumnMapper

# Fichiers à tester
test_files = [
    '/app/data/superstore_sales.csv',
    '/app/data/products_large.csv'
]

def test_file(filepath):
    print(f"\n{'='*70}")
    print(f"📁 Test: {filepath}")
    print('='*70)
    
    try:
        # Essayer différents encodages
        try:
            df = pd.read_csv(filepath)
        except UnicodeDecodeError:
            df = pd.read_csv(filepath, encoding='latin-1')
        headers = list(df.columns)
        
        print(f"Colonnes trouvées ({len(headers)}):")
        for i, h in enumerate(headers):
            print(f"  {i+1}. {h}")
        
        # Test avec résolveur de conflits
        print("\n🔍 Mapping avec résolution de conflits:")
        mapper = ColumnMapper(use_conflict_resolver=True)
        mapping = mapper.map_columns(headers)
        
        print("\nRésultats:")
        for header, (label, conf) in mapping.items():
            status = "✓" if label != 'unknown' else "✗"
            print(f"  {status} {header:30} → {label:20} ({conf:.2%})")
        
        # Vérifier les conflits résolus
        label_counts = {}
        for header, (label, _) in mapping.items():
            if label != 'unknown':
                label_counts[label] = label_counts.get(label, 0) + 1
        
        conflicts = {k: v for k, v in label_counts.items() if v > 1}
        if conflicts:
            print(f"\n⚠️  Conflits restants: {conflicts}")
        else:
            print(f"\n✅ Aucun conflit - Chaque label a une seule colonne")
        
        # Compter les mappings réussis
        successful = sum(1 for _, (label, _) in mapping.items() if label != 'unknown')
        print(f"\n📊 Stats: {successful}/{len(headers)} colonnes mappées ({successful/len(headers)*100:.1f}%)")
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    print("🧪 Test du résolveur de conflits sur fichiers réels\n")
    
    for filepath in test_files:
        test_file(filepath)
    
    print(f"\n{'='*70}")
    print("✅ Tests terminés!")
