"""
Test du modèle Q-Sense sur des datasets avec variations de noms de colonnes
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, '/app/src')

from src.models.column_mapper import ColumnMapper


def test_dataset(file_path, description):
    """Test le modèle sur un fichier avec ses en-têtes"""
    print(f"\n{'='*70}")
    print(f"Dataset: {description}")
    print(f"Fichier: {file_path}")
    print('='*70)

    # Lire les en-têtes du fichier
    import pandas as pd
    try:
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path, nrows=0)
        else:
            df = pd.read_excel(file_path, nrows=0)
        headers = list(df.columns)
    except Exception as e:
        print(f"Erreur lecture fichier: {e}")
        return

    print(f"\nColonnes trouvées ({len(headers)}):")
    for h in headers:
        print(f"  - {h}")

    # Initialiser le modèle
    model_path = '/app/models'
    mapper = ColumnMapper(str(model_path))

    # Prédire le mapping
    print(f"\n{'Colonne détectée':<35} {'Mapping prédit':<25} {'Confiance':<10}")
    print('-' * 70)

    predictions = mapper.predict(headers)
    for header, (label, confidence) in zip(headers, predictions):
        status = "✓" if label != 'unknown' and confidence > 0.5 else "?"
        print(f"{header:<35} {label:<25} {confidence:>6.1%} {status}")

    # Statistiques
    mapped = sum(1 for _, conf in predictions if conf > 0.5)
    unknown = sum(1 for label, _ in predictions if label == 'unknown')
    print(f"\nStatistiques: {mapped}/{len(headers)} colonnes mappées, {unknown} unknown")


def main():
    print("="*70)
    print("TEST Q-SENSE: Variations de noms de colonnes")
    print("="*70)

    datasets = [
        ('/app/data/sample_inventory.xlsx', 'Inventory Tracking (ProductName, UnitCost)'),
        ('/app/data/100_sales_records.csv', 'Sales Records (Item Type, Unit Price, Unit Cost)'),
        ('/app/data/superstore_sales.csv', 'Superstore (Product Name, Discount, Profit)'),
        ('/app/data/products_100.csv', 'Products (Name, Brand, Category)'),
    ]

    for file_path, description in datasets:
        if Path(file_path).exists():
            test_dataset(file_path, description)
        else:
            print(f"\n⚠️ Fichier non trouvé: {file_path}")

    print(f"\n{'='*70}")
    print("Test terminé!")
    print('='*70)


if __name__ == '__main__':
    main()
