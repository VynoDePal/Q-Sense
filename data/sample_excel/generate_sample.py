"""
Generate sample Excel file for testing Q-Sense
"""
import pandas as pd
from pathlib import Path

# Sample product data
sample_data = {
    'Désignation Produit': [
        'iPhone 15 Pro',
        'Samsung Galaxy S24',
        'MacBook Air M3',
        'Dell XPS 13',
        'AirPods Pro 2',
        'Écran 27" 4K',
        'Clavier mécanique',
        'Souris sans fil'
    ],
    'Description': [
        'Smartphone Apple 256Go Titanium',
        'Smartphone Android 256Go',
        'Ordinateur portable Apple 13"',
        'Ordinateur portable Windows 13"',
        'Écouteurs sans fil avec réduction de bruit',
        'Moniteur Ultra HD IPS',
        'Clavier gaming switches rouges',
        'Souris ergonomique 3200 DPI'
    ],
    'Prix Vente TTC': [
        1299.00,
        1199.00,
        1499.00,
        1299.00,
        299.00,
        399.00,
        149.00,
        59.99
    ],
    'Coût Achat HT': [
        1040.00,
        960.00,
        1200.00,
        1040.00,
        240.00,
        320.00,
        120.00,
        48.00
    ],
    'Marge Brute': [
        259.00,
        239.00,
        299.00,
        259.00,
        59.00,
        79.00,
        29.00,
        11.99
    ],
    'Stock Min': [
        5,
        5,
        3,
        3,
        10,
        2,
        5,
        10
    ],
    'Rayon': [
        'Smartphones',
        'Smartphones',
        'Ordinateurs',
        'Ordinateurs',
        'Audio',
        'Périphériques',
        'Périphériques',
        'Périphériques'
    ]
}

def generate_sample_excel(output_path: str = './data/sample_excel/produits_exemple.xlsx'):
    """Generate a sample Excel file with product data"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    df = pd.DataFrame(sample_data)
    df.to_excel(output_path, index=False, sheet_name='Inventaire')
    
    print(f"Sample Excel file created: {output_path}")
    print(f"  Rows: {len(df)}")
    print(f"  Columns: {list(df.columns)}")
    return output_path

if __name__ == '__main__':
    generate_sample_excel()
