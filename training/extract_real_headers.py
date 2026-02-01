"""
Extract real column headers from large datasets to enrich training data.
Maps dataset columns to target labels based on semantic similarity.
"""
import json
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd


# Mapping rules: dataset_column_pattern -> target_label
# Patterns are case-insensitive and match substrings
COLUMN_TO_LABEL_MAPPING = {
    # Product name variations
    'nom_produit': [
        'description', 'product', 'item', 'article', 'name', 'title',
        'designation', 'libelle', 'intitule', 'produit'
    ],
    # Description variations  
    'description': [
        'description', 'detail', 'info', 'specification', 'caracteristique',
        'note', 'commentaire', 'features'
    ],
    # Selling price variations
    'prix_vente': [
        'price', 'prix', 'tarif', 'sale', 'retail', 'selling',
        'unit price', 'prix unitaire', 'final_price', 'initial_price'
    ],
    # Purchase price variations
    'prix_achat': [
        'cost', 'cout', 'achat', 'purchase', 'buying', 'unit cost',
        'coût', 'prix achat', 'supplier', 'wholesale'
    ],
    # Margin variations
    'marge': [
        'margin', 'marge', 'profit', 'benefice', 'bénéfice', 'gain',
        'markup', 'contribution'
    ],
    # Stock minimum variations
    'stock_minimum': [
        'stock', 'minimum', 'min', 'seuil', 'alerte', 'safety',
        'reorder', 'threshold'
    ],
    # Category/department variations
    'rayon': [
        'category', 'categorie', 'type', 'department', 'departement',
        'section', 'family', 'famille', 'groupe', 'classe', 'item type',
        'product category', 'sub-category'
    ]
}


def match_column_to_label(column_name: str) -> Tuple[str, float]:
    """
    Match a column name to a target label based on pattern matching.
    
    Returns:
        Tuple of (label, confidence_score)
        confidence_score: 1.0 for exact match, 0.8 for strong match, 0.5 for partial
    """
    col_lower = column_name.lower().strip()
    
    best_match = ('unknown', 0.0)
    
    for label, patterns in COLUMN_TO_LABEL_MAPPING.items():
        for pattern in patterns:
            pattern_lower = pattern.lower()
            
            # Exact match
            if col_lower == pattern_lower:
                return (label, 1.0)
            
            # Column contains pattern exactly
            if pattern_lower in col_lower:
                confidence = 0.8 if len(pattern) > 3 else 0.5
                if confidence > best_match[1]:
                    best_match = (label, confidence)
            
            # Pattern contains column
            elif col_lower in pattern_lower and len(col_lower) > 3:
                confidence = 0.6
                if confidence > best_match[1]:
                    best_match = (label, confidence)
    
    return best_match


def extract_headers_from_excel(filepath: Path) -> List[str]:
    """Extract column headers from Excel file"""
    try:
        df = pd.read_excel(filepath, nrows=1)
        return list(df.columns)
    except Exception as e:
        print(f"Error reading Excel {filepath}: {e}")
        return []


def extract_headers_from_csv(filepath: Path, encoding: str = 'utf-8') -> List[str]:
    """Extract column headers from CSV file"""
    try:
        df = pd.read_csv(filepath, nrows=1, encoding=encoding)
        return list(df.columns)
    except UnicodeDecodeError:
        # Try with different encoding
        try:
            df = pd.read_csv(filepath, nrows=1, encoding='latin-1')
            return list(df.columns)
        except Exception as e:
            print(f"Error reading CSV {filepath}: {e}")
            return []
    except Exception as e:
        print(f"Error reading CSV {filepath}: {e}")
        return []


def extract_and_label_headers(
    data_dir: Path = Path('./data')
) -> Dict[str, List[Tuple[str, str, float]]]:
    """
    Extract and label headers from all datasets in the data directory.
    
    Returns:
        Dict mapping dataset name to list of (header, label, confidence) tuples
    """
    results = {}
    
    # Define datasets to process
    datasets = [
        ('online_retail.xlsx', 'excel'),
        ('100000 Sales Records.csv', 'csv'),
        ('superstore_sales.csv', 'csv_utf8'),  # May need special handling
        ('100_sales_records.csv', 'csv'),
    ]
    
    for filename, filetype in datasets:
        filepath = data_dir / filename
        if not filepath.exists():
            print(f"Skipping {filename} - file not found")
            continue
        
        print(f"\nProcessing {filename}...")
        
        # Extract headers
        if filetype == 'excel':
            headers = extract_headers_from_excel(filepath)
        elif filetype == 'csv_utf8':
            headers = extract_headers_from_csv(filepath, encoding='utf-8')
        else:
            headers = extract_headers_from_csv(filepath)
        
        if not headers:
            continue
        
        print(f"  Found {len(headers)} columns: {headers}")
        
        # Label each header
        labeled_headers = []
        for header in headers:
            label, confidence = match_column_to_label(header)
            if label != 'unknown':
                labeled_headers.append((header, label, confidence))
                print(f"    '{header}' -> {label} (confidence: {confidence})")
        
        results[filename] = labeled_headers
    
    return results


def aggregate_headers_by_label(
    results: Dict[str, List[Tuple[str, str, float]]]
) -> Dict[str, List[str]]:
    """
    Aggregate extracted headers by their target label.
    
    Returns:
        Dict mapping label to list of unique header variations
    """
    aggregated: Dict[str, set] = {
        'nom_produit': set(),
        'description': set(),
        'prix_vente': set(),
        'prix_achat': set(),
        'marge': set(),
        'stock_minimum': set(),
        'rayon': set()
    }
    
    for dataset_name, labeled_headers in results.items():
        for header, label, confidence in labeled_headers:
            if confidence >= 0.5:  # Only include reasonable matches
                aggregated[label].add(header)
    
    # Convert sets to sorted lists
    return {label: sorted(list(headers)) for label, headers in aggregated.items()}


def save_enriched_variations(
    aggregated_headers: Dict[str, List[str]],
    output_file: Path = Path('./training/header_variations_enriched.json')
):
    """Save enriched header variations to JSON file"""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(aggregated_headers, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ Saved enriched variations to {output_file}")
    
    # Print summary
    print("\n=== Summary of enriched headers ===")
    total_new = 0
    for label, headers in aggregated_headers.items():
        if headers:
            print(f"\n{label}: {len(headers)} unique headers")
            for h in headers[:5]:  # Show first 5
                print(f"  - {h}")
            if len(headers) > 5:
                print(f"  ... and {len(headers) - 5} more")
            total_new += len(headers)
    
    print(f"\nTotal new header variations: {total_new}")


def main():
    """Main extraction pipeline"""
    print("=== Extracting Real Headers from Datasets ===\n")
    
    data_dir = Path('./data')
    
    # Step 1: Extract and label headers
    results = extract_and_label_headers(data_dir)
    
    # Step 2: Aggregate by label
    aggregated = aggregate_headers_by_label(results)
    
    # Step 3: Save enriched variations
    save_enriched_variations(aggregated)
    
    print("\n=== Extraction Complete ===")
    print("Next steps:")
    print("1. Review header_variations_enriched.json")
    print("2. Run generate_dataset.py to create enriched training data")
    print("3. Train model with new dataset")


if __name__ == '__main__':
    main()
