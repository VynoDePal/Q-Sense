"""
Generate synthetic training dataset for column mapping
Creates variations of Excel column headers for each target field
"""
import json
import random
from pathlib import Path
from typing import List, Dict, Tuple

from datasets import Dataset

# Training examples for each target column
# Each tuple is (text, label)
HEADER_VARIATIONS = {
    'nom_produit': [
        'Nom du produit', 'Nom produit', 'Produit', 'Article', 'Désignation',
        'Designation', 'Libellé', 'Libelle', 'Description produit', 'Item',
        'Nom article', 'Produit name', 'Product name', 'Article name',
        'Désignation article', 'Libellé article', 'Intitulé', 'Intitule',
        'Nom', 'Produit', 'Article', 'Désignation produit'
    ],
    'description': [
        'Description', 'Détail', 'Detail', 'Informations', 'Notes',
        'Commentaire', 'Spécifications', 'Specifications', 'Caractéristiques',
        'Details', 'Description complète', 'Info', 'Remarque',
        'Description produit', 'Description article', 'Plus d\'infos'
    ],
    'prix_vente': [
        'Prix de vente', 'Prix vente', 'PV', 'P.V.', 'Prix TTC',
        'Tarif', 'Prix public', 'Prix unitaire', 'Montant vente',
        'Prix client', 'Tarif TTC', 'Prix final', 'Vente',
        'Prix de vente TTC', 'Tarif de vente', 'Montant TTC'
    ],
    'prix_achat': [
        'Prix d\'achat', 'Prix achat', 'PA', 'P.A.', 'Prix HT',
        'Coût', 'Cout', 'Coût d\'achat', 'Montant achat',
        'Prix fournisseur', 'Tarif d\'achat', 'Coût unitaire',
        'Achat', 'Prix d\'achat HT', 'Tarif HT', 'Montant HT'
    ],
    'marge': [
        'Marge', 'Profit', 'Bénéfice', 'Benefice', 'Gain',
        'Écart', 'Ecart', 'Marge brute', 'Marge nette',
        'Taux marge', 'Marge commerciale', 'Profit unitaire',
        'Contribution', 'Marge en €', 'Marge en %'
    ],
    'stock_minimum': [
        'Stock minimum', 'Stock min', 'Seuil', 'Alerte stock',
        'Min stock', 'Minimum', 'Qté min', 'Qte min',
        'Quantité minimum', 'Quantite minimum', 'Seuil alerte',
        'Stock d\'alerte', 'Niveau minimum', 'Seuil minimum'
    ],
    'rayon': [
        'Rayon', 'Catégorie', 'Categorie', 'Département', 'Departement',
        'Section', 'Famille', 'Type', 'Groupe', 'Classe',
        'Univers', 'Domaine', 'Zone', 'Rayon magasin',
        'Catégorie produit', 'Famille produit', 'Type article'
    ]
}

# Add some negative examples (unrelated headers)
NEGATIVE_EXAMPLES = [
    'Date', 'ID', 'Référence', 'Reference', 'Code', 'Numéro', 'Numero',
    'SKU', 'EAN', 'Barcode', 'Fournisseur', 'Supplier', 'Client',
    'Quantité', 'Quantite', 'Qte', 'Qté', 'Stock', 'Inventaire',
    'Entrée', 'Sortie', 'Commande', 'Commande', 'Facture',
    'TVA', 'Total', 'Sous-total', 'Remise', 'Promotion'
]


def load_enriched_variations(
    enriched_file: Path = Path('./training/header_variations_enriched.json')
) -> Dict[str, List[str]]:
    """
    Load enriched header variations from real datasets.
    
    Returns:
        Dict mapping label to list of header variations
    """
    if not enriched_file.exists():
        print(f"Enriched file not found: {enriched_file}")
        return {}
    
    try:
        with open(enriched_file, 'r', encoding='utf-8') as f:
            enriched = json.load(f)
        print(f"Loaded {sum(len(v) for v in enriched.values())} enriched variations")
        return enriched
    except Exception as e:
        print(f"Error loading enriched variations: {e}")
        return {}


def merge_variations(
    base_variations: Dict[str, List[str]],
    enriched_variations: Dict[str, List[str]]
) -> Dict[str, List[str]]:
    """
    Merge base and enriched variations, removing duplicates.
    
    Returns:
        Merged variations dict
    """
    merged = {}
    
    for label in base_variations.keys():
        base_set = set(base_variations[label])
        enriched_set = set(enriched_variations.get(label, []))
        
        # Combine and convert back to list
        all_variations = base_set | enriched_set
        merged[label] = list(all_variations)
        
        # Print stats
        new_count = len(all_variations) - len(base_set)
        if new_count > 0:
            print(f"  {label}: +{new_count} new variations (total: {len(all_variations)})")
    
    return merged


def generate_dataset(
    num_samples_per_class: int = 100,
    include_augmentation: bool = True,
    use_enriched: bool = True
) -> Dataset:
    """
    Generate synthetic training dataset
    
    Args:
        num_samples_per_class: Number of samples per target class
        include_augmentation: Whether to include augmented variations
        use_enriched: Whether to load and merge enriched variations from real datasets
        
    Returns:
        HuggingFace Dataset
    """
    texts = []
    labels = []
    
    # Load and merge enriched variations if available
    header_variations = HEADER_VARIATIONS.copy()
    if use_enriched:
        print("Loading enriched variations from real datasets...")
        enriched = load_enriched_variations()
        if enriched:
            header_variations = merge_variations(HEADER_VARIATIONS, enriched)
            print(f"Total variations after merge: {sum(len(v) for v in header_variations.values())}")
    
    label_map = {col: idx for idx, col in enumerate(header_variations.keys())}
    label_map['unknown'] = len(label_map)
    
    # Generate samples for each target column
    for target, variations in header_variations.items():
        label = label_map[target]
        
        # Use each variation multiple times with small changes
        for _ in range(num_samples_per_class // len(variations) + 1):
            for variation in variations:
                # Original
                texts.append(variation)
                labels.append(label)
                
                # Lowercase
                texts.append(variation.lower())
                labels.append(label)
                
                # Uppercase
                texts.append(variation.upper())
                labels.append(label)
                
                if include_augmentation:
                    # Add random whitespace
                    augmented = variation.replace(' ', '  ')
                    texts.append(augmented)
                    labels.append(label)
                    
                    # Add punctuation
                    texts.append(variation + ':')
                    labels.append(label)
                    texts.append('* ' + variation)
                    labels.append(label)
    
    # Add negative examples
    for example in NEGATIVE_EXAMPLES:
        texts.append(example)
        labels.append(label_map['unknown'])
        
        texts.append(example.lower())
        labels.append(label_map['unknown'])
    
    # Create dataset
    dataset = Dataset.from_dict({
        'text': texts,
        'label': labels
    })
    
    # Shuffle
    dataset = dataset.shuffle(seed=42)
    
    return dataset


def split_dataset(
    dataset: Dataset,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1
) -> Dict[str, Dataset]:
    """
    Split dataset into train/validation/test sets
    
    Returns:
        Dict with 'train', 'validation', 'test' datasets
    """
    total = len(dataset)
    train_size = int(total * train_ratio)
    val_size = int(total * val_ratio)
    
    train_dataset = dataset.select(range(train_size))
    val_dataset = dataset.select(range(train_size, train_size + val_size))
    test_dataset = dataset.select(range(train_size + val_size, total))
    
    return {
        'train': train_dataset,
        'validation': val_dataset,
        'test': test_dataset
    }


def save_dataset_splits(
    splits: Dict[str, Dataset],
    output_dir: str = './data/training'
):
    """Save dataset splits to disk"""
    from pathlib import Path
    import json
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    for split_name, dataset in splits.items():
        dataset.save_to_disk(output_path / split_name)
        
    # Save label mapping
    label_map = {col: idx for idx, col in enumerate(HEADER_VARIATIONS.keys())}
    label_map['unknown'] = len(label_map)
    
    with open(output_path / 'label_map.json', 'w') as f:
        json.dump(label_map, f, indent=2)
    
    print(f"Dataset saved to {output_dir}")
    print(f"  Train: {len(splits['train'])} samples")
    print(f"  Validation: {len(splits['validation'])} samples")
    print(f"  Test: {len(splits['test'])} samples")


if __name__ == '__main__':
    print("Generating synthetic training dataset...")
    
    # Generate dataset
    dataset = generate_dataset(num_samples_per_class=150)
    
    # Split
    splits = split_dataset(dataset)
    
    # Save
    save_dataset_splits(splits)
    
    print("\nDataset generation complete!")
