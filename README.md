# Q-Sense

**Extraction intelligente de données produits à partir de fichiers Excel**

Q-Sense est une solution complète d'extraction automatique de données produits à partir de fichiers Excel. Elle utilise l'IA (DistilBERT) pour mapper automatiquement les colonnes et extraire les informations structurées.

## 🚀 Fonctionnalités

- **📊 Extraction Excel** : Support des formats .xlsx, .xls, .csv
- **🤖 Mapping IA** : DistilBERT fine-tuné pour mapper les colonnes automatiquement
- **⚡ Inférence rapide** : Modèle ONNX int8 quantifié (~1ms/colonne)
- **🔄 Résolution de conflits** : Gestion intelligente des colonnes multiples
- **✅ Validation de données** : Validation métier intégrée
- **🗄️ Base de données** : Stockage SQL avec SQLAlchemy
- **📱 API REST** : FastAPI pour intégration mobile/web

## 🏗️ Architecture

```
Q-Sense/
├── src/
│   ├── api/
│   │   └── main.py              # FastAPI application
│   ├── models/
│   │   ├── column_mapper.py     # DistilBERT mapping
│   │   ├── conflict_resolver.py # Résolution conflits
│   │   └── onnx_runner.py       # Runner ONNX
│   ├── extractors/
│   │   └── excel_extractor.py   # Extraction Excel
│   ├── processors/
│   │   └── data_validator.py    # Validation métier
│   ├── database/
│   │   ├── models.py            # Modèles SQLAlchemy
│   │   └── repository.py        # Repositories
│   └── config.py                # Configuration
├── training/                     # Scripts d'entraînement
├── models/                       # Modèles ML
└── data/                         # Données
```

## 📋 Prérequis

- Python 3.11+
- 4GB RAM minimum (8GB recommandé)
- 500MB d'espace disque pour les modèles

## 🛠️ Installation

### 1. Cloner le repository

```bash
git clone https://github.com/votre-org/q-sense.git
cd q-sense
```

### 2. Créer l'environnement virtuel

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
pip install -r requirements-train.txt  # Pour l'entraînement
```

### 4. Configuration

Créer un fichier `.env` :

```env
MODEL_PATH=./models
DATABASE_URL=sqlite:///./q-sense.db
UPLOAD_DIR=./uploads
API_HOST=0.0.0.0
API_PORT=8000
```

### 5. Initialiser la base de données

```bash
python -c "from src.database import init_database; init_database()"
```

## 🚀 Utilisation

### Démarrer l'API

```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

Documentation API : http://localhost:8000/docs

### Utiliser le ColumnMapper

```python
from src.models import ColumnMapper

# Charger le modèle ONNX int8 (recommandé)
mapper = ColumnMapper(use_onnx=True, use_conflict_resolver=True)

# Mapper les colonnes
headers = ["Product Name", "Price", "Description", "Category"]
mapping = mapper.map_columns(headers)

print(mapping)
# {
#   'Product Name': ('nom_produit', 0.99),
#   'Price': ('prix_vente', 0.98),
#   'Description': ('description', 0.95),
#   'Category': ('rayon', 0.92)
# }
```

## 🔌 Endpoints API

### Health Check
```http
GET /health
```

### Upload fichier
```http
POST /upload
Content-Type: multipart/form-data

file: <fichier.xlsx>
```

**Réponse :**
```json
{
  "task_id": "abc123",
  "status": "pending",
  "progress": 0
}
```

### Traiter le fichier
```http
POST /process/{task_id}
```

**Réponse :**
```json
{
  "task_id": "abc123",
  "total_rows": 100,
  "valid_rows": 95,
  "invalid_rows": 5,
  "products": [...],
  "errors": [...]
}
```

### Vérifier le statut
```http
GET /status/{task_id}
```

### Lister les produits
```http
GET /products?skip=0&limit=100&rayon=Electronique
```

## 🧠 Modèle ML

### DistilBERT Fine-tuné

- **Base** : distilbert-base-uncased
- **Tâche** : Classification multi-label (8 classes)
- **Labels** : nom_produit, description, prix_vente, prix_achat, marge, stock_minimum, rayon, unknown

### Quantification ONNX int8

- **Taille** : 64 MB (vs 766 MB original)
- **Réduction** : 91.6%
- **Vitesse** : ~1ms par colonne
- **Précision** : Maintenue (>94%)

### Champs cibles (TARGET_COLUMNS)

| Champ | Description | Type |
|-------|-------------|------|
| `nom_produit` | Nom du produit | Texte |
| `description` | Description | Texte |
| `prix_vente` | Prix de vente | Numérique |
| `prix_achat` | Prix d'achat | Numérique |
| `marge` | Marge bénéficiaire | Numérique |
| `stock_minimum` | Stock minimum | Entier |
| `rayon` | Catégorie/rayon | Texte |

## 🎓 Entraînement

### Générer le dataset

```bash
python training/generate_dataset.py
```

### Entraîner le modèle

```bash
python training/train_column_mapper.py
```

### Quantifier en ONNX int8

```bash
python training/quantize_onnx_int8.py
```

## 🐳 Docker

### Construction

```bash
docker-compose up --build
```

### Utilisation

```bash
# Démarrer
docker-compose up -d

# Logs
docker-compose logs -f

# Arrêter
docker-compose down
```

## 🧪 Tests

```bash
# Tests unitaires
pytest tests/

# Test avec un fichier
python -c "
from src.models import ColumnMapper
mapper = ColumnMapper(use_onnx=True)
mapping = mapper.map_columns(['product_name', 'price', 'category'])
print(mapping)
"
```

## 📊 Performance

| Métrique | Valeur |
|----------|--------|
| Temps d'inférence | ~1ms/colonne |
| Taille modèle ONNX | 64 MB |
| Précision mapping | >94% |
| RAM utilisée | ~200 MB |

## 🔧 Configuration avancée

### Variables d'environnement

| Variable | Défaut | Description |
|----------|--------|-------------|
| `MODEL_PATH` | ./models | Chemin modèles ML |
| `DATABASE_URL` | sqlite:///q-sense.db | URL base de données |
| `CONFIDENCE_THRESHOLD` | 0.8 | Seuil confiance mapping |
| `MAX_SEQUENCE_LENGTH` | 32 | Longueur max séquence |
| `API_HOST` | 0.0.0.0 | Host API |
| `API_PORT` | 8000 | Port API |

### Seuil de confiance

```python
# Augmenter la précision (moins de faux positifs)
mapping = mapper.map_columns(headers, confidence_threshold=0.9)

# Plus permissif (plus de mappings)
mapping = mapper.map_columns(headers, confidence_threshold=0.6)
```

## 📝 Licence

MIT License - voir [LICENSE](LICENSE)

## 👥 Auteurs

- **VynoDePal** - Développement initial

## 🙏 Remerciements

- Hugging Face pour Transformers
- Microsoft pour ONNX Runtime
- FastAPI team
