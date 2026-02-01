# Guide d'utilisation du modèle Q-Sense

Ce guide explique comment intégrer et utiliser le modèle de mapping de colonnes Q-Sense dans vos propres projets (web, mobile, desktop, etc.).

## 📦 Fichiers nécessaires

Pour utiliser le modèle, vous avez besoin de ces fichiers depuis le dossier `models/` :

```
models/
├── qsense-column-mapper-int8.onnx    # Modèle ONNX quantifié (64 MB)
├── tokenizer_config.json              # Configuration tokenizer
├── vocab.txt                          # Vocabulaire DistilBERT
├── config.json                        # Configuration modèle
└── special_tokens_map.json            # Tokens spéciaux
```

## 🌐 Utilisation via l'API REST

La méthode la plus simple est d'utiliser l'API Q-Sense.

### Exemple en JavaScript (React/Vue/Angular)

```javascript
// upload.js
async function uploadAndProcessExcel(file) {
  const formData = new FormData();
  formData.append('file', file);

  // 1. Upload
  const uploadRes = await fetch('http://localhost:8000/upload', {
    method: 'POST',
    body: formData
  });
  const { task_id } = await uploadRes.json();

  // 2. Traiter
  const processRes = await fetch(`http://localhost:8000/process/${task_id}`, {
    method: 'POST'
  });
  const result = await processRes.json();

  return result;
}

// Utilisation
const handleFileUpload = async (event) => {
  const file = event.target.files[0];
  const result = await uploadAndProcessExcel(file);
  
  console.log(`${result.valid_rows} produits extraits`);
  console.log(result.products);
};
```

### Exemple en Python (Backend)

```python
import requests

def extract_from_excel(file_path):
    with open(file_path, 'rb') as f:
        # Upload
        upload_res = requests.post(
            'http://localhost:8000/upload',
            files={'file': f}
        )
        task_id = upload_res.json()['task_id']
        
        # Process
        process_res = requests.post(f'http://localhost:8000/process/{task_id}')
        return process_res.json()

# Utilisation
result = extract_from_excel('produits.xlsx')
for product in result['products']:
    print(product['nom_produit'], product['prix_vente'])
```

### Exemple en Mobile (React Native)

```javascript
// api.js
import { Platform } from 'react-native';

const API_URL = 'http://VOTRE_IP:8000'; // ou domaine en production

export const uploadExcel = async (uri, filename) => {
  const formData = new FormData();
  
  formData.append('file', {
    uri: Platform.OS === 'android' ? uri : uri.replace('file://', ''),
    type: 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
    name: filename
  });

  const response = await fetch(`${API_URL}/upload`, {
    method: 'POST',
    headers: {
      'Content-Type': 'multipart/form-data',
    },
    body: formData
  });

  return response.json();
};
```

## 🐍 Utilisation directe en Python

Si vous voulez intégrer le modèle directement dans votre application Python.

### Installation

```bash
pip install transformers onnxruntime numpy
```

### Utilisation basique

```python
from transformers import DistilBertTokenizer
import onnxruntime as ort
import numpy as np

class QSenseColumnMapper:
    def __init__(self, model_dir='./models'):
        # Charger tokenizer
        self.tokenizer = DistilBertTokenizer.from_pretrained(model_dir)
        
        # Charger modèle ONNX
        model_path = f"{model_dir}/qsense-column-mapper-int8.onnx"
        self.session = ort.InferenceSession(
            model_path,
            providers=['CPUExecutionProvider']
        )
        
        # Labels
        self.labels = [
            'nom_produit', 'description', 'prix_vente', 
            'prix_achat', 'marge', 'stock_minimum', 'rayon', 'unknown'
        ]
    
    def predict(self, headers):
        """Mapper les colonnes"""
        # Tokenizer
        inputs = self.tokenizer(
            headers,
            padding=True,
            truncation=True,
            max_length=32,
            return_tensors='np'
        )
        
        # Inférence
        outputs = self.session.run(None, {
            'input_ids': inputs['input_ids'],
            'attention_mask': inputs['attention_mask']
        })
        
        # Décoder résultats
        logits = outputs[0]
        probs = self._softmax(logits)
        predictions = np.argmax(probs, axis=-1)
        confidences = np.max(probs, axis=-1)
        
        return [
            (self.labels[pred], float(conf))
            for pred, conf in zip(predictions, confidences)
        ]
    
    def _softmax(self, x):
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

# Utilisation
mapper = QSenseColumnMapper('./models')
headers = ['Product Name', 'Price', 'Category']
results = mapper.predict(headers)

for header, (label, conf) in zip(headers, results):
    print(f"{header} → {label} ({conf:.2%})")
```

## ⚡ Utilisation avec ONNX Runtime Web (Navigateur)

Pour exécuter le modèle directement dans le navigateur sans backend.

### Installation

```bash
npm install onnxruntime-web
```

### Exemple React

```javascript
// QSenseMapper.js
import * as ort from 'onnxruntime-web';

class QSenseMapper {
  constructor() {
    this.session = null;
    this.labels = [
      'nom_produit', 'description', 'prix_vente',
      'prix_achat', 'marge', 'stock_minimum', 'rayon', 'unknown'
    ];
  }

  async init(modelPath) {
    this.session = await ort.InferenceSession.create(modelPath);
  }

  async predict(headers) {
    // Note: Vous devez implémenter le tokenizer
    // ou utiliser une librairie comme tokenizers.js
    
    const inputIds = await this.tokenize(headers);
    
    const outputs = await this.session.run({
      input_ids: inputIds,
      attention_mask: attentionMask
    });

    return this.decodeOutputs(outputs);
  }
}

export default QSenseMapper;
```

> **Note** : L'utilisation dans le navigateur nécessite une implémentation du tokenizer DistilBERT en JavaScript.

## 🏗️ Intégration dans différents frameworks

### Django

```python
# views.py
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from src.models import ColumnMapper

mapper = ColumnMapper(use_onnx=True)

@csrf_exempt
def extract_excel(request):
    if request.method == 'POST' and request.FILES.get('file'):
        # Traitement...
        df = pd.read_excel(request.FILES['file'])
        mapping = mapper.map_columns(df.columns.tolist())
        
        return JsonResponse({
            'mapping': mapping,
            'data': extracted_data
        })
```

### Flask

```python
# app.py
from flask import Flask, request, jsonify
from src.models import ColumnMapper

app = Flask(__name__)
mapper = ColumnMapper(use_onnx=True)

@app.route('/extract', methods=['POST'])
def extract():
    file = request.files['file']
    df = pd.read_excel(file)
    mapping = mapper.map_columns(df.columns.tolist())
    
    return jsonify({'mapping': mapping})

if __name__ == '__main__':
    app.run(debug=True)
```

### Express.js (Node.js)

```javascript
// server.js
const express = require('express');
const multer = require('multer');
const axios = require('axios');

const app = express();
const upload = multer({ dest: 'uploads/' });

// Proxy vers l'API Python
app.post('/extract', upload.single('file'), async (req, res) => {
  try {
    const formData = new FormData();
    formData.append('file', req.file.buffer, req.file.originalname);
    
    const uploadRes = await axios.post(
      'http://localhost:8000/upload',
      formData
    );
    
    const processRes = await axios.post(
      `http://localhost:8000/process/${uploadRes.data.task_id}`
    );
    
    res.json(processRes.data);
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.listen(3000);
```

## 📱 Intégration Mobile

### Flutter

```dart
// api_service.dart
import 'package:http/http.dart' as http;
import 'dart:convert';
import 'dart:io';

class QSenseApi {
  final String baseUrl = 'http://VOTRE_IP:8000';

  Future<Map<String, dynamic>> uploadFile(File file) async {
    var request = http.MultipartRequest(
      'POST',
      Uri.parse('$baseUrl/upload'),
    );
    
    request.files.add(await http.MultipartFile.fromPath('file', file.path));
    
    var response = await request.send();
    var responseData = await response.stream.bytesToString();
    
    return json.decode(responseData);
  }
}
```

### Swift (iOS)

```swift
// APIService.swift
import Foundation

class QSenseAPI {
    let baseURL = "http://VOTRE_IP:8000"
    
    func uploadFile(fileURL: URL, completion: @escaping (Result<String, Error>) -> Void) {
        let url = URL(string: "\(baseURL)/upload")!
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        
        let boundary = UUID().uuidString
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        
        var body = Data()
        // ... construction multipart
        
        request.httpBody = body
        
        URLSession.shared.dataTask(with: request) { data, response, error in
            // Handle response
        }.resume()
    }
}
```

## 🔧 Personnalisation

### Modifier les labels cibles

```python
# config.py
TARGET_COLUMNS = [
    "nom_produit",
    "description", 
    "prix_vente",
    "prix_achat",
    # Ajoutez vos propres champs
]
```

### Ajuster le seuil de confiance

```python
# Plus strict (meilleure précision)
mapping = mapper.map_columns(headers, confidence_threshold=0.9)

# Plus permissif (plus de mappings)
mapping = mapper.map_columns(headers, confidence_threshold=0.5)
```

## 📊 Performance par plateforme

| Plateforme | Latence | Mémoire | Notes |
|------------|---------|---------|-------|
| API REST | Réseau | ~200MB serveur | Recommandé |
| Python local | ~1ms/col | ~200MB | Desktop/Server |
| ONNX Web | ~5ms/col | ~100MB | Navigateur |
| Mobile (API) | Réseau | N/A | Recommandé |

## 🚨 Bonnes pratiques

1. **Cachez le modèle** : Ne chargez pas le modèle à chaque requête
2. **Utilisez l'API** : Pour mobile/web, privilégiez l'API REST
3. **Gérez les erreurs** : Vérifiez la confiance des prédictions
4. **Validez les données** : Toujours valider les données extraites

## 📚 Ressources

- [ONNX Runtime](https://onnxruntime.ai/)
- [Transformers.js](https://huggingface.co/docs/transformers.js)
- [FastAPI](https://fastapi.tiangolo.com/)

## 💡 Exemple complet : Pipeline d'extraction

```python
# extraction_pipeline.py
from src.models import ColumnMapper
from src.extractors import ExcelExtractor
from src.processors import DataValidator, DataTransformer
import pandas as pd

class ExcelExtractionPipeline:
    def __init__(self):
        self.mapper = ColumnMapper(use_onnx=True)
        self.extractor = ExcelExtractor()
        self.validator = DataValidator()
        self.transformer = DataTransformer()
    
    def process(self, file_path):
        # 1. Lire Excel
        df = pd.read_excel(file_path)
        
        # 2. Mapper colonnes
        mapping = self.mapper.map_columns(df.columns.tolist())
        
        # 3. Extraire données
        field_to_column = {
            target: col for col, (target, _) in mapping.items()
            if target != 'unknown'
        }
        
        raw_data = []
        for _, row in df.iterrows():
            row_data = {
                target: row.get(source)
                for target, source in field_to_column.items()
            }
            raw_data.append(row_data)
        
        # 4. Transformer et valider
        transformed = self.transformer.transform_batch(raw_data)
        valid, invalid, errors = self.validator.validate_batch(transformed)
        
        return {
            'valid_products': valid,
            'invalid_count': invalid,
            'errors': errors,
            'mapping': mapping
        }

# Utilisation
pipeline = ExcelExtractionPipeline()
result = pipeline.process('produits.xlsx')
print(f"{result['valid_products']} produits valides")
```
