#!/usr/bin/env python3
"""
Script de quantification ONNX int8 du modèle DistilBERT
Utilise torch.onnx et onnxruntime (sans optimum)
"""

import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

sys.path.append('/home/kevyn-odjo/Documents/Q-Sense')

from src.config import MODEL_PATH, TARGET_COLUMNS, MAX_SEQUENCE_LENGTH

def get_model_size(path: Path) -> float:
    """Calculate total size of model in MB"""
    if path.is_file():
        return os.path.getsize(path) / (1024 * 1024)
    total_size = 0
    for dirpath, dirnames, filenames in os.walk(path):
        for f in filenames:
            total_size += os.path.getsize(os.path.join(dirpath, f))
    return total_size / (1024 * 1024)

def quantize_onnx_int8():
    """Convert the fine-tuned model to ONNX with int8 quantization"""
    print("🔧 Quantification ONNX int8 du modèle DistilBERT")
    print("=" * 60)
    
    model_dir = Path(MODEL_PATH) / "qsense-column-mapper"
    
    if not model_dir.exists():
        print(f"❌ Model directory not found: {model_dir}")
        return False
    
    checkpoints = [d for d in model_dir.iterdir() if d.is_dir() and d.name.startswith('checkpoint-')]
    if checkpoints:
        source_dir = sorted(checkpoints, key=lambda x: int(x.name.split('-')[1]))[-1]
        print(f"📁 Using checkpoint: {source_dir}")
    else:
        source_dir = model_dir
        print(f"📁 Using model dir: {source_dir}")
    
    original_size = get_model_size(source_dir)
    print(f"📊 Original model size: {original_size:.2f} MB")
    
    # Load model and tokenizer
    print("\n📚 Chargement du modèle...")
    tokenizer = AutoTokenizer.from_pretrained(source_dir)
    model = AutoModelForSequenceClassification.from_pretrained(source_dir)
    model.eval()
    
    # Export to ONNX (float32)
    print("\n🔄 Export vers ONNX (format FP32)...")
    onnx_fp32_path = Path(MODEL_PATH) / "qsense-column-mapper-fp32.onnx"
    
    dummy_input = tokenizer(
        ["product name", "price", "description"],
        padding=True,
        truncation=True,
        max_length=MAX_SEQUENCE_LENGTH,
        return_tensors="pt"
    )
    
    torch.onnx.export(
        model,
        (dummy_input['input_ids'], dummy_input['attention_mask']),
        onnx_fp32_path,
        input_names=['input_ids', 'attention_mask'],
        output_names=['logits'],
        dynamic_axes={
            'input_ids': {0: 'batch_size', 1: 'sequence'},
            'attention_mask': {0: 'batch_size', 1: 'sequence'},
            'logits': {0: 'batch_size'}
        },
        opset_version=14,
        do_constant_folding=True
    )
    
    print(f"✅ Modèle ONNX FP32 exporté")
    
    # Quantize to int8 using ONNX Runtime
    print("\n🎯 Quantification vers int8...")
    from onnxruntime.quantization import quantize_dynamic, QuantType
    
    quantized_path = Path(MODEL_PATH) / "qsense-column-mapper-int8.onnx"
    
    quantize_dynamic(
        model_input=str(onnx_fp32_path),
        model_output=str(quantized_path),
        weight_type=QuantType.QInt8
    )
    
    # Remove intermediate FP32 model
    onnx_fp32_path.unlink()
    
    print(f"✅ Modèle ONNX int8 créé: {quantized_path}")
    
    # Calculate quantized size
    quantized_size = get_model_size(quantized_path)
    reduction = (1 - quantized_size / original_size) * 100
    
    print(f"\n📊 Résultats de la quantification:")
    print(f"  Taille originale: {original_size:.2f} MB")
    print(f"  Taille quantifiée: {quantized_size:.2f} MB")
    print(f"  Réduction: {reduction:.1f}%")
    
    # Save quantization info
    info = {
        "quantization": "ONNX int8",
        "original_size_mb": round(original_size, 2),
        "quantized_size_mb": round(quantized_size, 2),
        "reduction_percent": round(reduction, 1),
        "quantized_at": datetime.now().isoformat(),
        "target_columns": TARGET_COLUMNS
    }
    
    with open("/tmp/quantization_info.json", "w") as f:
        json.dump(info, f, indent=2)
    
    # Test the quantized model
    print("\n🧪 Test du modèle quantifié...")
    import onnxruntime as ort
    
    session = ort.InferenceSession(str(quantized_path), providers=['CPUExecutionProvider'])
    
    test_headers = ["product_name", "price", "description", "category"]
    inputs = tokenizer(test_headers, padding=True, truncation=True, return_tensors="np")
    
    ort_inputs = {
        'input_ids': inputs['input_ids'],
        'attention_mask': inputs['attention_mask']
    }
    
    start = time.time()
    for _ in range(100):
        ort_outputs = session.run(None, ort_inputs)
    elapsed = time.time() - start
    
    logits = ort_outputs[0]
    predictions = np.argmax(logits, axis=-1)
    
    print(f"  Test réussi sur {len(test_headers)} colonnes")
    print(f"  Prédictions: {predictions.tolist()}")
    print(f"  Temps moyen par inférence: {(elapsed/100)*1000:.2f} ms")
    
    print(f"\n✅ Modèle ONNX int8 prêt!")
    print(f"   Pour l'utiliser: mapper = ColumnMapper(use_onnx=True)")
    
    return True

if __name__ == "__main__":
    success = quantize_onnx_int8()
    sys.exit(0 if success else 1)
