"""
ONNX Runtime Runner for optimized CPU inference
"""
import logging
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np

logger = logging.getLogger(__name__)


class ONNXRunner:
    """Optimized ONNX inference for CPU"""
    
    def __init__(self, model_path: Path, providers: Optional[List[str]] = None):
        """
        Initialize ONNX Runtime session
        
        Args:
            model_path: Path to .onnx model file
            providers: List of execution providers (default: CPU only)
        """
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError("onnxruntime is required. Install with: pip install onnxruntime")
        
        self.model_path = model_path
        self.providers = providers or ['CPUExecutionProvider']
        
        # Session options for optimization
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = 2  # Match our CPU constraint
        sess_options.inter_op_num_threads = 2
        
        # Enable memory optimization
        sess_options.enable_mem_pattern = True
        sess_options.enable_cpu_mem_arena = True
        
        logger.info(f"Loading ONNX model from {model_path}")
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options,
            providers=self.providers
        )
        
        # Get input/output info
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_names = [out.name for out in self.session.get_outputs()]
        
        logger.info(f"ONNX model loaded. Inputs: {self.input_names}, Outputs: {self.output_names}")

    def predict(self, input_ids: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
        """
        Run inference
        
        Args:
            input_ids: Token IDs array [batch_size, seq_len]
            attention_mask: Attention mask array [batch_size, seq_len]
            
        Returns:
            Logits array [batch_size, num_labels]
        """
        ort_inputs = {
            'input_ids': input_ids,
            'attention_mask': attention_mask
        }
        
        ort_outputs = self.session.run(self.output_names, ort_inputs)
        return ort_outputs[0]  # Return logits

    def predict_batch(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        batch_size: int = 32
    ) -> np.ndarray:
        """
        Run inference in batches for memory efficiency
        
        Args:
            input_ids: Token IDs array
            attention_mask: Attention mask array
            batch_size: Batch size for processing
            
        Returns:
            Concatenated logits
        """
        all_logits = []
        total_samples = input_ids.shape[0]
        
        for i in range(0, total_samples, batch_size):
            batch_input_ids = input_ids[i:i + batch_size]
            batch_attention_mask = attention_mask[i:i + batch_size]
            
            batch_logits = self.predict(batch_input_ids, batch_attention_mask)
            all_logits.append(batch_logits)
        
        return np.concatenate(all_logits, axis=0)

    @staticmethod
    def softmax(logits: np.ndarray) -> np.ndarray:
        """Compute softmax probabilities"""
        exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        return exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)

    def get_predictions(self, logits: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get predictions and confidences from logits
        
        Returns:
            Tuple of (predictions, confidences)
        """
        probs = self.softmax(logits)
        predictions = np.argmax(probs, axis=-1)
        confidences = np.max(probs, axis=-1)
        return predictions, confidences


def quantize_model(input_path: Path, output_path: Path) -> bool:
    """
    Quantize ONNX model to INT8 for smaller size and faster inference
    
    Args:
        input_path: Path to FP32 ONNX model
        output_path: Path to save INT8 quantized model
        
    Returns:
        True if successful
    """
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        
        logger.info(f"Quantizing model: {input_path} -> {output_path}")
        
        quantize_dynamic(
            model_input=str(input_path),
            model_output=str(output_path),
            weight_type=QuantType.QInt8,
            optimize_model=True
        )
        
        logger.info("Quantization complete")
        return True
        
    except Exception as e:
        logger.error(f"Quantization failed: {e}")
        return False
