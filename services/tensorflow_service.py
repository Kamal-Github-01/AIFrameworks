import tensorflow as tf
import numpy as np
import asyncio
from typing import Dict, Any, List
import json
import logging
from datetime import datetime

from config import MODEL_CONFIGS
from services.monitoring import MonitoringService
from services.model_registry import ModelRegistry

logger = logging.getLogger(__name__)

class TensorFlowService:
    def __init__(self, model_registry: ModelRegistry, monitoring: MonitoringService):
        self.model_registry = model_registry
        self.monitoring = monitoring
        self.config = MODEL_CONFIGS['tensorflow']
        
    async def train_model(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Train a TensorFlow model with comprehensive monitoring"""
        try:
            # Extract training parameters
            model_config = data.get('model_config', {})
            training_data = data.get('training_data', {})
            validation_data = data.get('validation_data', {})
            
            # Start monitoring
            training_id = self.monitoring.start_training_job(
                framework="tensorflow",
                config=model_config
            )
            
            # Prepare data
            x_train = np.array(training_data.get('x', []))
            y_train = np.array(training_data.get('y', []))
            x_val = np.array(validation_data.get('x', []))
            y_val = np.array(validation_data.get('y', []))
            
            # Build model
            model = self._build_model(model_config)
            
            # Compile model
            model.compile(
                optimizer=model_config.get('optimizer', 'adam'),
                loss=model_config.get('loss', 'sparse_categorical_crossentropy'),
                metrics=model_config.get('metrics', ['accuracy'])
            )
            
            # Train model
            history = await asyncio.to_thread(
                model.fit,
                x_train, y_train,
                epochs=model_config.get('epochs', 10),
                batch_size=model_config.get('batch_size', self.config['default_batch_size']),
                validation_data=(x_val, y_val) if len(x_val) > 0 else None,
                verbose=model_config.get('verbose', 0)
            )
            
            # Save model
            model_path = f"models/tensorflow/{training_id}"
            model.save(model_path)
            
            # Register model
            model_info = {
                'framework': 'tensorflow',
                'model_path': model_path,
                'training_id': training_id,
                'metrics': history.history,
                'config': model_config
            }
            
            await self.model_registry.register_model(model_info)
            
            # Log training completion
            self.monitoring.complete_training_job(training_id, history.history)
            
            return {
                'success': True,
                'training_id': training_id,
                'model_path': model_path,
                'metrics': history.history,
                'model_summary': self._get_model_summary(model)
            }
            
        except Exception as e:
            logger.error(f"TensorFlow training error: {str(e)}")
            raise
    
    async def predict(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Make predictions using a trained TensorFlow model"""
        try:
            model_id = data.get('model_id')
            input_data = np.array(data.get('input_data', []))
            
            # Load model
            model = await self.model_registry.load_model(model_id)
            
            if model is None:
                raise ValueError(f"Model {model_id} not found")
            
            # Make prediction
            predictions = await asyncio.to_thread(
                model.predict,
                input_data,
                batch_size=self.config['default_batch_size']
            )
            
            # Log prediction
            self.monitoring.log_prediction(
                model_id=model_id,
                input_shape=input_data.shape,
                output_shape=predictions.shape
            )
            
            return {
                'success': True,
                'predictions': predictions.tolist(),
                'model_id': model_id,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"TensorFlow prediction error: {str(e)}")
            raise
    
    def _build_model(self, config: Dict[str, Any]) -> tf.keras.Model:
        """Build TensorFlow model based on configuration"""
        layers = config.get('layers', [
            {'type': 'Dense', 'units': 128, 'activation': 'relu'},
            {'type': 'Dropout', 'rate': 0.2},
            {'type': 'Dense', 'units': 64, 'activation': 'relu'},
            {'type': 'Dropout', 'rate': 0.2},
            {'type': 'Dense', 'units': 10, 'activation': 'softmax'}
        ])
        
        model = tf.keras.Sequential()
        
        for layer_config in layers:
            layer_type = layer_config.get('type')
            params = {k: v for k, v in layer_config.items() if k != 'type'}
            
            if layer_type == 'Dense':
                model.add(tf.keras.layers.Dense(**params))
            elif layer_type == 'Dropout':
                model.add(tf.keras.layers.Dropout(**params))
            elif layer_type == 'Conv2D':
                model.add(tf.keras.layers.Conv2D(**params))
            elif layer_type == 'MaxPooling2D':
                model.add(tf.keras.layers.MaxPooling2D(**params))
            elif layer_type == 'Flatten':
                model.add(tf.keras.layers.Flatten(**params))
            elif layer_type == 'LSTM':
                model.add(tf.keras.layers.LSTM(**params))
            elif layer_type == 'Embedding':
                model.add(tf.keras.layers.Embedding(**params))
        
        return model
    
    def _get_model_summary(self, model: tf.keras.Model) -> str:
        """Get model summary as string"""
        string_list = []
        model.summary(print_fn=lambda x: string_list.append(x))
        return "\n".join(string_list)
    
    async def train_model_async(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Async wrapper for training"""
        return await self.train_model(data)
    
    async def predict_async(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Async wrapper for prediction"""
        return await self.predict(data)