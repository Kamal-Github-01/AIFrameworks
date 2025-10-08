import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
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

class PyTorchService:
    def __init__(self, model_registry: ModelRegistry, monitoring: MonitoringService):
        self.model_registry = model_registry
        self.monitoring = monitoring
        self.config = MODEL_CONFIGS['pytorch']
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    async def train_model(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Train a PyTorch model with comprehensive monitoring"""
        try:
            model_config = data.get('model_config', {})
            training_data = data.get('training_data', {})
            validation_data = data.get('validation_data', {})
            
            # Start monitoring
            training_id = self.monitoring.start_training_job(
                framework="pytorch",
                config=model_config
            )
            
            # Prepare data
            x_train = torch.FloatTensor(training_data.get('x', []))
            y_train = torch.LongTensor(training_data.get('y', []))
            x_val = torch.FloatTensor(validation_data.get('x', []))
            y_val = torch.LongTensor(validation_data.get('y', []))
            
            # Create datasets and loaders
            train_dataset = TensorDataset(x_train, y_train)
            train_loader = DataLoader(
                train_dataset,
                batch_size=model_config.get('batch_size', self.config['default_batch_size']),
                shuffle=True
            )
            
            # Build model
            model = self._build_model(model_config)
            model.to(self.device)
            
            # Setup training
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(
                model.parameters(),
                lr=model_config.get('learning_rate', 0.001)
            )
            
            # Training loop
            num_epochs = model_config.get('epochs', 10)
            history = {'loss': [], 'accuracy': [], 'val_loss': [], 'val_accuracy': []}
            
            for epoch in range(num_epochs):
                model.train()
                epoch_loss = 0
                correct = 0
                total = 0
                
                for batch_x, batch_y in train_loader:
                    batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                    
                    optimizer.zero_grad()
                    outputs = model(batch_x)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    optimizer.step()
                    
                    epoch_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    total += batch_y.size(0)
                    correct += (predicted == batch_y).sum().item()
                
                epoch_acc = correct / total
                epoch_loss = epoch_loss / len(train_loader)
                
                history['loss'].append(epoch_loss)
                history['accuracy'].append(epoch_acc)
                
                # Validation
                if len(x_val) > 0:
                    val_loss, val_acc = self._evaluate(model, criterion, x_val, y_val)
                    history['val_loss'].append(val_loss)
                    history['val_accuracy'].append(val_acc)
                
                # Update monitoring
                self.monitoring.update_training_progress(
                    training_id,
                    epoch + 1,
                    num_epochs,
                    {'loss': epoch_loss, 'accuracy': epoch_acc}
                )
            
            # Save model
            model_path = f"models/pytorch/{training_id}.pt"
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'config': model_config,
                'history': history
            }, model_path)
            
            # Register model
            model_info = {
                'framework': 'pytorch',
                'model_path': model_path,
                'training_id': training_id,
                'metrics': history,
                'config': model_config,
                'device': str(self.device)
            }
            
            await self.model_registry.register_model(model_info)
            
            # Complete training
            self.monitoring.complete_training_job(training_id, history)
            
            return {
                'success': True,
                'training_id': training_id,
                'model_path': model_path,
                'metrics': history,
                'device': str(self.device)
            }
            
        except Exception as e:
            logger.error(f"PyTorch training error: {str(e)}")
            raise
    
    async def predict(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Make predictions using a trained PyTorch model"""
        try:
            model_id = data.get('model_id')
            input_data = torch.FloatTensor(data.get('input_data', []))
            
            # Load model
            model_info = await self.model_registry.get_model_info(model_id)
            if not model_info:
                raise ValueError(f"Model {model_id} not found")
            
            checkpoint = torch.load(model_info['model_path'], map_location=self.device)
            model = self._build_model(checkpoint['config'])
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(self.device)
            model.eval()
            
            # Make prediction
            with torch.no_grad():
                input_data = input_data.to(self.device)
                outputs = model(input_data)
                predictions = torch.softmax(outputs, dim=1)
                predicted_classes = torch.argmax(predictions, dim=1)
            
            # Log prediction
            self.monitoring.log_prediction(
                model_id=model_id,
                input_shape=input_data.shape,
                output_shape=predictions.shape
            )
            
            return {
                'success': True,
                'predictions': predictions.cpu().numpy().tolist(),
                'predicted_classes': predicted_classes.cpu().numpy().tolist(),
                'model_id': model_id,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"PyTorch prediction error: {str(e)}")
            raise
    
    def _build_model(self, config: Dict[str, Any]) -> nn.Module:
        """Build PyTorch model based on configuration"""
        layers = config.get('layers', [
            {'type': 'Linear', 'in_features': 20, 'out_features': 64},
            {'type': 'ReLU'},
            {'type': 'Dropout', 'p': 0.3},
            {'type': 'Linear', 'in_features': 64, 'out_features': 32},
            {'type': 'ReLU'},
            {'type': 'Dropout', 'p': 0.3},
            {'type': 'Linear', 'in_features': 32, 'out_features': 3}
        ])
        
        model_layers = []
        
        for layer_config in layers:
            layer_type = layer_config.get('type')
            params = {k: v for k, v in layer_config.items() if k != 'type'}
            
            if layer_type == 'Linear':
                model_layers.append(nn.Linear(**params))
            elif layer_type == 'ReLU':
                model_layers.append(nn.ReLU())
            elif layer_type == 'Dropout':
                model_layers.append(nn.Dropout(**params))
            elif layer_type == 'Conv2d':
                model_layers.append(nn.Conv2d(**params))
            elif layer_type == 'MaxPool2d':
                model_layers.append(nn.MaxPool2d(**params))
            elif layer_type == 'Flatten':
                model_layers.append(nn.Flatten())
            elif layer_type == 'LSTM':
                model_layers.append(nn.LSTM(**params))
            elif layer_type == 'Embedding':
                model_layers.append(nn.Embedding(**params))
        
        return nn.Sequential(*model_layers)
    
    def _evaluate(self, model: nn.Module, criterion, x_val: torch.Tensor, y_val: torch.Tensor):
        """Evaluate model on validation data"""
        model.eval()
        with torch.no_grad():
            x_val, y_val = x_val.to(self.device), y_val.to(self.device)
            outputs = model(x_val)
            loss = criterion(outputs, y_val)
            _, predicted = torch.max(outputs.data, 1)
            accuracy = (predicted == y_val).sum().item() / y_val.size(0)
        return loss.item(), accuracy
    
    async def train_model_async(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Async wrapper for training"""
        return await self.train_model(data)
    
    async def predict_async(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Async wrapper for prediction"""
        return await self.predict(data)