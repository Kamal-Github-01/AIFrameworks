from transformers import (
    pipeline, AutoTokenizer, AutoModelForSequenceClassification,
    AutoModelForQuestionAnswering, AutoModelForCausalLM, AutoConfig
)
import torch
from typing import Dict, Any, List
import asyncio
import json
import logging
from datetime import datetime

from config import MODEL_CONFIGS
from services.monitoring import MonitoringService
from services.model_registry import ModelRegistry

logger = logging.getLogger(__name__)

class HuggingFaceService:
    def __init__(self, model_registry: ModelRegistry, monitoring: MonitoringService):
        self.model_registry = model_registry
        self.monitoring = monitoring
        self.config = MODEL_CONFIGS['huggingface']
        self.pipelines = {}
        self.models = {}
    
    async def analyze_text(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Perform text analysis using Hugging Face models"""
        try:
            task = data.get('task', 'sentiment-analysis')
            texts = data.get('texts', [])
            model_name = data.get('model_name')
            
            if not texts:
                raise ValueError("No texts provided for analysis")
            
            # Get or create pipeline
            pipeline_key = f"{task}_{model_name or 'default'}"
            if pipeline_key not in self.pipelines:
                self.pipelines[pipeline_key] = pipeline(
                    task,
                    model=model_name,
                    device=0 if torch.cuda.is_available() else -1
                )
            
            hf_pipeline = self.pipelines[pipeline_key]
            
            # Perform analysis
            results = await asyncio.to_thread(
                hf_pipeline,
                texts,
                batch_size=data.get('batch_size', 8),
                truncation=True,
                max_length=data.get('max_length', self.config['default_max_length'])
            )
            
            # Log analysis
            self.monitoring.log_text_analysis(
                task=task,
                model_name=model_name or 'default',
                num_texts=len(texts),
                results=results
            )
            
            return {
                'success': True,
                'task': task,
                'model': model_name,
                'results': results,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"HuggingFace analysis error: {str(e)}")
            raise
    
    async def generate_text(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate text using Hugging Face models"""
        try:
            prompt = data.get('prompt', '')
            model_name = data.get('model_name', 'gpt2')
            max_length = data.get('max_length', 100)
            temperature = data.get('temperature', 0.7)
            
            if not prompt:
                raise ValueError("No prompt provided for generation")
            
            # Get or create pipeline
            pipeline_key = f"text-generation_{model_name}"
            if pipeline_key not in self.pipelines:
                self.pipelines[pipeline_key] = pipeline(
                    "text-generation",
                    model=model_name,
                    device=0 if torch.cuda.is_available() else -1
                )
            
            hf_pipeline = self.pipelines[pipeline_key]
            
            # Generate text
            results = await asyncio.to_thread(
                hf_pipeline,
                prompt,
                max_length=max_length,
                num_return_sequences=data.get('num_sequences', 1),
                temperature=temperature,
                do_sample=True,
                pad_token_id=hf_pipeline.tokenizer.eos_token_id
            )
            
            generated_texts = [result['generated_text'] for result in results]
            
            # Log generation
            self.monitoring.log_text_generation(
                model_name=model_name,
                prompt_length=len(prompt),
                generated_length=sum(len(text) for text in generated_texts),
                temperature=temperature
            )
            
            return {
                'success': True,
                'model': model_name,
                'prompt': prompt,
                'generated_texts': generated_texts,
                'temperature': temperature,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"HuggingFace generation error: {str(e)}")
            raise
    
    async def question_answering(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Perform question answering"""
        try:
            question = data.get('question', '')
            context = data.get('context', '')
            model_name = data.get('model_name', 'distilbert-base-cased-distilled-squad')
            
            if not question or not context:
                raise ValueError("Question and context are required")
            
            # Get or create pipeline
            pipeline_key = f"question-answering_{model_name}"
            if pipeline_key not in self.pipelines:
                self.pipelines[pipeline_key] = pipeline(
                    "question-answering",
                    model=model_name,
                    device=0 if torch.cuda.is_available() else -1
                )
            
            hf_pipeline = self.pipelines[pipeline_key]
            
            # Get answer
            result = await asyncio.to_thread(
                hf_pipeline,
                question=question,
                context=context
            )
            
            # Log QA
            self.monitoring.log_question_answering(
                model_name=model_name,
                question_length=len(question),
                context_length=len(context),
                answer_length=len(result['answer'])
            )
            
            return {
                'success': True,
                'model': model_name,
                'question': question,
                'answer': result['answer'],
                'score': result['score'],
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"HuggingFace QA error: {str(e)}")
            raise
    
    # async def load_model(self, model_name: str, task: str) -> Any:
    #     """Load a specific Hugging Face model"""
    #     try:
    #         model_key = f"{task}_{model_name}"
    #         if model_key not in self.models:
    #             if task == "text-classification":
    #                 self.models[model_key] = AutoModelForSequenceClassification.from_pretrained(model_name)
    #             elif task == "question-answering":
    #                 self.models[model_key] = AutoModelForQuestionAnswering.from_pretrained(model_name)
    #             elif task == "text-generation":
    #                 self.models[model_key] = AutoModelForCausalLM.from_pretrained(model_name)