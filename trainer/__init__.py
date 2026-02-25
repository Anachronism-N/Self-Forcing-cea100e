# Trainer module exports
# Each trainer file defines a class named 'Trainer', we import them with specific names for train.py

from trainer.diffusion import Trainer as DiffusionTrainer
from trainer.gan import Trainer as GANTrainer
from trainer.ode import Trainer as ODETrainer
from trainer.distillation import Trainer as ScoreDistillationTrainer
from trainer.distillation_with_lora import Trainer as LoraScoreDistillationTrainer

__all__ = [
    'DiffusionTrainer',
    'GANTrainer',
    'ODETrainer',
    'ScoreDistillationTrainer',
    'LoraScoreDistillationTrainer'
]
