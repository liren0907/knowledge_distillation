from .models import DeepNN, LightNN, ModifiedDeepNNCosine, ModifiedLightNNCosine, ModifiedDeepNNRegressor, ModifiedLightNNRegressor
from .train import train, test, test_multiple_outputs
from .distillation import train_knowledge_distillation, train_cosine_loss, train_mse_loss

__all__ = [
    'DeepNN',
    'LightNN',
    'ModifiedDeepNNCosine',
    'ModifiedLightNNCosine',
    'ModifiedDeepNNRegressor',
    'ModifiedLightNNRegressor',
    'train',
    'test',
    'test_multiple_outputs',
    'train_knowledge_distillation',
    'train_cosine_loss',
    'train_mse_loss'
]
