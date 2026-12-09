"""Compatibility alias for the shared-parameter two-position kernel."""
from shared import (
    duplicated_shared_update as duplicated_shared_parameter_update,
    initialize_shared as initialize_shared_parameter,
    reference_shared_step as reference_shared_parameter_step,
    shared_layout as shared_parameter_layout,
    train_shared_step as train_shared_parameter_step,
)

__all__ = [
    'initialize_shared_parameter', 'shared_parameter_layout',
    'train_shared_parameter_step', 'reference_shared_parameter_step',
    'duplicated_shared_parameter_update',
]
