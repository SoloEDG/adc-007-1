"""Compatibility alias for weight-tied / shared-parameter two-position training.

Canonical kernel: ``shared.train_shared_step`` (the same shared parameter
state is read at two prediction positions and receives both site gradients
before a single update).
"""
from shared import (
    duplicated_shared_update as tied_duplicated_update,
    initialize_shared as initialize_tied,
    reference_shared_step as reference_tied_step,
    shared_layout as tied_layout,
    train_shared_step as train_tied_step,
)

__all__ = [
    'initialize_tied', 'tied_layout', 'train_tied_step',
    'reference_tied_step', 'tied_duplicated_update',
]
