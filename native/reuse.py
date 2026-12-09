"""Compatibility alias for the shared two-position reuse entry.

The canonical implementation lives in ``shared.py``; this module exposes the
same kernel under the ``reuse`` naming used by the feature description.
"""
from shared import (
    PARAMETER_VERSION,
    duplicated_shared_update as duplicated_reuse_update,
    initialize_shared as initialize_reuse,
    reference_shared_step as reference_reuse_step,
    shared_layout as reuse_layout,
    shared_samples as reuse_samples,
    train_shared_step as train_reuse_step,
    validate_shared as validate_reuse,
)

__all__ = [
    'PARAMETER_VERSION', 'initialize_reuse', 'reuse_samples', 'reuse_layout',
    'validate_reuse', 'train_reuse_step', 'reference_reuse_step',
    'duplicated_reuse_update',
]
