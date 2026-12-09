"""Compatibility alias: shared-parameter step inside the pipeline family.

Canonical kernel: ``shared.train_shared_step``.
"""
from shared import (
    duplicated_shared_update as train_pipeline_shared_duplicated_update,
    initialize_shared as initialize_pipeline_shared,
    reference_shared_step as reference_pipeline_shared_step,
    train_shared_step as train_pipeline_shared_step,
)

__all__ = [
    'initialize_pipeline_shared', 'train_pipeline_shared_step',
    'reference_pipeline_shared_step', 'train_pipeline_shared_duplicated_update',
]
