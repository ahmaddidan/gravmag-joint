"""2D Gravity and Magnetic Joint Inversion with Cross-Gradient and ADAM/AdamW."""

from .forward import (
    Grid2D,
    kernel_gravity_prism,
    kernel_gravity_talwani,
    kernel_magnetic_prism,
    add_gaussian_noise,
)
from .synthetic_models import build_synthetic_model, list_available_models
from .operators import (
    depth_weight_powerlaw,
    depth_weight_sensitivity,
    gradient_operators_2d,
    cross_gradient_2d,
    cross_gradient_value_and_grad,
)
from .metrics import evaluate_inversion, format_metrics_row
from .optimizers import (
    InversionConfig,
    morozov_lambda_svd,
    single_inversion_adamw,
    single_inversion_adam_grad_precond,
    single_inversion_fista_discrepancy,
    joint_inversion_adamw,
    joint_inversion_adam_grad_precond,
    joint_inversion_sequential_adamw,
    joint_inversion_gn_fista,
)

__all__ = [
    "Grid2D",
    "kernel_gravity_prism",
    "kernel_gravity_talwani",
    "kernel_magnetic_prism",
    "add_gaussian_noise",
    "build_synthetic_model",
    "list_available_models",
    "depth_weight_powerlaw",
    "depth_weight_sensitivity",
    "gradient_operators_2d",
    "cross_gradient_2d",
    "cross_gradient_value_and_grad",
    "evaluate_inversion",
    "format_metrics_row",
    "InversionConfig",
    "morozov_lambda_svd",
    "single_inversion_adamw",
    "single_inversion_adam_grad_precond",
    "single_inversion_fista_discrepancy",
    "joint_inversion_adamw",
    "joint_inversion_adam_grad_precond",
    "joint_inversion_sequential_adamw",
    "joint_inversion_gn_fista",
]
