"""Metrics collection and logging for RL training."""

from my_rl_lib.metrics.backends import LoggingBackend, MLflowBackend
from my_rl_lib.metrics.collector import MetricsCollector
from my_rl_lib.metrics.context_key import ContextKey
from my_rl_lib.metrics.handlers import (
    AgentAnimationHandler,
    MetricHandler,
    PolicyVisualizationHandler,
    TrainedModelHandler,
)
from my_rl_lib.metrics.handlers.config import (
    AnimationConfig,
    PolicyVizConfig,
    TrainedModelConfig,
)
from my_rl_lib.metrics.metric_type import ArtifactType, MediaType, MetricType
from my_rl_lib.metrics.plots import PLOT_STYLES, PlotStyle, SeriesSource, plot_metrics
from my_rl_lib.metrics.series import MetricSeries
from my_rl_lib.metrics.settings import MetricCollectionSettings

__all__ = [
    "ArtifactType",
    "MediaType",
    "MetricType",
    "MetricsCollector",
    "MetricCollectionSettings",
    "ContextKey",
    "MetricHandler",
    "LoggingBackend",
    "MLflowBackend",
    "AnimationConfig",
    "PolicyVizConfig",
    "TrainedModelConfig",
    "AgentAnimationHandler",
    "PolicyVisualizationHandler",
    "TrainedModelHandler",
    "MetricSeries",
    "SeriesSource",
    "PlotStyle",
    "PLOT_STYLES",
    "plot_metrics",
]
