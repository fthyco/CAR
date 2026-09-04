"""
Base plugin contracts.
Every plugin in this system implements one of these ABCs.
The engine calls execute(). The observation layer calls metrics().
Plugins never talk to MLflow or any external system directly.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any
from omegaconf import DictConfig


@dataclass
class Context:
    """Shared context passed between plugins during a single step."""
    state: Any                        
    model: Any                        
    step: int = 0                     
    episode: int = 0                  
    extra: dict = field(default_factory=dict)


@dataclass
class Result:
    """What a plugin returns after execute()."""
    value: Any                        
    meta: dict = field(default_factory=dict)  


class Plugin(ABC):
    """Root interface for all plugins."""

    @abstractmethod
    def configure(self, cfg: DictConfig) -> None:
        """Receive Hydra config slice and initialize internal state."""

    @abstractmethod
    def execute(self, context: Context) -> Result:
        """Perform the plugin's computation."""

    @abstractmethod
    def metrics(self) -> dict:
        """
        Return a flat dict of metrics this plugin observed during execute().
        Keys should be namespaced: e.g. {'noise.entropy': 1.2, 'noise.applied': True}
        The observation layer will forward these to MLflow.
        """
