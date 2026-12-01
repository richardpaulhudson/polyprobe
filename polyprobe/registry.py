# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import importlib
import inspect
import logging
import os
from dataclasses import dataclass, field
from typing import Any, TypeVar, cast

from polyprobe.architecture_encoders.architecture_encoder import ArchitectureEncoder
from polyprobe.index_tuple_selectors.index_tuple_selector import IndexTupleSelector
from polyprobe.poolers.pooler import Pooler
from polyprobe.probe_components.probe_component import ProbeComponent
from polyprobe.probes.probe import Probe
from polyprobe.scorers.scorer import Scorer
from polyprobe.training.dataset_sources.dataset_source import DatasetSource
from polyprobe.training.truthers.truther import Truther

logger = logging.getLogger(__name__)

ImplementationType = TypeVar("ImplementationType")


@dataclass
class CategoryRegistry:
    """A registry for a specific supertype."""

    superclass: type[Any]
    module_name: str
    type_dict: dict[str, type[Any]] = field(default_factory=dict)


class PolyprobeRegistry:
    """Registry for implementations of the various supertypes supported by the library,
    also supporting registration of external implementations at runtime.
    """

    def __init__(self) -> None:
        self._category_registries = {
            "probe": CategoryRegistry(Probe, ".probes"),
            "probe component": CategoryRegistry(ProbeComponent, ".probe_components"),
            "pooler": CategoryRegistry(Pooler, ".poolers"),
            "index tuple selector": CategoryRegistry(
                IndexTupleSelector, ".index_tuple_selectors"
            ),
            "architecture encoder": CategoryRegistry(
                ArchitectureEncoder, ".architecture_encoders"
            ),
            "truther": CategoryRegistry(Truther, ".training.truthers"),
            "scorer": CategoryRegistry(Scorer, ".scorers"),
            "dataset source": CategoryRegistry(
                DatasetSource, ".training.dataset_sources"
            ),
        }
        self._externals: dict[str, set[str]] = {}

        for category_name, category_registry in self._category_registries.items():
            category_registry.type_dict = self.load_type(
                category_registry.module_name, category_registry.superclass
            )
            self._externals[category_name] = set()

    def load_type(
        self, module_name: str, superclass: type[ImplementationType]
    ) -> dict[str, type[ImplementationType]]:
        """
        Dynamically loads all types from the module.
        """
        found_classes: dict[str, type[ImplementationType]] = {}
        module = importlib.import_module(module_name, package="polyprobe")
        root_dir = module.__path__[0]
        for _, _, files in os.walk(root_dir):
            for file in files:
                if file.endswith(".py") and not file.startswith("__"):
                    submodule_name = os.path.splitext(file)[0]
                    module = importlib.import_module(
                        f"{module_name}.{submodule_name}", package="polyprobe"
                    )
                    for cls in dir(module):
                        obj = getattr(module, cls)
                        if (
                            isinstance(obj, type)
                            and issubclass(obj, superclass)
                            and obj is not superclass
                            and not inspect.isabstract(obj)
                        ):
                            found_classes[cls] = obj
        return found_classes

    def register(
        self,
        new_type: type[Any],
    ) -> None:
        """Register a concrete implementation under its class name.

        Raise TypeError for non-class arguments, or ValueError for abstract
        classes, unsupported classes, and names already used in the category.
        Existing registrations are never replaced.
        """
        if not isinstance(new_type, type):
            raise TypeError(f"Expected a class, got {new_type!r}.")
        if inspect.isabstract(new_type):
            raise ValueError(
                f"Type {new_type.__name__} is abstract and cannot be registered."
            )

        for category_name, category_registry in self._category_registries.items():
            if issubclass(new_type, category_registry.superclass):
                if new_type.__name__ in category_registry.type_dict:
                    raise ValueError(
                        f"A {category_name} named {new_type.__name__} is already registered."
                    )
                category_registry.type_dict[new_type.__name__] = new_type
                self._externals[category_name].add(new_type.__name__)
                logger.info(f"Registered external {category_name} {new_type.__name__}")
                return
        raise ValueError(
            f"Type {new_type.__name__} is not a subclass of any supported type."
        )

    def get_logging_repr(self, implementation: Any) -> str:
        """Returns a human-readable representation of a registered type."""
        if not isinstance(implementation, type):
            implementation = type(implementation)

        for category_name, category_registry in self._category_registries.items():
            if (
                issubclass(implementation, category_registry.superclass)
                and implementation in category_registry.type_dict.values()
            ):
                if implementation.__name__ in self._externals[category_name]:
                    return f"{category_name} {implementation.__name__} (externally supplied)"
                else:
                    return f"{category_name} {implementation.__name__}"
        raise ValueError(f"Type {implementation.__name__} is not registered.")

    def get_probe_types(
        self,
    ) -> dict[str, type[Probe]]:
        return cast(
            dict[str, type[Probe]],
            self._category_registries["probe"].type_dict,
        )

    def get_probe_type(self, name: str) -> type[Probe]:
        probe_types = self.get_probe_types()
        if name not in probe_types:
            raise ValueError(f"There is no registered probe {name}")
        return probe_types[name]

    def get_probe_component_types(
        self,
    ) -> dict[str, type[ProbeComponent]]:
        return cast(
            dict[str, type[ProbeComponent]],
            self._category_registries["probe component"].type_dict,
        )

    def get_probe_component_type(self, name: str) -> type[ProbeComponent]:
        probe_component_types = self.get_probe_component_types()
        if name not in probe_component_types:
            raise ValueError(f"There is no registered probe component {name}")
        return probe_component_types[name]

    def get_pooler_types(
        self,
    ) -> dict[str, type[Pooler]]:
        return cast(
            dict[str, type[Pooler]], self._category_registries["pooler"].type_dict
        )

    def get_pooler_type(self, name: str) -> type[Pooler]:
        pooler_types = self.get_pooler_types()
        if name not in pooler_types:
            raise ValueError(f"There is no registered pooler {name}")
        return pooler_types[name]

    def get_index_tuple_selector_types(
        self,
    ) -> dict[str, type[IndexTupleSelector]]:
        return cast(
            dict[str, type[IndexTupleSelector]],
            self._category_registries["index tuple selector"].type_dict,
        )

    def get_index_tuple_selector_type(self, name: str) -> type[IndexTupleSelector]:
        index_tuple_selector_types = self.get_index_tuple_selector_types()
        if name not in index_tuple_selector_types:
            raise ValueError(f"There is no registered index tuple selector {name}")
        return index_tuple_selector_types[name]

    def get_architecture_encoder_types(
        self,
    ) -> dict[str, type[ArchitectureEncoder]]:
        return cast(
            dict[str, type[ArchitectureEncoder]],
            self._category_registries["architecture encoder"].type_dict,
        )

    def get_architecture_encoder_type(self, name: str) -> type[ArchitectureEncoder]:
        architecture_encoder_types = self.get_architecture_encoder_types()
        if name not in architecture_encoder_types:
            raise ValueError(f"There is no registered architecture encoder {name}")
        return architecture_encoder_types[name]

    def get_truther_types(
        self,
    ) -> dict[str, type[Truther]]:
        return cast(
            dict[str, type[Truther]],
            self._category_registries["truther"].type_dict,
        )

    def get_truther_type(self, name: str) -> type[Truther]:
        truther_types = self.get_truther_types()
        if name not in truther_types:
            raise ValueError(f"There is no registered truther {name}")
        return truther_types[name]

    def get_scorer_types(
        self,
    ) -> dict[str, type[Scorer]]:
        return cast(
            dict[str, type[Scorer]],
            self._category_registries["scorer"].type_dict,
        )

    def get_scorer_type(self, name: str) -> type[Scorer]:
        scorer_types = self.get_scorer_types()
        if name not in scorer_types:
            raise ValueError(f"There is no registered scorer {name}")
        return scorer_types[name]

    def get_dataset_source_types(
        self,
    ) -> dict[str, type[DatasetSource]]:
        return cast(
            dict[str, type[DatasetSource]],
            self._category_registries["dataset source"].type_dict,
        )

    def get_dataset_source_type(self, name: str) -> type[DatasetSource]:
        dataset_source_types = self.get_dataset_source_types()
        if name not in dataset_source_types:
            raise ValueError(f"There is no registered dataset source {name}")
        return dataset_source_types[name]
