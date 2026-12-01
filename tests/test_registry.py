# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import inspect
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

from polyprobe.document import MatchedTrainingToken, TrainingLabel
from polyprobe.registry import PolyprobeRegistry
from polyprobe.training.truthers.direct import AllToAllTruther, DirectTruther


@pytest.fixture
def fresh_registry() -> PolyprobeRegistry:
    return PolyprobeRegistry()


class _ExternalTruther(DirectTruther):
    def get_pos_lm_token_idx_combinations(
        self,
        training_tokens: dict[int, MatchedTrainingToken],
        training_label: TrainingLabel,
    ) -> list[list[int]]:
        return []


@pytest.mark.parametrize(
    "category",
    [
        "probe",
        "probe_component",
        "pooler",
        "index_tuple_selector",
        "architecture_encoder",
        "truther",
        "scorer",
        "dataset_source",
    ],
)
def test_builtin_discovery_and_lookup_errors(
    fresh_registry: PolyprobeRegistry, category: str
) -> None:
    get_types = cast(
        Callable[[], dict[str, type[Any]]],
        getattr(fresh_registry, f"get_{category}_types"),
    )
    get_type = cast(
        Callable[[str], type[Any]], getattr(fresh_registry, f"get_{category}_type")
    )
    discovered = get_types()
    assert discovered
    for name, implementation in discovered.items():
        assert not inspect.isabstract(implementation)
        assert get_type(name) is implementation
    with pytest.raises(ValueError, match="There is no registered"):
        get_type("__unregistered_implementation__")


def test_same_class_cannot_be_registered_twice(
    fresh_registry: PolyprobeRegistry,
) -> None:
    fresh_registry.register(_ExternalTruther)
    with pytest.raises(ValueError, match="already registered"):
        fresh_registry.register(_ExternalTruther)
    assert fresh_registry.get_truther_type("_ExternalTruther") is _ExternalTruther
    assert fresh_registry.get_logging_repr(_ExternalTruther).endswith(
        "(externally supplied)"
    )


def test_external_registration(fresh_registry: PolyprobeRegistry) -> None:

    fresh_registry.register(_ExternalTruther)
    assert (
        fresh_registry.get_logging_repr(_ExternalTruther)
        == fresh_registry.get_logging_repr(_ExternalTruther())
        == "truther _ExternalTruther (externally supplied)"
    )
    index_tuple_selector_type = fresh_registry.get_index_tuple_selector_type(
        "CausalCombinatorialIndexTupleSelector"
    )
    assert (
        fresh_registry.get_logging_repr(index_tuple_selector_type)
        == fresh_registry.get_logging_repr(index_tuple_selector_type())
        == "index tuple selector CausalCombinatorialIndexTupleSelector"
    )


def test_external_name_collision_preserves_original(
    fresh_registry: PolyprobeRegistry,
) -> None:
    fresh_registry.register(_ExternalTruther)
    different_class = type("_ExternalTruther", (_ExternalTruther,), {})
    with pytest.raises(ValueError, match="already registered"):
        fresh_registry.register(different_class)
    assert fresh_registry.get_truther_type("_ExternalTruther") is _ExternalTruther
    with pytest.raises(ValueError, match="not registered"):
        fresh_registry.get_logging_repr(different_class)


def test_builtin_name_collision_preserves_class_and_logging(
    fresh_registry: PolyprobeRegistry,
) -> None:
    original = fresh_registry.get_truther_type("AllToAllTruther")
    replacement = type("AllToAllTruther", (_ExternalTruther,), {})
    with pytest.raises(ValueError, match="already registered"):
        fresh_registry.register(replacement)
    assert fresh_registry.get_truther_type("AllToAllTruther") is original
    assert original is AllToAllTruther
    assert fresh_registry.get_logging_repr(original) == "truther AllToAllTruther"


def test_abstract_external_class_is_rejected(fresh_registry: PolyprobeRegistry) -> None:
    class AbstractExternalTruther(DirectTruther):
        pass

    assert inspect.isabstract(AbstractExternalTruther)
    before = dict(fresh_registry.get_truther_types())
    with pytest.raises(ValueError, match="abstract"):
        fresh_registry.register(AbstractExternalTruther)
    assert fresh_registry.get_truther_types() == before
    with pytest.raises(ValueError, match="not registered"):
        fresh_registry.get_logging_repr(AbstractExternalTruther)


@pytest.mark.parametrize("value", [None, 42, "not a class", _ExternalTruther()])
def test_non_class_registration_is_rejected(
    fresh_registry: PolyprobeRegistry, value: object
) -> None:
    # Deliberately violate the public annotation to exercise runtime validation.
    with pytest.raises(TypeError, match="Expected a class"):
        fresh_registry.register(cast(type[Any], value))


def test_unsupported_class_is_rejected(fresh_registry: PolyprobeRegistry) -> None:
    class Unsupported:
        pass

    with pytest.raises(ValueError, match="not a subclass of any supported type"):
        fresh_registry.register(Unsupported)


@pytest.mark.parametrize("use_instance", [False, True])
def test_logging_unregistered_is_rejected(
    fresh_registry: PolyprobeRegistry, use_instance: bool
) -> None:
    implementation = _ExternalTruther() if use_instance else _ExternalTruther
    with pytest.raises(ValueError, match="not registered"):
        fresh_registry.get_logging_repr(implementation)


def test_registrations_are_isolated_between_instances(
    fresh_registry: PolyprobeRegistry,
) -> None:
    other = PolyprobeRegistry()
    fresh_registry.register(_ExternalTruther)
    assert fresh_registry.get_truther_type("_ExternalTruther") is _ExternalTruther
    with pytest.raises(ValueError, match="There is no registered truther"):
        other.get_truther_type("_ExternalTruther")
    # A second independent registration must work and track its own external state.
    other.register(_ExternalTruther)
    assert (
        other.get_logging_repr(_ExternalTruther)
        == "truther _ExternalTruther (externally supplied)"
    )


def test_discovery_excludes_base_abstract_and_unrelated_classes(
    fresh_registry: PolyprobeRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Expose a temporary package through sys.modules. Its file controls discovery;
    # the module objects supply classes without modifying the installed package.
    import sys

    class Base:
        pass

    from abc import ABC, abstractmethod

    class AbstractImplementation(Base, ABC):
        @abstractmethod
        def run(self) -> None:
            pass

    class ConcreteImplementation(AbstractImplementation):
        def run(self) -> None:
            pass

    (tmp_path / "implementations.py").write_text("", encoding="utf-8")
    package = ModuleType("polyprobe._registry_test_package")
    package.__path__ = [str(tmp_path)]
    module = ModuleType("polyprobe._registry_test_package.implementations")
    setattr(module, "Base", Base)
    setattr(module, "AbstractImplementation", AbstractImplementation)
    setattr(module, "ConcreteImplementation", ConcreteImplementation)
    setattr(module, "Unrelated", dict)
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    discovered = fresh_registry.load_type("._registry_test_package", Base)
    assert discovered == {"ConcreteImplementation": ConcreteImplementation}
