# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TrainingDatasetSourceConfig:
    """
    Configuration parameters describing the training data.

    dataset_identifiers: the identifiers of the datasets to use; with Universal Dependency dataset sources, the
        repository names, e.g. ["UD_English-EWT", "UD_Welsh-CCG"]
    labels: the labels for which to train models, e.g. ["nsubj", "obj"].
    dataset_source_name: the name of the dataset source implementation.
    dataset_source_kwargs: a dictionary of named arguments to pass to the class' _init__() method when creating the instance,
        or {} if no init parameters are required.
    num_train_sentences_per_dataset: the number of train sentences to attempt to sample per dataset. Sentences can
        be skipped if there are issues with extracting the data, resulting in a lower number being sampled than specified.
    num_dev_sentences_per_dataset: the number of dev sentences to attempt to sample per dataset. Sentences can
        be skipped if there are issues with extracting the data, resulting in a lower number being sampled than specified.
    num_test_sentences_per_dataset: the number of test sentences to attempt to sample per dataset. Sentences can
        be skipped if there are issues with extracting the data, resulting in a lower number being sampled than specified.
    """

    dataset_identifiers: list[str]
    labels: list[str]
    dataset_source_name: str = "UDDependencyCausalDatasetSource"
    dataset_source_kwargs: dict[str, Any] = field(default_factory=dict)
    num_train_sentences_per_dataset: int = 2000
    num_dev_sentences_per_dataset: int = 500
    num_test_sentences_per_dataset: int = 500

    def __post_init__(self) -> None:
        if not self.dataset_identifiers:
            raise ValueError("At least one dataset identifier must be specified.")
        if (
            self.num_train_sentences_per_dataset < 1
            or self.num_dev_sentences_per_dataset < 1
            or self.num_test_sentences_per_dataset < 1
        ):
            raise ValueError(
                f"Each of train, dev and test must contain at least one sentence, but the caller specified {self.num_train_sentences_per_dataset} train, {self.num_dev_sentences_per_dataset} dev and {self.num_test_sentences_per_dataset} test."
            )
        if not self.labels:
            raise ValueError("At least one label must be specified.")

    def get_dataset_descriptions(self) -> set[tuple[str, str]]:
        """
        Returns a set of (dataset source, dataset identifier) tuples
        specifying the configured datasets.
        """
        return {
            (self.dataset_source_name, dataset_identifier)
            for dataset_identifier in self.dataset_identifiers
        }


@dataclass
class TrainingConfig:
    """
    Configuration parameters describing model training.

    probe_name / probe_component_names / pooler_name / index_tuple_selector_name / scorer_name / truther_name:
        the names of the registered objects to use in training. These objects are used for all label models.
        If it is desired to create a model with label models that use different registered objects,
        train separate models then merge them.
    probe_kwargs / pooler_kwargs / index_tuple_selector_kwargs / scorer_kwargs / truther_kwargs:
        dictionaries of named arguments to pass to the class' __init__() method when creating the instance,
        or {} if no init parameters are required.
    learning_rate: the learning rate.
    weight_decay: the coefficient applied to shrink weights each step.
    max_epochs: the number of epochs after which training ends even if the model has not converged.
    start_layer: the LM layer at which to start probing.
    end_layer: the LM layer at which to end probing.
    evaluate_every_n_epochs: the evaluation frequency.
    max_evaluations_without_improvement: the number of evaluations without improvement after which to stop training a batch.
    min_evaluation_delta: the minimum score delta that counts as an improvement.
    min_pos_labels: the minimum number of positive labels where label model generation is attempted.
    num_heads_to_log: the number of promising heads to log before the label models are generated and evaluated for each label/order tuple.
    """

    probe_name: str = "LinearProbe"
    probe_kwargs: dict[str, Any] = field(default_factory=dict)
    probe_component_names: tuple[str, ...] = (
        "LeftKProbeComponent",
        "RightQProbeComponent",
        "RotQxRotKProbeComponent",
    )
    pooler_name: str = "MeanPooler"
    pooler_kwargs: dict[str, Any] = field(default_factory=dict)
    index_tuple_selector_name: str = "CausalCombinatorialIndexTupleSelector"
    index_tuple_selector_kwargs: dict[str, Any] = field(default_factory=dict)
    truther_name: str = "LastToLastTruther"
    truther_kwargs: dict[str, Any] = field(default_factory=dict)
    scorer_name: str = "AveragePrecisionScorer"
    scorer_kwargs: dict[str, Any] = field(default_factory=dict)
    learning_rate: float = 0.0005
    weight_decay: float = 1e-2
    max_epochs: int = 100000
    start_layer: int = 0
    end_layer: int | None = None
    evaluate_every_n_epochs: int = 1000
    max_evaluations_without_improvement: int = 3
    min_evaluation_delta: float = 1e-5
    min_pos_labels: int = 50
    num_heads_to_log: int = 5

    def __post_init__(self) -> None:
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive.")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay may not be negative.")
        if self.max_epochs <= 0:
            raise ValueError("max_epochs must be positive.")
        if self.evaluate_every_n_epochs <= 0:
            raise ValueError("evaluate_every_n_epochs must be positive.")
        if self.max_evaluations_without_improvement <= 0:
            raise ValueError("max_evaluations_without_improvement must be positive.")
        if self.min_evaluation_delta <= 0.0:
            raise ValueError("min_evaluation_delta must be positive.")
        if self.min_pos_labels < 0:
            raise ValueError("min_pos_labels may not be negative.")
        if self.num_heads_to_log < 0:
            raise ValueError("num_heads_to_log may not be negative.")
