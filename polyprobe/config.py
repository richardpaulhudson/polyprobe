# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RunConfig:
    """
    Configuration parameters common to the train() and evaluate() methods.

    initial_document_encoding_batch_size: the initially attempted batch size for encoding the document pieces for train/eval/test.
    specified_maximum_tensor_mebibytes: the maximum number of mebibytes the process may try to assign to tensors. The value should
        typically be left as the default *None*, in which case an estimate is derived from the measured available CPU and (where appropriate)
        CUDA memory. However, if the process is killed or hangs, consider setting a lower value than the measured one reported at the
        beginning of the log file; and if CUDA is being used and no OOMs are logged at the beginning of a substantial training run when
        the optimum batch size is being ascertained (suggesting that the GPU may not be being used as efficiently as it could be),
        consider setting a higher value than the measured one reported at the beginning of the log file.
    max_heads_to_pool: the maximum top n heads for which to generate pooled evaluation results.
    log_recall_percent_stats: *True* if detailed stats on the rank fraction and precision at each available recall percent value
        for each head are required, otherwise *False*.
    log_incorrect_examples: whether the highest-scoring negative and the lowest-scoring positive examples should be logged along with the
        evaluation statistics.
    max_wrong_examples_to_return: the maximum number of positive and negative examples to show, if log_incorrect_examples is *True*.
    seed: a seed for sampling sentences from dataset sources and for shuffling when creating the train/eval/test split.
    show_progress: whether or not to display a tqdm progress bar.
    """

    initial_document_encoding_batch_size: int = 100
    specified_maximum_tensor_mebibytes: int | None = None
    max_heads_to_pool: int = 100
    log_recall_percent_stats: bool = True
    log_incorrect_examples: bool = True
    max_wrong_examples_to_return: int = 5
    seed: int = 4711
    show_progress: bool = True

    def __post_init__(self) -> None:
        if self.initial_document_encoding_batch_size <= 0:
            raise ValueError("initial_document_encoding_batch_size must be positive.")
        if self.max_heads_to_pool <= 0:
            raise ValueError("max_heads_to_pool must be positive.")
        if (
            self.specified_maximum_tensor_mebibytes is not None
            and self.specified_maximum_tensor_mebibytes <= 0
        ):
            raise ValueError("specified_maximum_tensor_mebibytes must be positive.")
        if self.max_wrong_examples_to_return <= 0:
            raise ValueError("max_wrong_examples_to_return must be positive.")


@dataclass
class EvaluationDatasetConfig:
    """
    Configuration parameters describing a single evaluation dataset.
        identifier: the identifier; with Universal Dependency dataset sources, the repository name,
            e.g. "UD_English-EWT", "UD_Welsh-CCG".
        label: a description of the dataset to use e.g. in charts, e.g "English", "Welsh".
    """

    identifier: str
    label: str

    def __post_init__(self) -> None:
        if self.label in ("train", "dev", "test"):
            raise ValueError(
                "train, dev and test are forbidden as evaluation dataset labels."
            )


@dataclass
class EvaluationDatasetSourceConfig:
    """
    Configuration parameters describing the evaluation data.
        dataset_configs: the configurations of one or more datasets to evaluate, each with a unique label.
        dataset_source_name: the name of the dataset source implementation.
        dataset_source_kwargs: a dictionary of named arguments to pass to the class' _init__() method when creating the instance,
            or {} if no init parameters are required.
        num_test_sentences: the number of test sentences to attempt to sample. Sentences can be skipped if there are issues with
            extracting the data, resulting in a lower number being sampled than specified.
    """

    dataset_configs: list[EvaluationDatasetConfig]
    dataset_source_name: str = "UDDependencyCausalDatasetSource"
    dataset_source_kwargs: dict[str, Any] = field(default_factory=dict)
    num_test_sentences: int = 500

    def __post_init__(self) -> None:
        if len(self.dataset_configs) == 0:
            raise ValueError("At least one dataset is required.")
        labels: set[str] = set()
        for dataset in self.dataset_configs:
            if dataset.label in labels:
                raise ValueError(
                    f"Duplicate evaluation dataset label: {dataset.label!r}."
                )
            labels.add(dataset.label)
        if self.num_test_sentences < 1:
            raise ValueError("num_test_sentences must be a positive integer.")
