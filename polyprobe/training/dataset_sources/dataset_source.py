# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

from abc import ABC, abstractmethod
from random import Random
from typing import Any, cast

from polyprobe.document import DocumentPieceList
from polyprobe.training.config import TrainingDatasetSourceConfig
from polyprobe.training.training_data import TrainingDatasetGroup


class DatasetSource(ABC):
    """
    A dataset source extracts and labels train/dev/test lists of document pieces from a
    gold or silver source. Labels are used as the basis for training and evaluation.

    Because most silver or gold data points to words, but the LM encodes wordpieces,
    a single label will frequently correspond to multiple LM tokens. In such cases,
    the consecutive range of LM tokens is labelled, and the truther is responsible for
    how each of these tokens is then treated during training and evaluation.

    Distinct training tokens may map to the same LM token; their associated labels are retained.
    """

    def __init__(
        self, lm_encoder: "LMEncoder", seed: int, kwargs: dict[str, Any]  # type: ignore[name-defined]
    ) -> None:
        """
        lm_encoder: the LM Encoder instance.
        seed: a seed for selecting sentences, assigning them to the train/eval/test split and shuffling the resulting lists.
        kwargs: a dictionary of arguments specific to the dataset source type being instantiated.
        """
        self.lm_encoder = lm_encoder
        self.seed = seed

    def get_document_piece_splits(
        self,
        training_dataset_source_config: TrainingDatasetSourceConfig,
    ) -> TrainingDatasetGroup:
        """Returns train, dev and test document piece lists for training sampled from one or more datasets."""
        for dataset_identifier_idx, dataset_identifier in enumerate(
            training_dataset_source_config.dataset_identifiers
        ):
            (
                dataset_train_piece_list,
                dataset_dev_piece_list,
                dataset_test_piece_list,
            ) = self.get_dataset(
                dataset_identifier,
                training_dataset_source_config.num_train_sentences_per_dataset,
                training_dataset_source_config.num_dev_sentences_per_dataset,
                training_dataset_source_config.num_test_sentences_per_dataset,
                training_dataset_source_config.labels,
                set(),
            )
            if dataset_identifier_idx == 0:
                train_piece_list = cast(DocumentPieceList, dataset_train_piece_list)
                dev_piece_list = cast(DocumentPieceList, dataset_dev_piece_list)
                test_piece_list = cast(DocumentPieceList, dataset_test_piece_list)
            else:
                train_piece_list.merge(
                    cast(DocumentPieceList, dataset_train_piece_list)
                )
                dev_piece_list.merge(cast(DocumentPieceList, dataset_dev_piece_list))
                test_piece_list.merge(cast(DocumentPieceList, dataset_test_piece_list))

        if (
            len(train_piece_list) == 0
            or len(dev_piece_list) == 0
            or len(test_piece_list) == 0
        ):
            raise ValueError(
                "Not enough document pieces for the requested train/dev/test split."
            )

        rng = Random(self.seed)
        train_piece_list.shuffle(rng)
        dev_piece_list.shuffle(rng)
        test_piece_list.shuffle(rng)
        return TrainingDatasetGroup(train_piece_list, dev_piece_list, test_piece_list)

    def get_test_dataset(
        self,
        dataset_identifier: str,
        num_sentences: int,
        labels: list[str],
        trained_on_dataset_descriptions: set[tuple[str, str]],
    ) -> DocumentPieceList:
        """Returns a document piece list sampled from a given test dataset.

        num_sentences: the number of sentences for which to attempt sampling.
        trained_on_dataset_descriptions: a set of (dataset source, dataset identifier) tuples
            specifying the datasets on which the model being evaluated was trained.
        """
        if num_sentences < 1:
            raise ValueError("num_sentences must be a positive integer.")
        _, _, test_dataset = self.get_dataset(
            dataset_identifier,
            0,
            0,
            num_sentences,
            labels,
            trained_on_dataset_descriptions,
        )
        return cast(DocumentPieceList, test_dataset)

    @abstractmethod
    def get_dataset(
        self,
        dataset_identifier: str,
        num_train_sentences: int,
        num_dev_sentences: int,
        num_test_sentences: int,
        labels: list[str],
        trained_on_dataset_descriptions: set[tuple[str, str]],
    ) -> tuple[
        DocumentPieceList | None,
        DocumentPieceList | None,
        DocumentPieceList | None,
    ]:
        """
        Returns a tuple containing whichever of train, dev and test dataset splits are requested, or *None*
            for dataset splits that were not requested.

        dataset_identifier: an identifier for the dataset.
        num_train_sentences: the number of sentences for which to attempt sampling into the train dataset split,
            or *0* if no train dataset split is required.
        num_dev_sentences: the number of sentences for which to attempt sampling into the dev dataset split,
            or *0* if no dev dataset split is required.
        num_test_sentences: the number of sentences for which to attempt sampling into the test dataset split,
            or *0* if no test dataset split is required.
        labels: the dependency labels to capture.
        trained_on_dataset_descriptions: a set of (dataset source, dataset identifier) tuples
            specifying the datasets on which the model being evaluated was trained. Only
            contains elements when the method is called from *get_test_dataset()*
            Where an implementation derives train/dev/test splits itself, it must
            ensure that sentences that end up one split on one occasion cannot end up
            in another split on another occasion, and raise an exception if this cannot
            be guaranteed.
        """
