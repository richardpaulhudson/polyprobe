# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import logging
import random
from pathlib import Path
from typing import Any, cast

from conllu import parse
from conllu.models import TokenList

from polyprobe.document import (
    DocumentPiece,
    DocumentPieceList,
    MatchedTrainingToken,
    TrainingLabel,
)

from .dataset_source import DatasetSource

logger = logging.getLogger(__name__)

DEFAULT_MAX_TOKENS = 200


class UDDependencyCausalDatasetSource(DatasetSource):
    """
    Extracts train/dev/test lists of document pieces from a Universal Dependencies (UD) repository,
    which must already have been cloned to the local machine, and labels them with the
    specified syntactic dependencies.

    Where a UD repository has separate train, dev and test files corresponding to each requested
    dataset split, the lists of document pieces are extracted from the corresponding files; where
    at least one requested split file is absent, the available files are pooled and new train,
    development and test splits are sampled from the combined data.

    This dataset source is intended for use with causal language models: it generates training labels
    where the second training token index is never less than the first training token index; the distinction
    between head-first and head-last dependencies is captured by the order.
    """

    def __init__(self, lm_encoder: "LMEncoder", seed: int, kwargs: dict[str, Any]):  # type: ignore[name-defined]
        """
        lm_encoder: the LM Encoder instance.
        seed: a seed for selecting sentences and assigning them to the train/eval/test split.
        kwargs: a dictionary of arguments:
            It must contain location(str): the path to the parent directory under which the Universal Dependency repositories have been checked out.
            It may contain max_tokens(int): the maximum number of UD tokens (including multiword-token entries and empty nodes) that a sentence
            may have to be accepted for use by Polyprobe; if no max_tokens is specified, 200 is used as a default value.
            It may contain use_enhanced_ud(bool) (default False): if True, dependencies are taken from the enhanced-UD "deps" column instead of "head"/"deprel".
            Only dependencies whose endpoints map to distinct aligned surface training tokens are retained. Empty nodes and all dependencies involving them are excluded.
        """
        super().__init__(lm_encoder, seed, kwargs)
        allowed_keys = {"location", "max_tokens", "use_enhanced_ud"}
        if kwargs.keys() - allowed_keys:
            raise ValueError(
                "Only location, max_tokens and use_enhanced_ud are supported "
                "as dataset_source_kwargs keys."
            )

        if "location" not in kwargs:
            raise ValueError("dataset_source_kwargs must contain an entry 'location'.")

        location = kwargs["location"]
        max_tokens = kwargs.get("max_tokens", DEFAULT_MAX_TOKENS)
        use_enhanced_ud = kwargs.get("use_enhanced_ud", False)

        if type(location) is not str:
            raise ValueError("location in dataset_source_kwargs must have type str.")
        if type(max_tokens) is not int:
            raise ValueError("max_tokens in dataset_source_kwargs must have type int.")
        if type(use_enhanced_ud) is not bool:
            raise ValueError(
                "use_enhanced_ud in dataset_source_kwargs must have type bool."
            )

        self.location = location
        self.max_tokens = max_tokens
        self.use_enhanced_ud = use_enhanced_ud

    def _get_sentences_from_separate_files(
        self, conllu_file_paths: list[Path], num_sentences: int
    ) -> list[TokenList] | None:
        """Get a specific dataset split from the file(s) for that split."""
        if num_sentences == 0:
            return None
        sentences: list[TokenList] = []
        for conllu_file_path in conllu_file_paths:
            conllu_data = conllu_file_path.read_text(encoding="utf-8")
            sentences.extend(parse(conllu_data))
        sentences = self._filter_sentences_longer_than_max_tokens(sentences)
        rng = random.Random(self.seed)
        rng.shuffle(sentences)
        if len(sentences) < num_sentences:
            raise ValueError(
                f"{conllu_file_paths} contain only {len(sentences)} sentences, but a sample of {num_sentences} was requested."
            )
        return sentences[:num_sentences]

    def _get_sentences_from_combined_files(
        self,
        conllu_file_paths: list[Path],
        num_sentences_sizes: tuple[int, int, int],
    ) -> tuple[list[TokenList] | None, list[TokenList] | None, list[TokenList] | None]:
        """Get whichever of train, dev and test dataset splits were requested from whatever file or files are available.

        conllu_file_paths: a list of available CoNLL-U file paths to pool before sampling the requested splits.
        num_sentences_sizes: the requested number of sentences for each of train, dev and test dataset splits,
            with 0 for any split that is not required.
        """
        return_lists: list[list[TokenList] | None] = []
        sentences: list[TokenList] = []
        for conllu_file_path in conllu_file_paths:
            conllu_data = conllu_file_path.read_text(encoding="utf-8")
            sentences.extend(parse(conllu_data))
        sentences = self._filter_sentences_longer_than_max_tokens(sentences)
        num_all_sentences = sum(num_sentences_sizes)
        if len(sentences) < num_all_sentences:
            raise ValueError(
                f"{[str(cfp) for cfp in conllu_file_paths]} contain only {len(sentences)} sentences, but a total sample of {num_all_sentences} was requested."
            )

        rng = random.Random(self.seed)
        rng.shuffle(sentences)
        for num_sentences in num_sentences_sizes:
            if num_sentences == 0:
                return_lists.append(None)
                continue
            return_lists.append(sentences[:num_sentences])
            sentences = sentences[num_sentences:]
        return cast(
            tuple[
                list[TokenList] | None,
                list[TokenList] | None,
                list[TokenList] | None,
            ],
            tuple(return_lists),
        )

    def _get_first_line_of_license_file(self, repository_path: Path) -> str | None:
        """Return the first nonblank line of the license file to display in the training or evaluation output
        so that cases where the license is unfriendly/inappropriate are flagged early on.
        """
        license_path = repository_path / "LICENSE.txt"
        if license_path.exists():
            license_info = license_path.read_text(encoding="utf-8")
            if len(license_info) > 0:
                lines = license_info.splitlines()
                for line in lines:
                    if len(line.strip()) > 0:
                        return line
        return None

    def _get_document_piece_and_assigned_labels(
        self,
        repository: str,
        sentence: TokenList,
        labels: list[str],
    ) -> tuple[DocumentPiece, set[tuple[str, tuple[int, ...]]]] | None:
        """
        Generates a Polyprobe document piece from a conllu sentence.

        repository: the name of the UD repository.
        sentence: the conllu sentence.
        labels: the dependency labels to capture.

        Returns a document piece and a set containing the dependencies and orders found,
            or *None* if the sentence could not be converted or aligned.
        """
        assigned_training_labels_and_orders: set[tuple[str, tuple[int, ...]]] = set()
        identifier = sentence.metadata.get(
            "sent_id", f"{repository} (no sentence id supplied)"
        )
        sentence_text = sentence.metadata.get("text")
        if sentence_text is None:
            logger.warning(f"No text in metadata, skipping sentence {identifier} ...")
            return None
        piece = self.lm_encoder.create_document_piece(sentence_text, identifier)
        piece.training_tokens = {}
        piece.training_labels = set()

        token_matching_dict: dict[int, int] = {}
        next_conllu_tok_num = 1
        next_id_to_assign = 0
        cursor = 0
        for tok_idx, tok in enumerate(sentence):
            this_token_matching_dict: dict[int, int] = {}
            tok_id = tok["id"]
            if isinstance(tok_id, int):
                if tok_id < next_conllu_tok_num:  # syntactic token within a multiword
                    continue
                this_token_matching_dict[tok_id] = next_id_to_assign
                next_conllu_tok_num = tok_id + 1
            elif isinstance(tok_id, tuple) and len(tok_id) == 3:
                start_tok_id, separator, end_tok_id = tok_id
                if (
                    separator == "."
                ):  # Empty nodes have no surface span to align to LM tokens.
                    continue
                elif separator == "-":
                    # we want to use the multiword token if it has a different surface form
                    # from its component syntactic tokens, otherwise ignore it
                    concatenated_syntactic_forms = "".join(
                        sentence[idx].get("form", "")
                        for idx in range(
                            tok_idx + 1, tok_idx + 2 + end_tok_id - start_tok_id
                        )
                    )
                    if tok.get("form") == concatenated_syntactic_forms:
                        continue
                    next_conllu_tok_num = end_tok_id + 1
                    for conllu_tok_num in range(start_tok_id, next_conllu_tok_num):
                        this_token_matching_dict[conllu_tok_num] = next_id_to_assign
                else:
                    logger.warning(
                        f"Invalid multiword ID {tok_id}, skipping sentence {identifier} ..."
                    )
                    return None
            else:
                logger.warning(
                    f"Invalid conllu ID {tok_id}, skipping sentence {identifier} ..."
                )
                return None
            form = tok.get("form")
            if form is None:
                logger.warning(
                    f"Could not retrieve form at character {cursor}, skipping sentence {identifier} ..."
                )
                return None
            tok_start = sentence_text.find(form, cursor)
            if tok_start == -1:
                logger.warning(
                    f"Could not align token {form!r} after character {cursor}, skipping sentence {identifier} ..."
                )
                return None
            tok_end = tok_start + len(form)
            cursor = tok_end

            matching_lm_token_idxs: list[int] = []
            for lm_idx, (lm_start, lm_end) in enumerate(piece.lm_offsets):
                if lm_start == lm_end:
                    continue
                if max(tok_start, lm_start) < min(tok_end, lm_end):
                    matching_lm_token_idxs.append(lm_idx)
            if len(matching_lm_token_idxs) > 0:
                matched_training_token = MatchedTrainingToken(
                    next_id_to_assign, (tok_start, tok_end), matching_lm_token_idxs
                )
                piece.training_tokens[next_id_to_assign] = matched_training_token
                token_matching_dict.update(this_token_matching_dict)
                next_id_to_assign += 1
            else:
                logger.warning(
                    f"Token {form!r} at offsets ({tok_start}, {tok_end}) "
                    f"matched no LM tokens in sentence {identifier}"
                )
                continue

        for tok in sentence:
            tok_id = tok["id"]
            if not isinstance(tok_id, int):
                continue
            if tok_id not in token_matching_dict:
                logger.warning(
                    f"Token ID {tok_id} not found in token_matching_dict in sentence {identifier}, skipping token"
                )
                continue
            if self.use_enhanced_ud:
                dep_tuples: list[tuple[str, int]] = tok.get("deps") or []
            else:
                dep_tuples = [(tok.get("deprel", ""), tok.get("head"))]
            for dep_repr, head_id in dep_tuples:
                dep = dep_repr.split(":")[0]
                if dep in labels:
                    if head_id is None or (
                        head_id != 0 and head_id not in token_matching_dict
                    ):
                        logger.warning(
                            f"Head token ID {head_id} not found in token_matching_dict in sentence {identifier}, skipping token"
                        )
                        continue
                    if head_id == 0:  # root
                        continue
                    polyprobe_tok_id = token_matching_dict[tok_id]
                    polyprobe_head_id = token_matching_dict[head_id]
                    if polyprobe_head_id < polyprobe_tok_id:
                        piece.training_labels.add(
                            TrainingLabel(
                                name=dep,
                                training_token_idxs=(
                                    polyprobe_head_id,
                                    polyprobe_tok_id,
                                ),
                                order=(1, 0),
                            )
                        )
                        assigned_training_labels_and_orders.add((dep, (1, 0)))
                    elif polyprobe_tok_id < polyprobe_head_id:
                        piece.training_labels.add(
                            TrainingLabel(
                                name=dep,
                                training_token_idxs=(
                                    polyprobe_tok_id,
                                    polyprobe_head_id,
                                ),
                                order=(0, 1),
                            )
                        )
                        assigned_training_labels_and_orders.add((dep, (0, 1)))
                    else:
                        # Discard dependencies whose endpoints map to the same training token
                        # (e.g. syntactic components merged under a UD multiword token).
                        # Distinct training tokens may share LM token indices; those dependencies remain.
                        continue
        return piece, assigned_training_labels_and_orders

    def _get_labelled_document_piece_list(
        self, repository: str, sentences: list[TokenList], labels: list[str]
    ) -> DocumentPieceList:
        """
        Generates a Polyprobe DocumentPieceList object from a list of conllu sentences.

        repository: the name of the UD repository.
        sentences: the conllu sentences.
        labels: the dependency labels to capture.
        """

        pieces: list[DocumentPiece] = []
        assigned_training_labels_and_orders: set[tuple[str, tuple[int, ...]]] = set()
        for sentence in sentences:
            piece_and_assigned_labels = self._get_document_piece_and_assigned_labels(
                repository, sentence, labels
            )
            if piece_and_assigned_labels is None:
                continue
            piece, piece_assigned_training_labels_and_orders = piece_and_assigned_labels
            pieces.append(piece)
            assigned_training_labels_and_orders.update(
                piece_assigned_training_labels_and_orders
            )
        return DocumentPieceList(
            pieces, self.lm_encoder.lm_name, assigned_training_labels_and_orders
        )

    def get_dataset(
        self,
        repository: str,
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
        Returns a (train, dev, test) tuple, with None for splits not requested.

        Requested counts apply to sentences sampled after length filtering.
        Sentences subsequently rejected during conversion are not replaced,
        so returned splits may contain fewer pieces. Pieces with no matching
        labels are retained.

        repository: the name of the UD repository.
        num_train_sentences: the number of sentences for which to attempt sampling into the train dataset split,
            or *0* if no train dataset split is required.
        num_dev_sentences: the number of sentences for which to attempt sampling into the dev dataset split,
            or *0* if no dev dataset split is required.
        num_test_sentences: the number of sentences for which to attempt sampling into the test dataset split,
            or *0* if no test dataset split is required.
        labels: the dependency labels to capture.
        trained_on_dataset_descriptions: a set of (dataset source, dataset identifier) tuples
            specifying the datasets on which the model being tested was trained. Only
            contains elements when the method is called from *get_test_dataset()*.
            Where an implementation derives train/dev/test splits itself, it must
            ensure that sentences that end up one split on one occasion cannot end up
            in another split on another occasion, and raise an exception if this cannot
            be guaranteed.
        """
        if "root" in labels:
            raise ValueError("The root relation is not supported.")
        sizes = (
            num_train_sentences,
            num_dev_sentences,
            num_test_sentences,
        )

        if not any(sizes):
            raise ValueError("At least one sentence must be requested.")

        repository_dir = Path(self.location) / repository
        if not repository_dir.is_dir():
            raise FileNotFoundError(f"{repository_dir} does not exist.")

        logger.info(
            f"Retrieving Universal Dependencies repository {repository} with max_tokens={self.max_tokens} and use_enhanced_ud={self.use_enhanced_ud}"
        )
        license_info = self._get_first_line_of_license_file(repository_dir)
        if license_info is not None:
            logger.info(f"First line of license file: '{license_info}'")

        required_file_missing = False

        def find(split: str, num_sentences: int) -> list[Path]:
            matches = sorted(
                repository_dir.glob(f"*-ud-{split}*conllu"), key=lambda path: path.name
            )

            if matches:
                return matches
            else:
                if num_sentences > 0:
                    nonlocal required_file_missing
                    required_file_missing = True
                return []

        trains = find("train", num_train_sentences)
        devs = find("dev", num_dev_sentences)
        tests = find("test", num_test_sentences)

        if not trains or not devs or not tests:
            for (
                datasource_name,
                datasource_identifier,
            ) in trained_on_dataset_descriptions:
                if (
                    datasource_name == type(self).__name__
                    and datasource_identifier == repository
                ):
                    raise ValueError(
                        f"The model being tested was trained using {repository}, "
                        "which does not contain all three train/dev/test splits, "
                        "meaning that Polyprobe derived splits from the existing data. "
                        "It is not possible to evaluate the same repository without the "
                        "risk of reusing sentences in test that were originally used "
                        "in train or dev."
                    )

        if not required_file_missing:
            if num_train_sentences > 0:
                train_sentences = self._get_sentences_from_separate_files(
                    trains, num_train_sentences
                )
            else:
                train_sentences = None
            if num_dev_sentences > 0:
                dev_sentences = self._get_sentences_from_separate_files(
                    devs, num_dev_sentences
                )
            else:
                dev_sentences = None
            if num_test_sentences > 0:
                test_sentences = self._get_sentences_from_separate_files(
                    tests, num_test_sentences
                )
            else:
                test_sentences = None

        else:
            (
                train_sentences,
                dev_sentences,
                test_sentences,
            ) = self._get_sentences_from_combined_files(
                trains + devs + tests,
                (num_train_sentences, num_dev_sentences, num_test_sentences),
            )

        if train_sentences is not None:
            train_document_piece_list = self._get_labelled_document_piece_list(
                repository, train_sentences, labels
            )
            if len(train_document_piece_list.pieces) == 0:
                raise ValueError(
                    f"No train document pieces extracted from {repository}."
                )
        else:
            train_document_piece_list = None

        if dev_sentences is not None:
            dev_document_piece_list = self._get_labelled_document_piece_list(
                repository, dev_sentences, labels
            )
            if len(dev_document_piece_list.pieces) == 0:
                raise ValueError(f"No dev document pieces extracted from {repository}.")
        else:
            dev_document_piece_list = None

        if test_sentences is not None:
            test_document_piece_list = self._get_labelled_document_piece_list(
                repository, test_sentences, labels
            )
            if len(test_document_piece_list.pieces) == 0:
                raise ValueError(
                    f"No test document pieces extracted from {repository}."
                )
        else:
            test_document_piece_list = None
        return (
            train_document_piece_list,
            dev_document_piece_list,
            test_document_piece_list,
        )

    def _filter_sentences_longer_than_max_tokens(
        self, sentences: list[TokenList]
    ) -> list[TokenList]:
        num_filtered_out = len([s for s in sentences if len(s) > self.max_tokens])
        if num_filtered_out > 0:
            max_len = max(len(s) for s in sentences)
            logger.warning(
                f"Filtered out {num_filtered_out} sentences longer than max_tokens={self.max_tokens}; the longest was {max_len} tokens."
            )
        return [s for s in sentences if len(s) <= self.max_tokens]
