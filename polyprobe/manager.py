# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import logging
from pathlib import Path
from typing import cast

import torch
from torch import Tensor

from polyprobe.architecture_encoders.architecture_encoder import ArchitectureEncoder
from polyprobe.config import EvaluationDatasetSourceConfig, RunConfig
from polyprobe.evaluation import LabelEvaluator
from polyprobe.inferrer import PolyprobeInferrer
from polyprobe.lm_encoder import LMEncoder
from polyprobe.logging_utils import setup_console_logging
from polyprobe.model import PolyprobeModel
from polyprobe.registry import PolyprobeRegistry
from polyprobe.training.config import TrainingConfig, TrainingDatasetSourceConfig
from polyprobe.training.runner import PolyprobeTrainingRunner
from polyprobe.util import (
    DatasetEvaluationWithLabelModel,
    check_matplotlib_installed,
    empty_cache,
    get_device,
    get_label_model_description_log_lines,
    get_maximum_tensor_mebibytes,
    is_out_of_memory_error,
    plot_label_model_evaluation_curves,
)

logger = logging.getLogger(__name__)


class PolyprobeManager:
    """
    The facade class for Polyprobe training and inference.

    Documents are identified and manipulated by user-assigned tags. The labelling command select lists of documents via tag prefix,
    so it is important to structure the tag namespace in a conscious fashion: for example, if a document is assigned the tag "mydoc"
    and there are other documents assigned the tags "mydoc1" and "mydoc2", it will not be possible to specify labelling
    "mydoc" without also specifying "mydoc1" and "mydoc2".
    """

    def __init__(
        self,
        lm_name: str,
        *,
        device: torch.device | str | None = None,
        console_log_level: int = logging.INFO,
        architecture_encoder_types: set[type[ArchitectureEncoder]] | None = None,
        architectures_to_architecture_encoder_names: dict[str, str] | None = None,
    ) -> None:
        """
        lm_name: the HuggingFace name of the LM, e.g. "Qwen/Qwen3-4B".
        console_log_level: the log level for console output.
            (The log-file log level is determined when the logging_to_file() context manager is called.)
        architecture_encoder_types: a set of architecture encoder implementations to register before the
            language model is loaded.
        architectures_to_architecture_encoder_names: a dictionary containing the required mappings, or *None* to use the default dictionary.
            Must be set if *architecture_encoder_types* contains one or more classes.
        """
        setup_console_logging(level=console_log_level)
        if (
            architecture_encoder_types
            and architectures_to_architecture_encoder_names is None
        ):
            raise ValueError(
                "architectures_to_architecture_encoder_names is required when architecture_encoder_types is specified."
            )
        if device and isinstance(device, str):
            device = torch.device(device)
        self.device = device if device else get_device()
        self.registry = PolyprobeRegistry()
        if architecture_encoder_types:
            for architecture_encoder_type in architecture_encoder_types:
                self.registry.register(architecture_encoder_type)
        self.lm_name = lm_name
        self.model: PolyprobeModel | None = None
        self.lm_encoder = LMEncoder(
            self.registry,
            self.lm_name,
            self.device,
            architectures_to_architecture_encoder_names,
        )

    def set_model(self, model: PolyprobeModel) -> PolyprobeModel:
        """
        Sets the current model on this object. It must be based on the same LM as this object,
            otherwise a new Manager instance must be created.
        """
        self._check_same_lm(model.lm_name)
        self.model = model
        logger.info("Set model on manager.")
        return self.model

    def merge_model(self, second_model: PolyprobeModel) -> PolyprobeModel:
        """
        Merges a second model into the current model on this object. The two models must be
        based on the same LM and may not have any label models with the same labels and orders.
        The description of the current model remains unchanged.
        """
        if self.model is None:
            raise ValueError("There is no loaded model to merge into.")
        self._check_same_lm(second_model.lm_name)
        existing_labels_and_orders = {
            (lm.label, lm.order) for lm in self.model.label_models
        }
        new_labels_and_orders = {
            (lm.label, lm.order) for lm in second_model.label_models
        }
        common_labels_and_orders = set.intersection(
            existing_labels_and_orders, new_labels_and_orders
        )
        if len(common_labels_and_orders) > 0:
            raise ValueError(
                f"The two models cannot be merged because they have the following labels/orders in common: {common_labels_and_orders}"
            )
        head_infos = (
            second_model.head_infos
            if len(second_model.head_infos) > len(self.model.head_infos)
            else self.model.head_infos
        )
        label_models = [*self.model.label_models, *second_model.label_models]
        self.model = PolyprobeModel(
            self.model.lm_name, head_infos, label_models, self.model.description
        )
        logger.info("Merged models.")
        return self.model

    def save_model(
        self, filename: Path | str, save_incorrect_examples: bool = True
    ) -> None:
        """
        Saves the current model to a file.

        save_incorrect_examples: whether or not to save the highest-scoring negative examples and lowest-scoring positive examples alongside evaluation statistics.
            Should be set to *False* if you intend to share the model and do not own the copyright on the training data.
        """
        if self.model is None:
            raise ValueError("There is no loaded model to save.")
        model_dict = self.model.to_dict()
        if not save_incorrect_examples:
            for label_model in model_dict["label_models"]:
                evaluation = label_model["test_evaluation"]
                evaluation["highest_scoring_non_labelled_log_lines"] = []
                evaluation["lowest_scoring_labelled_log_lines"] = []
        torch.save(model_dict, filename)
        logger.info(f"Saved model to {filename}")

    def load_model(self, filename: Path | str, set: bool = True) -> PolyprobeModel:
        """
        Loads a model from a file and returns it. It must be based on the same LM as this object.

        set: if *True*, the loaded model is set on this object.
        """
        data = torch.load(filename, map_location="cpu", weights_only=True)
        self._check_same_lm(data["lm_name"])
        model = PolyprobeModel.from_dict(data)
        logger.info(f"Loaded model from {filename}")
        if set:
            self.set_model(model)
        return model

    def train(
        self,
        *,
        description: str | None = None,
        temp_dir: Path | str | None = None,
        run_config: RunConfig,
        training_dataset_source_config: TrainingDatasetSourceConfig,
        training_config: TrainingConfig,
        plots_dir: Path | str | None = None,
    ) -> PolyprobeModel | None:
        """
        Trains a new model consisting of label models for whatever label/order combinations have been applied to the specified documents.
        Returns *None* if none of the specified labels occurred sufficiently often
        in the corpus to allow training.

        description: an optional textual description of the training run to store on the generated models for display at inference time
            and for inclusion in log files.
        temp_dir: the directory to which to write the training and evaluation activations. For best results, this directory should be on an SSD.
            If temp_dir is *None*, the operating-system standard location for temporary files is used.
        run_config: the configuration with parameters shared with the evaluate() method.
        training_dataset_source_config: the configuration describing the training data.
        training_config: the configuration describing model training.
        plots_dir: the directory to which to save evaluation plots, or *None* if none are required. If this parameter is
            set, the matplotlib library must be available in the environment.
        """
        if plots_dir is not None:
            check_matplotlib_installed()
            if isinstance(plots_dir, str):
                plots_dir = Path(plots_dir)
        maximum_tensor_mebibytes = self._get_maximum_tensor_mebibytes(
            run_config.specified_maximum_tensor_mebibytes
        )
        if description:
            logger.info(f"Training run: {description}")
        else:
            logger.info("Training run")
        end_layer = (
            self.lm_encoder.head_infos[-1][0] + 1
            if training_config.end_layer is None
            else training_config.end_layer
        )
        if temp_dir is not None and isinstance(temp_dir, str):
            temp_dir = Path(temp_dir)
        runner = PolyprobeTrainingRunner(
            description=description,
            temp_dir=temp_dir,
            registry=self.registry,
            lm_encoder=self.lm_encoder,
            run_config=run_config,
            training_config=training_config,
            training_dataset_source_config=training_dataset_source_config,
            plots_dir=plots_dir,
            maximum_tensor_mebibytes=maximum_tensor_mebibytes,
            end_layer=end_layer,
            device=self.device,
        )
        model = runner.train()
        logger.debug("Model training complete")
        if model is None:
            logger.warning("No model was generated.")
        else:
            self.set_model(model)
        return model

    def plot(self, plots_dir: Path | str, *, description: str | None = None) -> None:
        """
        Saves evaluation plots for the currently loaded model. If this method is called, the matplotlib library
            must be available in the environment.
        plots_dir: the directory to which to save evaluation plots.
        description: a description to use for the plot titles, or *None* to use the description from the model.
        """
        if self.model is None:
            raise ValueError("No model has been set on the manager.")
        check_matplotlib_installed()
        if isinstance(plots_dir, str):
            plots_dir = Path(plots_dir)
        if description is None:
            description = self.model.description
        if description is None:
            description = ""
        for label_model in self.model.label_models:
            logger.info(
                f"Plotting curves for label {label_model.label} with order {label_model.order}"
            )
            scorer = self.registry.get_scorer_type(label_model.scorer_name)(
                **label_model.scorer_kwargs
            )
            plot_label_model_evaluation_curves(
                plots_dir,
                label_model,
                self.lm_encoder.head_infos,
                description,
                scorer.get_score_label(),
            )

    def evaluate(
        self,
        *,
        description: str | None = None,
        run_config: RunConfig,
        evaluation_dataset_source_config: EvaluationDatasetSourceConfig,
        plots_dir: Path | str | None = None,
    ) -> None:
        """
        Evaluates a test dataset using the currently loaded model.

        description: a textual description of the evaluation run to include in log files.
        run_config: the configuration containing parameters shared with the train() method.
        evaluation_dataset_source_config: the configuration containing parameters describing the evaluation data.
        plots_dir: the directory to which to save evaluation plots, or *None* if none are required. If this parameter is
            set, the matplotlib library must be available in the environment.
        """
        with torch.inference_mode():
            if self.model is None:
                raise ValueError("No model has been set on the manager.")
            for label_model in self.model.label_models:
                if label_model.num_head_results_to_pool < 1:
                    raise ValueError(
                        f"Cannot evaluate label {label_model.label!r}: "
                        f"num_head_results_to_pool must be positive, "
                        f"got {label_model.num_head_results_to_pool}."
                    )
            maximum_tensor_mebibytes = self._get_maximum_tensor_mebibytes(
                run_config.specified_maximum_tensor_mebibytes
            )
            if description:
                logger.info(f"Evaluation run: {description}")
            else:
                logger.info("Evaluation run")
            if plots_dir is not None:
                check_matplotlib_installed()
                if isinstance(plots_dir, str):
                    plots_dir = Path(plots_dir)
            labels = list(
                {label_model.label for label_model in self.model.label_models}
            )
            trained_on_dataset_descriptions = set().union(
                *[
                    label_model.trained_on_dataset_descriptions
                    for label_model in self.model.label_models
                ]
            )
            dataset_source = self.registry.get_dataset_source_type(
                evaluation_dataset_source_config.dataset_source_name
            )(
                self.lm_encoder,
                run_config.seed,
                evaluation_dataset_source_config.dataset_source_kwargs,
            )
            test_piece_lists = [
                dataset_source.get_test_dataset(
                    dataset_config.identifier,
                    evaluation_dataset_source_config.num_test_sentences,
                    labels,
                    trained_on_dataset_descriptions,
                )
                for dataset_config in evaluation_dataset_source_config.dataset_configs
            ]

            for label_model in self.model.label_models:
                index_tuple_selector = self.registry.get_index_tuple_selector_type(
                    label_model.index_tuple_selector_name
                )(**label_model.index_tuple_selector_kwargs)
                scorer = self.registry.get_scorer_type(label_model.scorer_name)(
                    **label_model.scorer_kwargs
                )
                truther = self.registry.get_truther_type(label_model.truther_name)(
                    **label_model.truther_kwargs
                )
                truther.check_label_and_order(label_model.label, label_model.order)
                label_evaluator = LabelEvaluator(
                    self.registry,
                    self.lm_encoder,
                    run_config,
                    label_model.probe_name,
                    label_model.probe_kwargs,
                    label_model.probe_component_names,
                    maximum_tensor_mebibytes,
                    self.device,
                )

                dataset_evaluations: list[DatasetEvaluationWithLabelModel] = []
                for dataset_config_idx, dataset_config in enumerate(
                    evaluation_dataset_source_config.dataset_configs
                ):
                    logger.info(
                        f"Evaluating dataset {dataset_config.label} with label {label_model.label} and order {label_model.order}:"
                    )
                    index_tuples_list: list[Tensor] = []
                    truths_list: list[Tensor] = []
                    found = False
                    pieces = test_piece_lists[dataset_config_idx].pieces
                    for piece in pieces:
                        training_labels = piece.get_training_labels(
                            label_model.label, label_model.order
                        )
                        this_piece_index_tuples = index_tuple_selector.get_index_tuples(
                            piece, len(label_model.order)
                        )
                        this_piece_truths, this_piece_index_tuples = truther.get_truths(
                            piece, this_piece_index_tuples, training_labels
                        )
                        this_piece_found = this_piece_truths.sum() > 0
                        if this_piece_found:
                            found = True
                        index_tuples_list.append(this_piece_index_tuples)
                        truths_list.append(this_piece_truths)
                    if found:
                        for log_line in get_label_model_description_log_lines(
                            label_model, self.lm_encoder.head_infos
                        ):
                            logger.info(log_line)

                        if plots_dir is not None:
                            max_heads_to_pool = min(
                                run_config.max_heads_to_pool, label_model.num_heads
                            )
                            if max_heads_to_pool > label_model.num_head_results_to_pool:
                                logger.info(
                                    f"The first {max_heads_to_pool} heads will be evaluated in order to plot the curves."
                                )
                        progress_desc = "Evaluating label model"
                        label_evaluation = None
                        if plots_dir is not None:
                            unpooled_evaluations, pooled_evaluations = (
                                label_evaluator.evaluate_label_model_across_pooling_prefixes(
                                    label_model,
                                    scorer,
                                    pieces,
                                    index_tuples_list,
                                    truths_list,
                                    run_config.show_progress,
                                    progress_desc,
                                )
                            )
                            dataset_evaluations.append(
                                DatasetEvaluationWithLabelModel(
                                    dataset_config,
                                    [e.score for e in unpooled_evaluations],
                                    [e.score for e in pooled_evaluations],
                                    pooled_evaluations[0].num_positive_index_tuples,
                                    pooled_evaluations[0].positive_prevalence,
                                )
                            )
                            selected = label_model.num_head_results_to_pool
                            if selected <= len(pooled_evaluations):
                                label_evaluation = pooled_evaluations[selected - 1]
                        if label_evaluation is None:
                            label_evaluation = label_evaluator.evaluate_label_model_at_selected_pooling(
                                label_model,
                                pieces,
                                index_tuples_list,
                                truths_list,
                                run_config.show_progress,
                                progress_desc,
                            )
                        log_lines = (
                            label_evaluator.get_label_model_evaluation_log_lines(
                                label_evaluation,
                            )
                        )
                        for log_line in log_lines:
                            logger.info(log_line)

                    else:
                        logger.info(
                            f"No document pieces were found with label {label_model.label} and order {label_model.order}"
                        )
                if plots_dir is not None:
                    plot_label_model_evaluation_curves(
                        plots_dir,
                        label_model,
                        self.lm_encoder.head_infos,
                        description,
                        scorer.get_score_label(),
                        dataset_evaluations,
                    )

    def inference_console(
        self,
        recall_threshold_overrides: dict[str, int] | None = None,
        *,
        expand_subwords: bool = True,
        merge_adjacent_findings: bool = False,
        max_chars: int = 500,
    ) -> None:
        """
        Opens an interactive console where entered texts are analyzed using the currently loaded model: displays all positions within each text where each label model scores higher
            than a specified percentage recall threshold, merging together contiguous findings such as two tokens within a word that both attend to some other token.

        recall_threshold_overrides: a dictionary from labels to thresholds. Each specified threshold must be a multiple
            of 5 up to 100; for example, a threshold of 30 means 'the logit above which the top 30% of positive index tuples in
            the test split scored'. For labels for which no threshold is specified, the threshold is used where the best f1
            score was obtained for the test split. These cutoffs determine only which findings are displayed for new sentences
            entered into the inference console; they do not affect probe training, model selection or reported average precision.
            For this purpose, the test split serves as a calibration set for a fourth, independently supplied set of data
            consisting of sentences entered ad hoc by the inference-console user. The dictionary may not specify labels for
            which there are no label models in the model.
        expand_subwords: *True* if subwords in results should be expanded to the words that contain them provided
            that other dimensions do not contain subwords with the same containing word; only has an effect if
            *model* contains a label model with label '_subword'; findings that become identical after expansion are
            deduplicated, retaining the strictest threshold met; *False* if label models with label '_subword' should
            be ignored.
        merge_adjacent_findings: *True* if findings should be merged that are identical in all dimensions except one,
            and adjacent in that dimension; *False* otherwise.
        max_chars: the maximum number of characters accepted as an input sentence: necessary to avoid the process being killed because of
            an OOM.
        """
        if self.model is None:
            raise ValueError("There is no model loaded.")
        inferrer = PolyprobeInferrer(
            self.registry,
            self.lm_encoder,
            self.model,
            expand_subwords,
            merge_adjacent_findings,
            self.device,
        )
        self._print_model_info(
            recall_threshold_overrides, expand_subwords, merge_adjacent_findings
        )
        print("Enter the text to analyze, or exit() to exit")
        print()
        while True:
            input_text = input()
            if input_text == "exit()":
                break
            if len(input_text) > max_chars:
                print(
                    f"Console input is {len(input_text)} characters long; the maximum is {max_chars} characters. "
                    "You can alter the maximum via the max_chars parameter when calling console(), "
                    "although very long sentences are liable to lead to the process being killed because of memory exhaustion."
                )
                print()
                continue
            try:
                input_text.encode("utf-8", errors="strict")
            except UnicodeEncodeError:
                print(
                    "Console input contains invalid Unicode, probably caused by "
                    "deleting a multibyte character in the terminal.\nTip: when "
                    "you delete an accented character, delete the character before "
                    "it as well before continuing typing."
                )
                print()
                continue

            print()
            piece = self.lm_encoder.create_document_piece(input_text, "")
            with torch.inference_mode():
                try:
                    compressed_findings_list = inferrer.analyze(
                        piece, recall_threshold_overrides
                    )
                except RuntimeError as e:
                    if is_out_of_memory_error(e):
                        print("Out of memory (probably because sentence was too long).")
                        print()
                        empty_cache(self.device)
                        continue
                    else:
                        raise
            if len(compressed_findings_list) == 0:
                print("Nothing found")
            else:
                for compressed_finding in compressed_findings_list:
                    print(compressed_finding)
            print()

    def _print_model_info(
        self,
        recall_threshold_overrides: dict[str, int] | None,
        expand_subwords: bool,
        merge_adjacent_findings: bool,
    ) -> None:
        model = cast(PolyprobeModel, self.model)
        if model.description is not None:
            print(f"Model description: {model.description}")
        print(
            "Adjacent findings, i.e. findings that are identical in all dimensions but one, and adjacent in that dimension, are "
            + ("being merged." if merge_adjacent_findings else "NOT being merged.")
        )
        for label_model in model.label_models:
            for log_line in get_label_model_description_log_lines(
                label_model, self.lm_encoder.head_infos
            ):
                print(log_line)
            if label_model.label == "_subword":
                if expand_subwords:
                    print("Subwords are being expanded to their containing words.")
                else:
                    print(
                        "Subwords are not being expanded to their containing words, i.e. this model is being ignored."
                    )
            if label_model.num_head_results_to_pool != len(
                label_model.test_evaluation.head_nums
            ):
                print(
                    "Not displaying evaluation statistics as the number of heads being pooled does not correspond to the test evaluation."
                )
            else:
                if (
                    recall_threshold_overrides is not None
                    and label_model.label in recall_threshold_overrides
                ):
                    percent_threshold = recall_threshold_overrides[label_model.label]
                else:
                    percent_threshold = None

                if percent_threshold is not None:
                    print(
                        label_model.test_evaluation.get_stats_log_line_for_recall_threshold(
                            percent_threshold
                        )
                    )
                else:
                    for (
                        log_line
                    ) in label_model.test_evaluation.get_overall_stats_log_lines(False):
                        print(log_line)
            print()

    def _check_same_lm(self, loaded_lm_name: str) -> None:
        if self.lm_name != loaded_lm_name:
            raise ValueError(
                f"Manager is for LM {self.lm_name}, but the loaded model is for LM {loaded_lm_name}"
            )

    def _get_maximum_tensor_mebibytes(
        self, specified_maximum_tensor_mebibytes: int | None
    ) -> int:
        if specified_maximum_tensor_mebibytes is not None:
            logger.info(
                f"Maximum tensor memory specified as {specified_maximum_tensor_mebibytes}MiB."
            )
            return specified_maximum_tensor_mebibytes
        else:
            maximum_tensor_mebibytes = get_maximum_tensor_mebibytes(self.device)
            logger.info(
                f"Maximum tensor memory measured as {maximum_tensor_mebibytes}MiB."
            )
            return maximum_tensor_mebibytes
