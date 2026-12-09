# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from util import get_timestamped_log_filename

from polyprobe import PolyprobeManager, logging_to_file
from polyprobe.config import RunConfig
from polyprobe.training.config import TrainingConfig, TrainingDatasetSourceConfig

UNIVERSAL_DEPENDENCIES_DIR = ""
# path under which the Universal Dependencies repos are checked out

OUTPUT_DIR = ""  # path to which to write the log file, model and plots
LM_NAME = "Qwen/Qwen3-4B"  # change to another language model if so desired
DESCRIPTION = "Section 5 example run"  # string saved with the model to identify it
MODEL_FILENAME = "section5_model.pt"  # change as desired

output_dir = Path(OUTPUT_DIR)
with logging_to_file(output_dir / get_timestamped_log_filename()):
    manager = PolyprobeManager(LM_NAME)
    run_config = RunConfig()
    training_config = TrainingConfig(
        probe_component_names=(
            "LeftKProbeComponent",
            "RightQProbeComponent",
            "RotQxRotKProbeComponent",  # change to "QxKProbeComponent" for facebook/opt-125m
        ),
        pooler_name="MeanPooler",
        max_epochs=200000,
        min_pos_labels=200,
        evaluate_every_n_epochs=1000,
        truther_name="LastToLastTruther",
        probe_name="LinearProbe",
    )
    training_dataset_source_config = TrainingDatasetSourceConfig(
        dataset_source_kwargs={"location": UNIVERSAL_DEPENDENCIES_DIR},
        dataset_identifiers=["UD_English-EWT"],
        labels=["nsubj", "obj"],
    )
    relationships_model = manager.train(
        description=DESCRIPTION,
        run_config=run_config,
        training_config=training_config,
        training_dataset_source_config=training_dataset_source_config,
        plots_dir=output_dir,
    )

    training_config.truther_name = "SubwordTruther"
    training_dataset_source_config.labels = ["_subword"]

    subword_model = manager.train(
        description=DESCRIPTION,
        run_config=run_config,
        training_config=training_config,
        training_dataset_source_config=training_dataset_source_config,
        plots_dir=output_dir,
    )

    if subword_model is not None and relationships_model is not None:
        manager.merge_model(relationships_model)

    if subword_model is not None or relationships_model is not None:
        manager.save_model(output_dir / MODEL_FILENAME, save_diagnostic_examples=True)
