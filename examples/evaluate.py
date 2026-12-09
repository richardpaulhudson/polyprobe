# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from util import get_timestamped_log_filename, load_manager_and_model

from polyprobe.config import (
    EvaluationDatasetConfig,
    EvaluationDatasetSourceConfig,
    RunConfig,
)
from polyprobe.logging_utils import logging_to_file

UNIVERSAL_DEPENDENCIES_DIR = (
    ""  # path under which the Universal Dependencies repos are checked out
)
OUTPUT_DIR = ""  # path to which to write the log file and plots

output_dir = Path(OUTPUT_DIR)
with logging_to_file(output_dir / get_timestamped_log_filename()):
    manager = load_manager_and_model()
    run_config = RunConfig(log_diagnostic_examples=True)
    evaluation_dataset_source_config = EvaluationDatasetSourceConfig(
        dataset_configs=[
            # add the downloaded Universal Dependencies repo names
            # EvaluationDatasetConfig("UD_German-HDT", "German"),
            # EvaluationDatasetConfig("UD_Polish-PDB", "Polish"),
        ],
        dataset_source_kwargs={"location": UNIVERSAL_DEPENDENCIES_DIR},
        # for some Universal Dependencies repos 500 may be slightly too many
        # and it may be necessary to reduce this number slightly
        num_test_sentences=500,
    )
    manager.evaluate(
        run_config=run_config,
        evaluation_dataset_source_config=evaluation_dataset_source_config,
        plots_dir=output_dir,
    )
