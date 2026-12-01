# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import gc
import hashlib
import logging
import re
import sys
from bisect import bisect_right
from dataclasses import dataclass
from itertools import accumulate, cycle
from pathlib import Path
from typing import Any, cast

import psutil
import torch
from torch import Tensor

from polyprobe.activations import ActivationStore, ActivationType
from polyprobe.config import EvaluationDatasetConfig
from polyprobe.document import DocumentPiece
from polyprobe.lm_encoder import LMEncoder
from polyprobe.model import DatasetSourceUsage, PolyprobeLabelModel
from polyprobe.probe_components.probe_component import ProbeComponent
from polyprobe.probes.probe import Probe

logger = logging.getLogger(__name__)

# The maximum proportion of available CPU or MPS memory the process may attempt to allocate to tensors
MEMORY_QUOTIENT = 0.7


def get_device() -> torch.device:
    """
    Returns the optimal device for training and evaluation on the available hardware.
    """
    if sys.platform == "darwin" and torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    logger.info(f"Using {device}.")
    return torch.device(device)


def empty_cache(device: torch.device) -> None:
    gc.collect()
    match device.type:
        case "cuda":
            torch.cuda.empty_cache()
        case "mps":
            torch.mps.empty_cache()
        case _:  # cpu
            pass


def get_index_of_first_head_on_or_above_layer(
    head_infos: list[tuple[int, int]], layer: int, is_end: bool
) -> int:
    """Returns the index of the first head on or above a specified layer.

    head_infos: a list of (<layer no>, <head no>) tuples describing the head at each head index.
        In architectures where not all layers are attention layers, not every layer
        will have entries in the list.
    layer: the specified layer.
    is_end: if *True*, the situation is supported where the specified layer is one more than
        the highest available layer, enabling the index to be used for end of range.
    """
    if is_end and head_infos[-1][0] + 1 == layer:
        return len(head_infos)
    index = next((i for i in range(len(head_infos)) if layer <= head_infos[i][0]), None)
    if index is None:
        raise ValueError(f"No heads on or above layer {layer} found.")
    return index


def describe_head_index(index: int, head_infos: list[tuple[int, int]]) -> str:
    """Returns the <layer.head> representation of a head number index."""
    if not 0 <= index < len(head_infos):
        raise ValueError(
            f"Head index {index} was specified, but the document only has {len(head_infos)} heads."
        )
    return f"{head_infos[index][0]}.{head_infos[index][1]}"


SPECIAL_CHAR_LABEL = "<special char>"


def get_activation_tuples_representation(
    piece: DocumentPiece,
    activation_tuples: list[tuple[int, int]],
    order: tuple[int, ...],
) -> str:
    """Returns a human-readable representation of an attention relationship between 1..n activation tuples where
        each activation tuple has the form (token start index, token end index).

    piece: the containing document piece.
    activation_tuples: the activation tuples taking part in the attention relationship.
    order: the direction of the attention relationship.
    """
    assert len(activation_tuples) == len(order)
    dim_reprs: list[str] = []
    for dim in order:
        token_start, token_end = activation_tuples[dim]
        start = piece.lm_offsets[token_start]
        end = piece.lm_offsets[token_end]
        text = piece.text[start[0] : end[1]]
        if start[0] == start[1]:
            if len(text) == 0:
                text = SPECIAL_CHAR_LABEL
            else:
                text = f"{SPECIAL_CHAR_LABEL} {text}"
        if token_start != token_end and end[0] == end[1]:
            if len(text) == 0:
                text = SPECIAL_CHAR_LABEL
            else:
                text = f"{text} {SPECIAL_CHAR_LABEL}"
        dim_reprs.append(f"{text} ({start[0]}: {end[1]})")
    return " -> ".join(dim_reprs)


def get_label_model_description_log_lines(
    label_model: PolyprobeLabelModel, head_infos: list[tuple[int, int]]
) -> list[str]:
    log_lines = [
        f"Label model for label {label_model.label} and order {label_model.order}"
    ]
    log_lines.append(
        f"Probe {label_model.probe_name} with kwargs {label_model.probe_kwargs}"
    )
    log_lines.append(f"Probe components {label_model.probe_component_names}")
    log_lines.append(
        f"Pooler {label_model.pooler_name} with kwargs {label_model.pooler_kwargs}"
    )
    log_lines.append(
        f"Index tuple selector {label_model.index_tuple_selector_name} with kwargs {label_model.index_tuple_selector_kwargs}"
    )
    log_lines.append(
        f"Truther {label_model.truther_name} with kwargs {label_model.truther_kwargs}"
    )
    log_lines.append(
        f"Scorer {label_model.scorer_name} with kwargs {label_model.scorer_kwargs}"
    )
    log_lines.append(
        f"Using {label_model.num_head_results_to_pool} heads: "
        + "; ".join(
            describe_head_index(head_num, head_infos)
            for head_num in label_model.head_nums[
                : label_model.num_head_results_to_pool
            ]
        )
    )
    return log_lines


def get_required_activation_types(
    probe_components: list[ProbeComponent],
) -> set[ActivationType]:
    """
    Returns the activation types required by a list of probe components.
    """
    return set().union(*(pc.get_required_activation_types() for pc in probe_components))


def get_probe_components(
    registry: "PolyprobeRegistry", component_names: list[str]  # type: ignore[name-defined]
) -> list[ProbeComponent]:
    """
    Returns the currently registered probe components.
    """
    return [registry.get_probe_component_type(pcn)() for pcn in component_names]


def is_out_of_memory_error(e: RuntimeError) -> bool:
    """
    Determines whether a runtime error is to be classified as an OOM based on its textual content.
    """
    text = str(e).lower()

    if "same device" in text:
        return False

    memory_error_patterns = (
        "out of memory",
        "not enough memory",
        "can't allocate memory",
        "defaultcpuallocator",
        "invalid buffer size",
        "mpsgraph does not support tensor dims larger than int_max",
    )

    return any(pattern in text for pattern in memory_error_patterns)


def get_index_tuple_boundaries(index_tuples_list: list[Tensor]) -> list[int]:
    """
    Returns the cumulative offsets of the index tuples associated with a list of
        document pieces, starting with 0 and ending with the end offset for the final document piece.
    """
    return list(
        accumulate(
            (index_tuples.shape[0] for index_tuples in index_tuples_list),
            initial=0,
        )
    )


def get_batch_end(
    index_tuple_boundaries: list[int],
    index_tuple_batch_size: int,
    start_piece_idx: int,
    max_num_docs: int | None = None,
) -> int:
    """
    Determines the exclusive end index of the final document piece in the next batch, taking into account the number of
        index tuples associated with each document piece.

    index_tuple_boundaries: the cumulative offsets of the index tuples for each document piece, starting with 0 and
        ending with the end offset for the final document piece.
    index_tuple_batch_size: the maximum number of index tuples permitted in a batch.
    start_piece_idx: the index of the first document piece in the batch.
    max_num_docs: an optional upper bound on the number of documents in the batch.
    """
    target = index_tuple_boundaries[start_piece_idx] + index_tuple_batch_size

    end_piece_idx = bisect_right(index_tuple_boundaries, target) - 1
    if max_num_docs is not None and end_piece_idx - start_piece_idx > max_num_docs:
        end_piece_idx = start_piece_idx + max_num_docs
    if start_piece_idx == end_piece_idx:
        raise ValueError(
            "A single document piece contains more index tuples than the index-tuple batch size. Consider lowering the value of max_tokens in the dataset source."
        )

    return end_piece_idx


def get_maximum_tensor_mebibytes(device: torch.device) -> int:
    """
    Returns the number of mebibytes of memory that this process should attempt to
    allocate to tensors.

    The CPU result is constrained by both the operating system's currently available
    memory and, on a best-effort basis, any applicable cgroup/container memory
    limit. This allows the function to account for environments such as Kubernetes,
    where the memory available to a container may be substantially less than the
    host's available memory. Container limits are detected on a best-effort basis
    because their availability and representation depend on the runtime and cgroup
    configuration: if no applicable limit can be determined, the operating system's
    available memory is returned. The CPU figure is multiplied by MEMORY_QUOTIENT to
    reduce the likelihood of memory being exhausted, which could cause the process
    to be killed or to hang.

    On MPS, the available memory is also multiplied by MEMORY_QUOTIENT and the smaller
    of the scaled CPU and scaled MPS figures is returned.

    The CUDA result deliberately avoids using MEMORY_QUOTIENT, because the *BatchSizeManager*
    progressively reduces the batch size until one is found that fits, and we wish
    to use the GPU as efficiently as possible. For CUDA, the smaller of the scaled CPU
    and non-scaled CUDA figures is returned. (The way the library is structured means
    that it is unable to efficiently use setups where the available GPU memory exceeds
    the available CPU memory.)
    """
    available_bytes = psutil.virtual_memory().available

    # Common cgroup-v2/container layout.
    memory_max = Path("/sys/fs/cgroup/memory.max")
    memory_current = Path("/sys/fs/cgroup/memory.current")
    try:
        if memory_max.exists() and memory_current.exists():
            max_text = memory_max.read_text().strip()

            if max_text != "max":
                limit = int(max_text)
                current = int(memory_current.read_text().strip())
                cgroup_available = max(0, limit - current)
                available_bytes = min(available_bytes, cgroup_available)
    except (OSError, ValueError):
        logger.debug(
            "Could not determine cgroup memory availability; "
            "using operating-system availability.",
            exc_info=True,
        )
    available_bytes = int(available_bytes * MEMORY_QUOTIENT)

    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        allocated = torch.cuda.memory_allocated(device)
        reserved = torch.cuda.memory_reserved(device)
        reusable_cache = max(0, reserved - allocated)
        available_bytes = min(available_bytes, total, free + reusable_cache)
    elif device.type == "mps":
        free = int(
            max(
                0,
                torch.mps.recommended_max_memory()
                - torch.mps.driver_allocated_memory(),
            )
            * MEMORY_QUOTIENT
        )
        available_bytes = min(available_bytes, free)

    return int(available_bytes / 1024 / 1024)


def get_probe_input_capacity(
    activation_store: ActivationStore,
    lm_encoder: LMEncoder,
    probe_type: type[Probe],
    probe_kwargs: dict[str, Any],
    probe_components: list[ProbeComponent],
    maximum_tensor_mebibytes: int,
    device: torch.device,
) -> int:
    """
    Ascertains the maximum value of heads * index_tuples to attempt as a batch size, taking into account a quirk of MPS
    with respect to permissible tensor dimension sizes.
    """
    probe = probe_type(
        probe_components, [0], lm_encoder.head_infos, device, **probe_kwargs
    )
    probe_input_capacity = max(
        1,
        (maximum_tensor_mebibytes * 1024 * 1024)
        // probe.get_total_component_byte_width(activation_store),
    )
    if device.type == "mps":
        dim_constrained_probe_input_capacity = int(
            torch.iinfo(torch.int32).max
            / probe.get_total_component_input_dimension(activation_store)
        )
        if dim_constrained_probe_input_capacity < probe_input_capacity:
            logger.info(
                f"Reducing the maximum permissible (heads * index_tuples) size from {probe_input_capacity} to {dim_constrained_probe_input_capacity} "
                "because MPSGraph does not support tensor dims larger than INT_MAX."
            )
            probe_input_capacity = dim_constrained_probe_input_capacity
    return probe_input_capacity


def get_config_dict_log_lines(config_dict_label: str, config_dict: Any) -> list[str]:
    """Returns a textual representation of a configuration dictionary for logging."""
    log_lines = [f"{config_dict_label}:"]
    for k, v in config_dict.__dict__.items():
        log_lines.append(f"\t{k}: {v}")
    return log_lines


def check_matplotlib_installed() -> None:
    try:
        import matplotlib
    except ImportError:
        raise RuntimeError(
            "plots_dir was set, but matplotlib is not available. Please install the 'plot' optional dependencies."
        )


@dataclass
class DatasetEvaluationWithLabelModel:
    """
    The results of evaluating a dataset with a label model (not serializable, intended for
    temporary use when evaluating a dataset and plotting curves).

    dataset_config: the configuration of the dataset to evaluate.
    unpooled_evaluation_scores: the scores achieved at individual heads; index-matched to the
        head_nums in the label model.
    pooled_evaluation_scores: the scores achieved by pooling the logits returned at the first
        n heads; index-matched to the head nums in the label model.
    num_positive_index_tuples: the number of positively labelled index tuples in the dataset.
    positive_prevalence: the proportion of positively labelled index tuples in the dataset.
    """

    dataset_config: EvaluationDatasetConfig
    unpooled_evaluation_scores: list[float]
    pooled_evaluation_scores: list[float]
    num_positive_index_tuples: int
    positive_prevalence: float


def plot_label_model_evaluation_curves(
    output_dir: Path,
    label_model: PolyprobeLabelModel,
    head_infos: list[tuple[int, int]],
    description: str | None,
    scorer_label: str,
    dataset_evaluations: list[DatasetEvaluationWithLabelModel] | None = None,
) -> None:
    """
    Plot individual-head and cumulative pooled evaluation curves as both PNG and SVG.

    Train, dev and test scores are taken from *label_model*.

    Optionally, one or additional pairs of unpooled/pooled score curves can be
    supplied showing evaluation against external datasets.
    """

    def get_split_name_legend(split_name: str) -> str:
        if split_name in ("train", "dev", "test"):
            return f"{split_name} ({label_model.num_positive_index_tuples[cast(DatasetSourceUsage, split_name)]} / {label_model.positive_prevalences[cast(DatasetSourceUsage, split_name)]:.5f})"
        else:
            dataset_evaluation = split_names_to_dataset_evaluations[split_name]
            return f"{split_name} ({dataset_evaluation.num_positive_index_tuples} / {dataset_evaluation.positive_prevalence:.5f})"

    import matplotlib.pyplot as plt
    from matplotlib.colors import TABLEAU_COLORS
    from matplotlib.lines import Line2D

    order_repr = "-".join(str(i) for i in label_model.order)
    filename_stem = f"{label_model.label}-{order_repr}"
    if re.fullmatch(r"[A-Za-z0-9_-]{1,200}", filename_stem) is None:
        digest = hashlib.sha256(filename_stem.encode("utf-8")).hexdigest()
        filename_stem = f"label-model.{digest}"
    title = f"{label_model.label} — order {label_model.order}"
    if description:
        title = f"{description}\n{title}"

    split_scores = {
        "train": (
            label_model.unpooled_evaluation_scores["train"],
            label_model.pooled_evaluation_scores["train"],
        ),
        "dev": (
            label_model.unpooled_evaluation_scores["dev"],
            label_model.pooled_evaluation_scores["dev"],
        ),
        "test": (
            label_model.unpooled_evaluation_scores["test"],
            label_model.pooled_evaluation_scores["test"],
        ),
    }

    colors = {
        "train": "tab:blue",
        "dev": "tab:orange",
        "test": "tab:green",
    }

    extra_color_cycle = cycle(
        color
        for color in TABLEAU_COLORS
        if color not in {"tab:blue", "tab:orange", "tab:green", "tab:red"}
    )

    split_names_to_dataset_evaluations: dict[str, DatasetEvaluationWithLabelModel] = {}
    if dataset_evaluations is not None:
        for dataset_evaluation in dataset_evaluations:
            split_names_to_dataset_evaluations[
                dataset_evaluation.dataset_config.label
            ] = dataset_evaluation
            split_scores[dataset_evaluation.dataset_config.label] = (
                dataset_evaluation.unpooled_evaluation_scores,
                dataset_evaluation.pooled_evaluation_scores,
            )
            colors[dataset_evaluation.dataset_config.label] = next(extra_color_cycle)

    for split_name, (unpooled, pooled) in split_scores.items():
        if not unpooled or not pooled:
            raise ValueError(
                f"Cannot plot evaluation curves with no scores for {split_name}."
            )

    num_heads = max(
        len(series) for curves in split_scores.values() for series in curves
    )
    if num_heads > len(label_model.head_nums):
        raise ValueError(
            f"There are {num_heads} evaluation scores but the label model "
            f"contains only {len(label_model.head_nums)} heads."
        )

    head_nums = label_model.head_nums[:num_heads]
    head_labels = [describe_head_index(head_num, head_infos) for head_num in head_nums]

    x = list(range(num_heads))

    # Around 20 inches for the normal 100-head case. This is deliberately
    # wide so every head label can remain visible when rotated vertically.
    figure_width = max(12.0, min(24.0, num_heads * 0.20))
    figure_height = 7.0

    fig, ax = plt.subplots(
        figsize=(figure_width, figure_height),
    )
    ax.set_title(
        title,
        fontsize=14,
        pad=12,
    )

    for split_name, (unpooled_scores, pooled_scores) in split_scores.items():
        color = colors[split_name]
        for scores, linestyle, linewidth in (
            (pooled_scores, "-", 1.8),
            (unpooled_scores, ":", 1.5),
        ):
            ax.plot(
                range(len(scores)),
                scores,
                color=color,
                marker="o" if len(scores) == 1 else None,
                linestyle=linestyle,
                linewidth=linewidth,
            )

    selected_idx = label_model.num_head_results_to_pool - 1

    if 0 <= selected_idx < num_heads:
        ax.axvline(
            selected_idx,
            linestyle="--",
            linewidth=1.2,
            alpha=0.7,
        )

    ax.set_xlabel("head")
    ax.set_ylabel(scorer_label)

    ax.set_xticks(x)
    ax.set_xticklabels(
        head_labels,
        rotation=90,
        fontsize=7,
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    split_handles = [
        Line2D(
            [0],
            [0],
            color=colors[split_name],
            linewidth=2,
            label=get_split_name_legend(split_name),
        )
        for split_name in split_scores
    ]

    type_handles = [
        Line2D(
            [0],
            [0],
            linestyle="-",
            linewidth=2,
            label="Cumulative pooled",
        ),
        Line2D(
            [0],
            [0],
            linestyle=":",
            linewidth=2,
            label="Individual head",
        ),
        Line2D(
            [0],
            [0],
            linestyle="--",
            linewidth=1.2,
            label="Dev-selected pool size",
        ),
    ]

    split_legend = ax.legend(
        handles=split_handles,
        title="Dataset (num pos / pos prev)",
        loc="upper right",
    )
    ax.add_artist(split_legend)

    ax.legend(
        handles=type_handles,
        title="Result",
        loc="lower right",
    )

    fig.tight_layout()

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    png_path = output_dir / f"{filename_stem}.png"
    svg_path = output_dir / f"{filename_stem}.svg"

    fig.savefig(
        png_path,
        dpi=150,
        bbox_inches="tight",
    )
    fig.savefig(
        svg_path,
        bbox_inches="tight",
    )

    plt.close(fig)
