# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

from typing import cast

import pytest
import torch

from polyprobe.registry import PolyprobeRegistry


@pytest.mark.parametrize(
    "pooler_name, input, num_head_results, error, output, error_msg",
    [
        ("PassthroughPooler", [[1, 2, 3]], 1, False, [1, 2, 3], None),
        ("PassthroughPooler", [[1, 2, 3], [4, 5, 6]], 1, False, [1, 2, 3], None),
        (
            "PassthroughPooler",
            [[1, 2, 3], [4, 5, 6]],
            2,
            True,
            None,
            "num_head_results==2, but the pooler PassthroughPooler can pool a maximum of 1 head results.",
        ),
        ("MeanPooler", [[1, 2, 3]], 1, False, [1, 2, 3], None),
        ("MeanPooler", [[2, 3, 4], [4, 5, 6]], 2, False, [3, 4, 5], None),
        (
            "MeanPooler",
            [[2, 3, 4], [4, 5, 6]],
            3,
            True,
            None,
            "num_head_results==3, but there are only 2 head results to pool.",
        ),
        ("MaxPooler", [[1, 2, 3]], 1, False, [1, 2, 3], None),
        (
            "MaxPooler",
            [[2, 3, 4], [4, 5, 6]],
            3,
            True,
            None,
            "num_head_results==3, but there are only 2 head results to pool.",
        ),
    ],
)
def test_pooler(
    registry: PolyprobeRegistry,
    pooler_name: str,
    input: list[list[int]],
    num_head_results: int,
    error: bool,
    output: list[int] | None,
    error_msg: str | None,
) -> None:
    pooler = registry.get_pooler_type(pooler_name)()
    input_tensor = torch.tensor(input, dtype=torch.float32)
    if error:
        with pytest.raises(ValueError) as exc_info:
            pooler.reduce(input_tensor, num_head_results)
        assert cast(str, error_msg) in str(exc_info.value)
    else:
        assert pooler.reduce(input_tensor, num_head_results).tolist() == output


@pytest.mark.parametrize(
    "pooler_name",
    [
        "MaxPooler",
        "MeanPooler",
    ],
)
def test_reduce_all_prefixes_matches_repeated_reduce(
    registry: PolyprobeRegistry, pooler_name: str
) -> None:
    pooler = registry.get_pooler_type(pooler_name)()
    generator = torch.Generator().manual_seed(4711)

    logits = torch.randn(8, 17, dtype=torch.float32, generator=generator)

    expected = torch.stack(
        [
            pooler.reduce(logits, num_head_results)
            for num_head_results in range(1, logits.shape[0] + 1)
        ]
    )

    actual = pooler.reduce_all_prefixes(logits)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "pooler_name", ["PassthroughPooler", "MeanPooler", "MaxPooler"]
)
@pytest.mark.parametrize("shape", [(), (3,), (2, 3, 4)])
@pytest.mark.parametrize("all_prefixes", [False, True], ids=["reduce", "prefixes"])
def test_pooler_rejects_non_2d_logits(
    registry: PolyprobeRegistry,
    pooler_name: str,
    shape: tuple[int, ...],
    all_prefixes: bool,
) -> None:
    pooler = registry.get_pooler_type(pooler_name)()
    logits = torch.zeros(shape, dtype=torch.float32)

    with pytest.raises(ValueError) as exc_info:
        if all_prefixes:
            pooler.reduce_all_prefixes(logits)
        else:
            pooler.reduce(logits, num_head_results=1)

    assert str(exc_info.value) == (
        f"Poolers expect a 2D logit tensor, but the input was {len(shape)}D."
    )


@pytest.mark.parametrize(
    "pooler_name", ["PassthroughPooler", "MeanPooler", "MaxPooler"]
)
@pytest.mark.parametrize("num_head_results", [0, -1])
def test_pooler_rejects_nonpositive_num_head_results(
    registry: PolyprobeRegistry,
    pooler_name: str,
    num_head_results: int,
) -> None:
    pooler = registry.get_pooler_type(pooler_name)()
    logits = torch.ones((2, 3), dtype=torch.float32)

    with pytest.raises(ValueError) as exc_info:
        pooler.reduce(logits, num_head_results)

    assert str(exc_info.value) == (
        f"num_head_results=={num_head_results}, but must be a positive integer."
    )
