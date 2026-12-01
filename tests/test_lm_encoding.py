# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest
import torch
from common import assert_piece_slice

from polyprobe import lm_encoder as lm_module
from polyprobe.activations import ACTIVATION_TYPES, ActivationType
from polyprobe.architecture_encoders.opt import OPTArchitectureEncoder
from polyprobe.document import DocumentPiece
from polyprobe.lm_encoder import LMEncoder
from polyprobe.manager import PolyprobeManager
from polyprobe.registry import PolyprobeRegistry


@pytest.mark.model
def test_get_lm_offsets(manager: PolyprobeManager) -> None:
    piece = manager.lm_encoder.create_document_piece("My name is Charles.", "")
    assert piece.lm_offsets == [
        (0, 2),
        (2, 7),
        (7, 10),
        (10, 18),
        (18, 19),
    ]


@dataclass
class EncoderDependencies:
    tokenizer: Mock
    tokenizer_loader: Mock
    bridge: Mock
    boot: Mock
    architecture_encoder: Mock
    architecture_type: Mock
    registry: Mock
    bf16_supported: Mock


@pytest.fixture
def encoder_dependencies(monkeypatch: pytest.MonkeyPatch) -> EncoderDependencies:
    tokenizer = Mock()
    tokenizer.is_fast = True
    tokenizer_loader = Mock(return_value=tokenizer)
    bridge = Mock()
    bridge.cfg = SimpleNamespace(architecture="Qwen3ForCausalLM", n_heads=2)
    boot = Mock(return_value=bridge)
    architecture_encoder = Mock()
    architecture_encoder.get_head_infos.return_value = [(0, 0), (0, 1), (2, 0), (2, 1)]
    architecture_encoder.is_activation_type_supported.return_value = True
    architecture_type = Mock(return_value=architecture_encoder)
    registry = Mock(spec=PolyprobeRegistry)
    registry.get_architecture_encoder_type.return_value = architecture_type
    bf16_supported = Mock(return_value=False)
    monkeypatch.setattr(lm_module.AutoTokenizer, "from_pretrained", tokenizer_loader)  # type: ignore[attr-defined]
    monkeypatch.setattr(lm_module.TransformerBridge, "boot_transformers", boot)  # type: ignore[attr-defined]
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", bf16_supported)
    monkeypatch.setattr(
        lm_module.transformers.AutoConfig,  # type: ignore[attr-defined]
        "from_pretrained",
        Mock(return_value=SimpleNamespace(model_type="qwen3")),
    )
    return EncoderDependencies(
        tokenizer,
        tokenizer_loader,
        bridge,
        boot,
        architecture_encoder,
        architecture_type,
        registry,
        bf16_supported,
    )


def make_encoder(
    dependencies: EncoderDependencies,
    device: str = "cpu",
    lm_name: str = "example/model",
    architecture_names: dict[str, str] | None = None,
) -> LMEncoder:
    return LMEncoder(
        cast(PolyprobeRegistry, dependencies.registry),
        lm_name,
        torch.device(device),
        architecture_names,
    )


@pytest.mark.parametrize(
    "device_name, bf16_supported, expected_dtype",
    [
        ("cpu", False, torch.float32),
        ("cpu", True, torch.float32),
        ("cuda", True, torch.bfloat16),
        ("cuda", False, torch.float16),
        ("mps", False, torch.float16),
    ],
)
def test_encoder_initialization_dtype_and_metadata(
    encoder_dependencies: EncoderDependencies,
    device_name: str,
    bf16_supported: bool,
    expected_dtype: torch.dtype,
) -> None:
    dependencies = encoder_dependencies
    dependencies.bf16_supported.return_value = bf16_supported
    encoder = make_encoder(dependencies, device=device_name)
    dependencies.tokenizer_loader.assert_called_once_with(
        "example/model", use_fast=True, trust_remote_code=False
    )
    dependencies.boot.assert_called_once_with(
        "example/model",
        device=torch.device(device_name),
        dtype=expected_dtype,
        trust_remote_code=False,
    )
    dependencies.bridge.eval.assert_called_once_with()
    dependencies.architecture_type.assert_called_once_with(dependencies.bridge)
    assert encoder.architecture == "Qwen3ForCausalLM"
    assert encoder.heads_per_layer == 2
    assert encoder.head_infos == [(0, 0), (0, 1), (2, 0), (2, 1)]
    assert encoder.parameters == {}
    if device_name == "cuda":
        dependencies.bf16_supported.assert_called_once_with(including_emulation=False)
    else:
        dependencies.bf16_supported.assert_not_called()


@pytest.mark.parametrize(
    "architecture, encoder_name",
    [
        ("OPTForCausalLM", "OPTArchitectureEncoder"),
        ("Qwen3ForCausalLM", "GQAAttentionArchitectureEncoder"),
        ("Qwen3_5ForCausalLM", "Qwen3_5ArchitectureEncoder"),
        ("Cohere2ForCausalLM", "GQAAttentionArchitectureEncoder"),
    ],
)
def test_default_architecture_mapping(
    encoder_dependencies: EncoderDependencies, architecture: str, encoder_name: str
) -> None:
    encoder_dependencies.bridge.cfg.architecture = architecture
    make_encoder(encoder_dependencies)
    encoder_dependencies.registry.get_architecture_encoder_type.assert_called_once_with(
        encoder_name
    )


def test_custom_architecture_mapping(encoder_dependencies: EncoderDependencies) -> None:
    encoder_dependencies.bridge.cfg.architecture = "CustomArchitecture"
    mapping = {"CustomArchitecture": "CustomEncoder"}
    make_encoder(encoder_dependencies, architecture_names=mapping)
    encoder_dependencies.registry.get_architecture_encoder_type.assert_called_once_with(
        "CustomEncoder"
    )
    assert mapping == {"CustomArchitecture": "CustomEncoder"}


class ExternalOPTEncoder(OPTArchitectureEncoder):
    pass


@pytest.mark.parametrize("encoder_type", [ExternalOPTEncoder, OPTArchitectureEncoder])
def test_manager_selects_mapped_encoder_at_construction(
    encoder_dependencies: EncoderDependencies,
    encoder_type: type[OPTArchitectureEncoder],
) -> None:
    encoder_dependencies.bridge.cfg = SimpleNamespace(
        architecture="CustomArchitecture", n_heads=2, n_layers=1, d_head=4
    )
    manager = PolyprobeManager(
        "example/model",
        device="cpu",
        architecture_encoder_types=(
            {ExternalOPTEncoder} if encoder_type is ExternalOPTEncoder else None
        ),
        architectures_to_architecture_encoder_names={
            "CustomArchitecture": encoder_type.__name__
        },
    )
    assert type(manager.lm_encoder.architecture_encoder) is encoder_type
    assert manager.lm_encoder.head_infos == [(0, 0), (0, 1)]
    assert (
        "ExternalOPTEncoder" not in PolyprobeRegistry().get_architecture_encoder_types()
    )


def test_manager_rejects_external_encoder_without_mapping_before_loading(
    encoder_dependencies: EncoderDependencies,
) -> None:
    with pytest.raises(ValueError, match="architectures_to_architecture_encoder_names"):
        PolyprobeManager(
            "example/model",
            device="cpu",
            architecture_encoder_types={ExternalOPTEncoder},
        )
    encoder_dependencies.tokenizer_loader.assert_not_called()
    encoder_dependencies.boot.assert_not_called()


@pytest.mark.parametrize("mapping", [None, {}])
def test_unsupported_architecture_is_rejected(
    encoder_dependencies: EncoderDependencies, mapping: dict[str, str] | None
) -> None:
    encoder_dependencies.bridge.cfg.architecture = "UnknownArchitecture"
    with pytest.raises(ValueError, match="UnknownArchitecture is not supported"):
        make_encoder(encoder_dependencies, architecture_names=mapping)
    encoder_dependencies.registry.get_architecture_encoder_type.assert_not_called()


def test_empty_custom_mapping_does_not_use_defaults(
    encoder_dependencies: EncoderDependencies,
) -> None:
    with pytest.raises(ValueError, match="Qwen3ForCausalLM is not supported"):
        make_encoder(encoder_dependencies, architecture_names={})


def test_slow_tokenizer_is_rejected(encoder_dependencies: EncoderDependencies) -> None:
    encoder_dependencies.tokenizer.is_fast = False
    with pytest.raises(ValueError, match="fast tokenizer"):
        make_encoder(encoder_dependencies)
    encoder_dependencies.boot.assert_not_called()


def test_qwen35_loads_text_model_only(
    monkeypatch: pytest.MonkeyPatch, encoder_dependencies: EncoderDependencies
) -> None:
    dependencies = encoder_dependencies
    dependencies.bridge.cfg.architecture = "Qwen3_5ForCausalLM"
    text_config = Mock()
    hf_model = Mock()
    config_class = Mock()
    config_class.from_pretrained.return_value = text_config
    model_class = Mock()
    model_class.from_pretrained.return_value = hf_model
    monkeypatch.setattr(
        lm_module.transformers, "Qwen3_5TextConfig", config_class, raising=False  # type: ignore[attr-defined]
    )
    monkeypatch.setattr(
        lm_module.transformers, "Qwen3_5ForCausalLM", model_class, raising=False  # type: ignore[attr-defined]
    )
    monkeypatch.setattr(
        lm_module.transformers.AutoConfig,  # type: ignore[attr-defined]
        "from_pretrained",
        Mock(return_value=SimpleNamespace(model_type="qwen3_5")),
    )
    make_encoder(dependencies, lm_name="Qwen/Qwen3.5-4B")
    config_class.from_pretrained.assert_called_once_with("Qwen/Qwen3.5-4B")
    model_class.from_pretrained.assert_called_once_with(
        "Qwen/Qwen3.5-4B",
        config=text_config,
        torch_dtype=torch.float32,
        attn_implementation="eager",
    )
    hf_model.to.assert_called_once_with(device=torch.device("cpu"), dtype=torch.float32)
    dependencies.boot.assert_called_once_with(
        "Qwen/Qwen3.5-4B",
        hf_model=hf_model,
        device=torch.device("cpu"),
        dtype=torch.float32,
        trust_remote_code=False,
    )


@pytest.mark.parametrize(
    "text, offsets",
    [("Hello!", [(0, 0), (0, 5), (5, 6)]), ("", [(0, 0)])],
)
def test_create_document_piece_preserves_tokenizer_output(
    monkeypatch: pytest.MonkeyPatch,
    encoder_dependencies: EncoderDependencies,
    text: str,
    offsets: list[tuple[int, int]],
) -> None:
    dependencies = encoder_dependencies
    encoder = make_encoder(dependencies)
    input_ids = torch.arange(len(offsets), dtype=torch.long).unsqueeze(0)
    dependencies.tokenizer.return_value = {
        "input_ids": input_ids,
        "offset_mapping": torch.tensor([offsets], dtype=torch.long),
    }
    piece_constructor = Mock()
    monkeypatch.setattr(lm_module, "DocumentPiece", piece_constructor)
    piece = encoder.create_document_piece(text, "document-1")
    dependencies.tokenizer.assert_called_once_with(
        text,
        return_offsets_mapping=True,
        add_special_tokens=True,
        return_tensors="pt",
        truncation=True,
    )
    piece_constructor.assert_called_once_with(
        text=text, input_ids=input_ids, lm_offsets=offsets, identifier="document-1"
    )
    assert piece is piece_constructor.return_value


def make_piece(token_ids: list[int]) -> DocumentPiece:
    # The encoder only needs input_ids; other DocumentPiece fields are irrelevant here.
    piece = Mock()
    piece.input_ids = torch.tensor([token_ids], dtype=torch.long)
    return cast(DocumentPiece, piece)


@pytest.mark.parametrize("stop_at_layer, expected_stop", [(None, 3), (1, 1)])
@pytest.mark.parametrize("with_progress", [False, True])
def test_encode_concatenates_pieces_and_tracks_offsets(
    monkeypatch: pytest.MonkeyPatch,
    encoder_dependencies: EncoderDependencies,
    stop_at_layer: int | None,
    expected_stop: int,
    with_progress: bool,
) -> None:
    dependencies = encoder_dependencies
    encoder = make_encoder(dependencies)
    pieces = [make_piece([10, 11]), make_piece([12, 13, 14])]
    first_cache = Mock()
    second_cache = Mock()
    dependencies.bridge.run_with_cache.side_effect = [
        (None, first_cache),
        (None, second_cache),
    ]
    first = torch.arange(8, dtype=torch.float16).reshape(2, 2, 2)
    second = torch.arange(12, dtype=torch.float16).reshape(2, 3, 2) + 100
    dependencies.architecture_encoder.stack_heads.side_effect = [first, second]
    store_constructor = Mock()
    monkeypatch.setattr(lm_module, "ActivationStore", store_constructor)
    progress = Mock() if with_progress else None
    # Mock is structurally sufficient for the progress object's update method.
    result = encoder.encode(pieces, {"q"}, stop_at_layer, progress)

    assert result is store_constructor.return_value
    kwargs = store_constructor.call_args.kwargs
    assert kwargs["piece_offsets"] == [0, 2, 5]
    activations = cast(dict[ActivationType, torch.Tensor], kwargs["activations"])
    actual = activations["q"]
    torch.testing.assert_close(
        actual, torch.cat([first.float(), second.float()], dim=1)
    )
    assert actual.device.type == "cpu"
    assert actual.dtype == torch.float32
    for call, piece in zip(
        dependencies.bridge.run_with_cache.call_args_list, pieces, strict=True
    ):
        torch.testing.assert_close(call.args[0], piece.input_ids)
        assert call.kwargs["stop_at_layer"] == expected_stop
        assert call.kwargs["return_type"] is None
        assert call.kwargs["names_filter"] == [
            lm_module.get_act_name("q", layer) for layer in range(expected_stop)  # type: ignore[attr-defined]
        ]
    dependencies.architecture_encoder.stack_heads.assert_any_call(
        first_cache, "q", expected_stop
    )
    dependencies.architecture_encoder.stack_heads.assert_any_call(
        second_cache, "q", expected_stop
    )
    dependencies.architecture_encoder.stack_attention_matrix.assert_not_called()
    if progress is not None:
        assert [call.args for call in progress.update.call_args_list] == [(1,), (1,)]


@pytest.mark.parametrize("activation_type", ["attn_scores", "pattern"])
def test_encode_attention_uses_matrix_stacker(
    monkeypatch: pytest.MonkeyPatch,
    encoder_dependencies: EncoderDependencies,
    activation_type: str,
) -> None:
    dependencies = encoder_dependencies
    encoder = make_encoder(dependencies)
    cache = Mock()
    dependencies.bridge.run_with_cache.return_value = (None, cache)
    dependencies.architecture_encoder.stack_attention_matrix.return_value = torch.ones(
        (2, 2, 2)
    )
    constructor = Mock()
    monkeypatch.setattr(lm_module, "ActivationStore", constructor)
    encoder.encode(
        [make_piece([1, 2])], {cast(ActivationType, activation_type)}, 1, None
    )
    dependencies.architecture_encoder.stack_attention_matrix.assert_called_once_with(
        cache, activation_type, 1
    )
    dependencies.architecture_encoder.stack_heads.assert_not_called()
    assert set(constructor.call_args.kwargs["activations"]) == {activation_type}


def test_encode_rejects_unknown_activation_before_running_model(
    encoder_dependencies: EncoderDependencies,
) -> None:
    encoder = make_encoder(encoder_dependencies)
    invalid = cast(ActivationType, "unknown-activation")
    assert invalid not in ACTIVATION_TYPES
    with pytest.raises(ValueError, match="not supported by Polyprobe"):
        encoder.encode([make_piece([1])], {invalid}, 1, None)
    encoder_dependencies.bridge.run_with_cache.assert_not_called()


def test_encode_rejects_architecture_unsupported_activation(
    encoder_dependencies: EncoderDependencies,
) -> None:
    encoder = make_encoder(encoder_dependencies)
    encoder_dependencies.architecture_encoder.is_activation_type_supported.return_value = (
        False
    )
    with pytest.raises(ValueError, match="not supported by architecture encoder"):
        encoder.encode([make_piece([1])], {"q"}, 1, None)
    encoder_dependencies.bridge.run_with_cache.assert_not_called()


def test_encode_keeps_activation_types_separate_and_uses_inference_mode(
    monkeypatch: pytest.MonkeyPatch,
    encoder_dependencies: EncoderDependencies,
) -> None:
    dependencies = encoder_dependencies
    encoder = make_encoder(dependencies)
    cache = Mock()
    tensors = {"q": torch.ones((2, 2, 3)), "v": torch.zeros((2, 2, 3))}

    def run_with_cache(
        input_ids: torch.Tensor,
        *,
        stop_at_layer: int,
        return_type: None,
        names_filter: list[str],
    ) -> tuple[None, Mock]:
        assert torch.is_inference_mode_enabled()
        assert input_ids.device.type == "cpu"
        assert stop_at_layer == 1
        assert return_type is None
        assert set(names_filter) == {
            lm_module.get_act_name("q", 0),  # type: ignore[attr-defined]
            lm_module.get_act_name("v", 0),  # type: ignore[attr-defined]
        }
        return None, cache

    def stack_heads(
        supplied_cache: object, activation_type: ActivationType, stop_at_layer: int
    ) -> torch.Tensor:
        assert supplied_cache is cache
        assert stop_at_layer == 1
        return tensors[activation_type]

    dependencies.bridge.run_with_cache.side_effect = run_with_cache
    dependencies.architecture_encoder.stack_heads.side_effect = stack_heads
    constructor = Mock()
    monkeypatch.setattr(lm_module, "ActivationStore", constructor)
    inference_before = torch.is_inference_mode_enabled()
    encoder.encode([make_piece([1, 2])], {"q", "v"}, 1, None)
    assert torch.is_inference_mode_enabled() == inference_before
    activations = cast(
        dict[ActivationType, torch.Tensor], constructor.call_args.kwargs["activations"]
    )
    assert set(activations) == {"q", "v"}
    for activation_type, expected in tensors.items():
        torch.testing.assert_close(
            activations[cast(ActivationType, activation_type)], expected
        )


@pytest.mark.model
def test_integration_combined_encoding_matches_independent_pieces(
    manager: PolyprobeManager,
    pieces: list[DocumentPiece],
    supported_types: set[ActivationType],
) -> None:
    combined = manager.lm_encoder.encode(pieces, supported_types, None, None)
    for index, piece in enumerate(pieces):
        independent = manager.lm_encoder.encode([piece], supported_types, None, None)
        assert_piece_slice(independent, combined, index, index + 1)


@pytest.mark.model
def test_integration_attention_patterns_are_normalized_and_causal_for_every_piece(
    manager: PolyprobeManager, pieces: list[DocumentPiece]
) -> None:
    encoded = manager.lm_encoder.encode(pieces, {"pattern"}, None, None)
    flat = encoded.activations["pattern"]
    offset = 0
    for start, end in zip(encoded.piece_offsets, encoded.piece_offsets[1:]):
        length = end - start
        pattern = flat[:, offset : offset + length * length].reshape(-1, length, length)
        assert torch.isfinite(pattern).all()
        assert (pattern >= 0).all()
        future = torch.ones(
            (length, length), dtype=torch.bool, device=pattern.device
        ).triu(diagonal=1)
        assert (pattern[:, future] == 0).all()
        row_sums = pattern.sum(dim=-1)
        # Attention probabilities may have been computed/stored in BF16 before
        # encode() converts them to FP32. Allow rounding in their normalization.
        torch.testing.assert_close(
            row_sums,
            torch.ones_like(row_sums),
            rtol=0.0,
            atol=4e-3,
        )
        offset += length * length
    assert offset == flat.shape[1]
