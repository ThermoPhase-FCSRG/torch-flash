"""Activity coefficients, excess Gibbs energies and trainable model parameters."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from torch_flash.activity import NRTL, AnchoredHuronVidalNRTL, HuronVidalNRTL, Wilson


def test_nrtl_ideal_and_trainable_gradient():
    zeros = torch.zeros((2, 2), dtype=torch.float64)
    model = NRTL(zeros, torch.full_like(zeros, 0.3), trainable=True)
    temperature = torch.tensor(300.0, dtype=torch.float64)
    composition = torch.tensor([0.4, 0.6], dtype=torch.float64)
    excess = model.excess_gibbs_rt(temperature, composition)
    torch.testing.assert_close(excess, temperature.new_tensor(0.0))
    torch.testing.assert_close(
        model.log_activity_coefficients(temperature, composition),
        torch.zeros(2, dtype=torch.float64),
    )
    excess.backward()
    assert model.interaction.grad is not None


def test_nrtl_validation_and_buffer_mode():
    with pytest.raises(ValueError, match="equally sized"):
        NRTL(torch.zeros(2), torch.zeros((2, 2)))
    model = NRTL(torch.zeros((2, 2)), torch.zeros((2, 2)))
    assert "interaction" in dict(model.named_buffers())


def test_wilson_ideal_and_validation():
    temperature = torch.tensor(320.0, dtype=torch.float64)
    composition = torch.tensor([0.25, 0.75], dtype=torch.float64)
    volumes = torch.ones(2, dtype=torch.float64)
    model = Wilson(torch.zeros((2, 2), dtype=torch.float64), volumes, trainable=True)
    torch.testing.assert_close(model.lambda_matrix(temperature), temperature.new_ones((2, 2)))
    excess = model.excess_gibbs_rt(temperature, composition)
    torch.testing.assert_close(excess, temperature.new_tensor(0.0))
    torch.testing.assert_close(
        model.log_activity_coefficients(temperature, composition),
        torch.zeros(2, dtype=torch.float64),
    )
    assert isinstance(model.interaction, nn.Parameter)
    with pytest.raises(ValueError, match="square"):
        Wilson(torch.zeros(2), volumes)
    with pytest.raises(ValueError, match="one Wilson"):
        Wilson(torch.zeros((2, 2)), torch.ones(3))


def test_huron_vidal_nrtl_validation_and_gradient():
    matrix = torch.zeros((2, 2), dtype=torch.float64)
    covolumes = torch.tensor([1.0, 2.0], dtype=torch.float64)
    model = HuronVidalNRTL(matrix, matrix, matrix, covolumes, trainable=True)
    temperature = torch.tensor(350.0, dtype=torch.float64)
    composition = torch.tensor([0.3, 0.7], dtype=torch.float64)
    torch.testing.assert_close(
        model.tau_matrix(temperature),
        matrix,
    )
    value = model.excess_gibbs_rt(temperature, composition)
    torch.testing.assert_close(value, torch.tensor(0.0, dtype=torch.float64))
    torch.testing.assert_close(
        model.log_activity_coefficients(temperature, composition),
        matrix[0],
    )
    value.backward()
    assert model.energy_over_r.grad is not None
    assert model.temperature_coefficient.grad is not None
    with pytest.raises(ValueError, match="square"):
        HuronVidalNRTL(matrix[0], matrix, matrix, covolumes)
    with pytest.raises(ValueError, match="one positive"):
        HuronVidalNRTL(matrix, matrix, matrix, torch.ones(3))
    with pytest.raises(ValueError, match="must be positive"):
        HuronVidalNRTL(matrix, matrix, matrix, torch.tensor([1.0, 0.0]))


def test_anchored_huron_vidal_matches_standard_model_and_freezes():
    lower_temperature = 300.0
    upper_temperature = 650.0
    energy_over_r = torch.tensor(
        [[0.0, 4031.9527248050813], [2533.8452008416716, 0.0]],
        dtype=torch.float64,
    )
    temperature_coefficient = torch.tensor(
        [[0.0, -3.8580511357065994], [-1.6877087017239711, 0.0]],
        dtype=torch.float64,
    )
    nonrandomness = torch.tensor(
        [[0.0, 0.2069410807024626], [0.2069410807024626, 0.0]],
        dtype=torch.float64,
    )
    covolumes = torch.tensor([8.0e-5, 3.0e-5], dtype=torch.float64)
    lower_tau = energy_over_r / lower_temperature + temperature_coefficient
    upper_tau = energy_over_r / upper_temperature + temperature_coefficient
    anchored = AnchoredHuronVidalNRTL(
        lower_tau,
        upper_tau,
        nonrandomness,
        covolumes,
        lower_temperature=lower_temperature,
        upper_temperature=upper_temperature,
        trainable_nonrandomness=True,
    )
    standard = HuronVidalNRTL(
        energy_over_r,
        temperature_coefficient,
        nonrandomness,
        covolumes,
    )
    temperatures = torch.tensor([310.93, 477.59, 637.15], dtype=torch.float64)
    compositions = torch.tensor(
        [[0.0001, 0.9999], [0.0010, 0.9990], [0.041, 0.959]],
        dtype=torch.float64,
    )

    torch.testing.assert_close(anchored.energy_over_r, energy_over_r)
    torch.testing.assert_close(
        anchored.temperature_coefficient,
        temperature_coefficient,
    )
    torch.testing.assert_close(anchored.nonrandomness, nonrandomness)
    torch.testing.assert_close(
        anchored.excess_gibbs_rt(temperatures, compositions),
        standard.excess_gibbs_rt(temperatures, compositions),
    )
    torch.testing.assert_close(
        anchored.log_activity_coefficients(temperatures, compositions),
        standard.log_activity_coefficients(temperatures, compositions),
    )
    anchored.excess_gibbs_rt(temperatures, compositions).sum().backward()
    assert anchored.raw_tau_at_lower_temperature.grad is not None
    assert anchored.raw_tau_at_upper_temperature.grad is not None
    assert anchored.raw_nonrandomness is not None
    assert anchored.raw_nonrandomness.grad is not None

    frozen = anchored.freeze()
    torch.testing.assert_close(frozen.energy_over_r, energy_over_r)
    torch.testing.assert_close(
        frozen.temperature_coefficient,
        temperature_coefficient,
    )
    torch.testing.assert_close(frozen.nonrandomness, nonrandomness)
    assert not tuple(frozen.parameters())


def test_anchored_huron_vidal_validates_inputs_and_fixed_alpha():
    matrix = torch.zeros((2, 2), dtype=torch.float64)
    covolumes = torch.ones(2, dtype=torch.float64)
    fixed = AnchoredHuronVidalNRTL(
        matrix,
        matrix,
        matrix,
        covolumes,
        lower_temperature=300.0,
        upper_temperature=600.0,
    )
    assert fixed.raw_nonrandomness is None
    torch.testing.assert_close(fixed.nonrandomness, matrix)
    with pytest.raises(ValueError, match="temperature must be positive"):
        fixed.tau_matrix(torch.tensor(-1.0, dtype=torch.float64))
    with pytest.raises(ValueError, match="square"):
        AnchoredHuronVidalNRTL(
            matrix[0],
            matrix,
            matrix,
            covolumes,
            lower_temperature=300.0,
            upper_temperature=600.0,
        )
    with pytest.raises(ValueError, match="one positive"):
        AnchoredHuronVidalNRTL(
            matrix,
            matrix,
            matrix,
            torch.ones(3, dtype=torch.float64),
            lower_temperature=300.0,
            upper_temperature=600.0,
        )
    with pytest.raises(ValueError, match="must be positive"):
        AnchoredHuronVidalNRTL(
            matrix,
            matrix,
            matrix,
            torch.tensor([1.0, 0.0], dtype=torch.float64),
            lower_temperature=300.0,
            upper_temperature=600.0,
        )
    with pytest.raises(ValueError, match="temperatures"):
        AnchoredHuronVidalNRTL(
            matrix,
            matrix,
            matrix,
            covolumes,
            lower_temperature=600.0,
            upper_temperature=300.0,
        )
    with pytest.raises(ValueError, match="bounds"):
        AnchoredHuronVidalNRTL(
            matrix,
            matrix,
            torch.full_like(matrix, 0.3),
            covolumes,
            lower_temperature=300.0,
            upper_temperature=600.0,
            trainable_nonrandomness=True,
            nonrandomness_bounds=(0.6, 0.05),
        )
    asymmetric = torch.tensor([[0.0, 0.2], [0.3, 0.0]], dtype=torch.float64)
    with pytest.raises(ValueError, match="symmetric"):
        AnchoredHuronVidalNRTL(
            matrix,
            matrix,
            asymmetric,
            covolumes,
            lower_temperature=300.0,
            upper_temperature=600.0,
            trainable_nonrandomness=True,
        )
    outside = torch.tensor([[0.0, 0.8], [0.8, 0.0]], dtype=torch.float64)
    with pytest.raises(ValueError, match="inside"):
        AnchoredHuronVidalNRTL(
            matrix,
            matrix,
            outside,
            covolumes,
            lower_temperature=300.0,
            upper_temperature=600.0,
            trainable_nonrandomness=True,
        )
