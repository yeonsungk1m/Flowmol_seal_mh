"""Log-sum-exp margin checks for the refactored lossnet package."""
import math
import unittest

import torch

from lossnet.margin.delta_compose import DeltaComposer, build_delta_composer


class LogSumExpMarginTests(unittest.TestCase):
    def test_weighted_formula_and_gradients(self):
        values = {'rmse': torch.tensor([1., 3.], requires_grad=True),
                  'bond': torch.tensor([4., 1.], requires_grad=True),
                  'angle': torch.tensor([0., 2.], requires_grad=True)}
        composer = build_delta_composer({
            'delta_combine': 'logsumexp', 'delta_terms': list(values),
            'delta_weights': [2., 3., 4.], 'delta_temperature': .5,
        })
        weighted = torch.stack([2*values['rmse'], 3*values['bond'],
                                4*values['angle']], dim=-1)
        output = composer(values)
        torch.testing.assert_close(output, .5*torch.logsumexp(weighted/.5, dim=-1))
        output.sum().backward()
        for value in values.values():
            self.assertTrue(torch.isfinite(value.grad).all())
        self.assertFalse(composer.is_initialized)
        torch.testing.assert_close(composer(values, update_stats=False), output)

    def test_zero_offset_and_large_half_inputs(self):
        for temperature in (1., .1, .01):
            composer = DeltaComposer(terms=('rmse', 'bond', 'angle'),
                                    combine='logsumexp', temperature=temperature)
            zero = {key: torch.zeros(2) for key in composer.terms}
            torch.testing.assert_close(composer(zero),
                                       torch.full((2,), temperature*math.log(3)))
            large = {key: torch.tensor([10000., 20000.], dtype=torch.float16)
                     for key in composer.terms}
            self.assertTrue(torch.isfinite(composer(large)).all())

    def test_single_term_and_invalid_temperatures(self):
        composer = DeltaComposer(terms=('rmse',), combine='logsumexp', temperature=.01)
        values = torch.tensor([1., 2.])
        torch.testing.assert_close(composer({'rmse': values}), values)
        for temperature in (0., -1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                DeltaComposer(combine='logsumexp', temperature=temperature)

    def test_previous_aggregation_modes(self):
        values = {'rmse': torch.tensor([2., 4.]), 'bond': torch.tensor([.2, .4])}
        raw = DeltaComposer(terms=tuple(values), combine='linear', weights=[2., 3.])
        torch.testing.assert_close(raw(values), torch.tensor([4.6, 9.2]))
        normalized = DeltaComposer(terms=tuple(values), combine='norm')
        torch.testing.assert_close(normalized(values), torch.tensor([4/3, 8/3]))


if __name__ == '__main__':
    unittest.main()
