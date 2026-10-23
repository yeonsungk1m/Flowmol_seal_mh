"""Log-sum-exp margin checks for the refactored lossnet package."""
import math
import unittest

import torch

from lossnet.margin.delta_compose import DeltaComposer, build_delta_composer


class LogSumExpMarginTests(unittest.TestCase):
    def test_ema_normalization_balances_scales_and_updates(self):
        values = {'rmse': torch.tensor([2., 4.], requires_grad=True),
                  'bond': torch.tensor([.2, .4], requires_grad=True),
                  'angle': torch.tensor([0., 2.], requires_grad=True)}
        config = {'delta_combine': 'logsumexp', 'delta_terms': list(values),
                  'delta_temperature': .1, 'delta_lse_normalization': 'ema',
                  'delta_ema_momentum': .99}
        composer = build_delta_composer(config)
        out = composer(values)
        torch.testing.assert_close(composer.running_mean, torch.tensor([3., .3, 1.]))
        reference = torch.stack(list(values.values()), dim=-1) / torch.tensor([3., .3, 1.])
        torch.testing.assert_close(out, .1*torch.logsumexp(reference/.1, dim=-1))
        out.sum().backward()
        for v in values.values():
            self.assertTrue(torch.isfinite(v.grad).all())
        converted = dict(values, rmse=values['rmse']*1000,
                         bond=values['bond']*.01, angle=values['angle']*180/math.pi)
        torch.testing.assert_close(build_delta_composer(config)(converted), out)
        composer({k: v*2 for k,v in values.items()})
        torch.testing.assert_close(composer.running_mean,
                                   torch.tensor([3., .3, 1.])*1.01)

    def test_ema_validation_freezing_and_state_roundtrip(self):
        kwargs = dict(terms=('rmse','bond','angle'),combine='logsumexp',
                      lse_normalization='ema',temperature=.01)
        composer = DeltaComposer(**kwargs)
        values = {key: torch.tensor([2., 4.]) for key in composer.terms}
        composer.eval()
        composer(values,update_stats=False)
        self.assertFalse(composer.is_initialized)  # Sanity validation cannot seed scales.
        torch.testing.assert_close(composer.running_mean,torch.ones(3))
        composer.train()
        composer(values)
        saved = composer.running_mean.clone()
        composer.eval()
        composer({k:v*10 for k,v in values.items()})
        torch.testing.assert_close(composer.running_mean,saved)
        restored = DeltaComposer(**kwargs)
        restored.load_state_dict(composer.state_dict())
        torch.testing.assert_close(restored(values,update_stats=False),
                                   composer(values,update_stats=False))
        zero = {key:torch.zeros(2,dtype=torch.float16) for key in composer.terms}
        fresh = DeltaComposer(**kwargs)
        torch.testing.assert_close(fresh(zero),torch.full((2,),.01*math.log(3)))
        self.assertTrue(torch.isfinite(fresh({key:v*10000 for key,v in values.items()})).all())

    def test_invalid_ema_options(self):
        with self.assertRaises(ValueError):
            DeltaComposer(combine='logsumexp',lse_normalization='invalid')
        with self.assertRaises(ValueError):
            DeltaComposer(combine='linear',lse_normalization='ema')
        for momentum in (-1.,1.,float('nan')):
            with self.assertRaises(ValueError):
                DeltaComposer(combine='logsumexp',lse_normalization='ema',ema_momentum=momentum)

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
