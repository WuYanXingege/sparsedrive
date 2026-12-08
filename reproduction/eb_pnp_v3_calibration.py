"""Validation-only CTUF calibration on native per-query local detection effects."""

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import rankdata

from reproduction.eb_pnp_v2_stats import scene_interval


NEUTRAL = 1e-5
FIELDS = ('proposal', 'realized', 'prediction', 'control', 'mass', 'positive', 'correct',
          'feature_residual', 'center_residual_m', 'candidates')


def average(values):
    return float(np.mean(values)) if len(values) else None


def correlation(first, second):
    if len(first) < 2 or np.ptp(first) == 0 or np.ptp(second) == 0:
        return None
    return float(np.corrcoef(first, second)[0, 1])


@dataclass
class UtilitySamples:
    # Only compact query scalars are retained. Images and feature tensors stay frame-local.
    columns: dict = field(default_factory=lambda: {key: [] for key in FIELDS})
    foreground: dict = field(default_factory=dict)
    supervised_queries: int = 0

    def add(self, columns, identities, signatures, scene, token, supervised):
        self.supervised_queries += supervised
        for key in FIELDS:
            self.columns[key].append(np.asarray(columns[key], dtype=np.float64))
        for index in np.flatnonzero(columns['positive']):
            identity = int(identities[index])
            key = token, identity
            if key in self.foreground:
                raise ValueError('The fixed no-feedback assignment must be one-to-one')
            self.foreground[key] = dict(scene=scene, signature=signatures[index],
                                        **{k: float(columns[k][index]) for k in ('proposal', 'realized', 'control', 'mass')})

    def as_arrays(self):
        return {k: np.concatenate(v) if v else np.empty(0) for k, v in self.columns.items()}


def calibration_rows(samples, model, mode, condition, seed, scale):
    columns = samples.as_arrays()
    u = columns['proposal']
    positive = columns['positive'].astype(bool)
    correct = columns['correct']
    signs = {'beneficial': u > NEUTRAL, 'harmful': u < -NEUTRAL, 'neutral': np.abs(u) <= NEUTRAL}
    groups = {'all': np.ones(len(u), dtype=bool), 'matched_detection': positive,
              'classification_background': ~positive, 'unknown_dominant_history': positive & (correct < 0)}
    for value, label in ((1, 'correct'), (0, 'incorrect')):
        for sign, sign_mask in signs.items():
            groups[f'{label}_{sign}'] = positive & (correct == value) & sign_mask
    rows = []
    for group, mask in groups.items():
        utility = u[mask]
        pred = columns['prediction'][mask]
        control = columns['control'][mask]
        allowed = control > 0.5
        benefit, harm = utility > NEUTRAL, utility < -NEUTRAL
        directional = benefit | harm
        single = columns['candidates'][mask] == 1
        has_prediction = model == 'G'
        if has_prediction and not np.isfinite(pred).all():
            raise FloatingPointError('Non-finite utility prediction')
        q = np.quantile(utility, [0.05, 0.5, 0.95]) if len(utility) else [None] * 3
        rows.append(dict(
            seed=seed, model=model, mode=mode, condition=condition, cohort=group,
            supervised_queries_all=samples.supervised_queries, valid_history_queries_all=len(u), queries=len(utility),
            positive_utility_count=int(benefit.sum()), negative_utility_count=int(harm.sum()),
            neutral_utility_count=int((~directional).sum()), positive_utility_ratio=average(benefit),
            negative_utility_ratio=average(harm), neutral_utility_ratio=average(~directional),
            proposal_utility_mean=average(utility), proposal_utility_abs_mean=average(np.abs(utility)),
            proposal_utility_p05=q[0], proposal_utility_p50=q[1],
            proposal_utility_p95=q[2], realized_local_utility_mean=average(columns['realized'][mask]),
            utility_sign_accuracy=average(np.sign(pred[directional]) == np.sign(utility[directional])) if has_prediction else None,
            beneficial_recall=average(pred[benefit] > 0) if has_prediction else None,
            harmful_identification=average(pred[harm] < 0) if has_prediction else None,
            pearson=correlation(pred, utility) if has_prediction else None,
            spearman=correlation(rankdata(pred), rankdata(utility)) if has_prediction else None,
            predicted_mean_raw_units=average(scale * pred) if has_prediction else None,
            raw_utility_mae=average(np.abs(scale * pred - utility)) if has_prediction else None,
            mean_control=average(control), selected_fraction=average(allowed),
            beneficial_usage=average(allowed[benefit]), harmful_usage=average(allowed[harm]),
            beneficial_mean_control=average(control[benefit]), harmful_mean_control=average(control[harm]),
            mean_effective_mass=average(columns['mass'][mask]),
            proposal_feature_residual_norm=average(columns['feature_residual'][mask]),
            proposal_center_residual_m=average(columns['center_residual_m'][mask]),
            control_le_005=average(control <= .05), control_ge_095=average(control >= .95),
            single_candidate_queries=int(single.sum()), single_candidate_mean_utility=average(utility[single]),
            single_candidate_usage=average(allowed[single]), single_candidate_mean_control=average(control[single]),
        ))
    return rows


def paired_utility(first, second):
    common = sorted(first.keys() & second.keys())
    equal = [key for key in common if first[key]['signature'] is not None
             and first[key]['signature'] == second[key]['signature']]
    result = {}
    for cohort, keys in [('common_gt', common), ('same_complete_candidate_set', equal)]:
        groups = {'all': keys,
                  'both_beneficial': [k for k in keys if min(first[k]['proposal'], second[k]['proposal']) > NEUTRAL],
                  'both_harmful': [k for k in keys if max(first[k]['proposal'], second[k]['proposal']) < -NEUTRAL]}
        result[cohort] = {}
        for group, selected in groups.items():
            values = {field: scene_interval((first[k]['scene'], second[k][field] - first[k][field]) for k in selected)
                      for field in ('proposal', 'realized', 'control', 'mass')}
            values['usage'] = scene_interval((first[k]['scene'], int(second[k]['control'] > .5) - int(first[k]['control'] > .5)) for k in selected)
            result[cohort][group] = values
    return result
