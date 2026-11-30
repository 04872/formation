"""Compare Fourier lengths on the same recorded Bellman residuals and branches."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from formation.local_affine.geometry import robot_positions
from formation.local_affine.history_local_residual import HistoryMultiUnionDecision
from scripts.diagnostics.probe_compact_critic_update import compare_gaps, features_and_jacobian, write_csv

DATA = ROOT / 'results/three_routes'
OUTPUT = DATA / 'compact_car_fourier'


def replay(frames, ref, goal, name, length):
    model = HistoryMultiUnionDecision(ref, approximator='mlp', member_rms=True,
                                      fourier=length is not None,
                                      fourier_length=length if length is not None else .4)
    rows = []
    far_transfers = []
    for t, meta in enumerate(frames):
        decision = meta.get('statistics', {}).get('history_decision', {})
        pending = [({}, np.array(s['source_q']), s['union_delta']) for s in decision.get('sources', [])
                   if s['skip'] is None]
        if not pending:
            continue
        candidates = [meta['tree'][c['endpoint']]['q'] for c in decision.get('candidates', [])]
        ends = np.array([q for q in candidates if not np.array_equal(q, goal)])
        if len(ends) < 2:
            model._train_mlp(pending, goal)
            continue
        sources = np.array([s[1] for s in pending])
        _, h, jac = features_and_jacobian(model, ends, goal)
        _, _, src_jac = features_and_jacobian(model, sources, goal)
        i, j = np.triu_indices(len(ends), 1)
        norm = np.linalg.norm(jac, axis=1)
        cosines = (jac @ jac.T / np.outer(norm, norm))[i, j]
        offsets = robot_positions(ends, ref)[:, None] - robot_positions(sources, ref)[None]
        far = np.linalg.norm(offsets, axis=(2, 3)) / np.sqrt(len(ref)) >= 1.6
        self_response = np.sum(src_jac ** 2, axis=1)
        response = (jac @ src_jac.T) / self_response
        bias = np.broadcast_to(1 / self_response, response.shape)
        # The final Jacobian blocks correspond to the hidden-to-output weights and scalar bias.
        weights = slice(-1 - len(model.w2), -1)
        readout = (jac[:, weights] @ src_jac[:, weights].T) / self_response
        hidden = response - bias - readout
        far_transfers.append(np.column_stack([v[far] for v in (response, bias, readout, hidden)]))
        before = model._predict(ends, goal, ())
        model._train_mlp(pending, goal)
        step = model._predict(ends, goal, ()) - before
        rows.append(dict(method=name, round=t, saturation=float(np.mean(np.abs(h) > .99)),
                         pair_cos=float(np.median(cosines)), **compare_gaps(step)))
    summary = {key: float(np.median([r[key] for r in rows])) for key in rows[0]
               if key not in ('method','round')}
    transfers = np.concatenate(far_transfers)
    summary.update(rounds=len(rows), far_transfer=float(np.median(transfers[:, 0])))
    keys = ('far_mean','far_output_bias_mean','far_output_weights_mean','far_hidden_parameters_mean')
    summary.update(zip(keys, transfers.mean(axis=0).tolist()))
    return rows, summary


def main():
    base = DATA / 'compact_car_mlp_refit/rrt_affine/seed_0'
    with np.load(base/'trajectory.npz') as z:
        ref = z['centered_reference']
        goal = np.r_[z['goal_center'], np.eye(2).ravel()]
    frames = json.loads((base/'planning.json').read_bytes())['frontend_metadata']
    rows, summary = [], {}
    for name, length in [('rms',None),('ell_020',.2),('ell_040',.4),('ell_080',.8)]:
        sampled, summary[name] = replay(frames, ref, goal, name, length)
        rows.extend(sampled)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT/'matched_rounds.csv', rows)
    (OUTPUT/'matched_summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
