"""Leakage: ground-truth masks may supervise training and score evaluation, but never silently enter inference."""
import numpy as np
import pytest
import torch

from rhan.core.errors import LeakageError
from rhan.datasets import make_multiview_dataset
from rhan.evidence import DependenceModel, IntegratorConfig, integrate_set
from rhan.ledger import EvidenceLedger
from rhan.objects import ObjectPipeline, OracleMaskProvider, PredictedMaskProvider, evidence_meta_extra
from rhan.objects.mask_head import PatchMaskHead


def _record(mask_source: str, frame: int = 0):
    import dataclasses
    from fixtures import make_record
    rec, _ = make_record(0, "q", frame, seed=frame)
    return dataclasses.replace(rec, meta=dataclasses.replace(rec.meta, extra={"mask_source": mask_source}))


def test_production_ledger_refuses_oracle_derived_evidence():
    led = EvidenceLedger()
    led.append_evidence(_record("PREDICTED"))
    with pytest.raises(LeakageError):
        led.append_evidence(_record("GROUND_TRUTH_ORACLE"))
    EvidenceLedger(allow_oracle_masks=True, ledger_id="oracle-ablation").append_evidence(_record("GROUND_TRUTH_ORACLE"))


def test_integrator_refuses_oracle_derived_evidence_unless_ablation():
    recs = [_record("PREDICTED", 0), _record("GROUND_TRUTH_ORACLE", 1)]
    with pytest.raises(LeakageError):
        integrate_set(recs, DependenceModel(), IntegratorConfig())
    integrate_set(recs, DependenceModel(), IntegratorConfig(allow_oracle_masks=True))


def test_pipeline_states_carry_the_mask_source_into_evidence_metadata():
    d = make_multiview_dataset(n_classes=2, seqs_per_class=2, frames=2, dim=8, side=6, seed=0)
    head = PatchMaskHead(8, 6)
    st = ObjectPipeline(PredictedMaskProvider(head), 6).perceive(d.patches[:2], ["a", "b"], d.cameras[:2])
    assert all(evidence_meta_extra(s)["mask_source"] == "PREDICTED" for s in st)
    ab = ObjectPipeline(OracleMaskProvider(d.mask), 6, oracle_ablation=True).perceive(d.patches[:2], ["a", "b"], d.cameras[:2],
                                                                                    index=np.arange(2))
    assert all(evidence_meta_extra(s)["mask_source"] == "GROUND_TRUTH_ORACLE" for s in ab)


def test_predicted_masks_do_not_depend_on_gt_masks():
    """Inference-time masks are a function of patch features only: changing GT annotations must change nothing."""
    d = make_multiview_dataset(n_classes=2, seqs_per_class=2, frames=3, dim=8, side=6, seed=0)
    torch.manual_seed(0)
    head = PatchMaskHead(8, 6)
    prov = PredictedMaskProvider(head)
    a = prov(torch.from_numpy(d.patches), 6)
    d.mask[:] = 1 - d.mask                       # corrupt every ground-truth mask
    b = prov(torch.from_numpy(d.patches), 6)
    assert torch.equal(a, b)


def test_mask_head_training_uses_only_train_sequence_targets(tmp_path):
    """The validation targets used for model selection come from DEV rows; no TEST row participates in training."""
    from rhan.objects import train_mask_head
    from rhan.training import TrainConfig
    d = make_multiview_dataset(n_classes=3, seqs_per_class=6, frames=4, dim=8, side=6, seed=0)
    seqs = np.array(d.seq_ids)
    uniq = sorted(set(seqs))
    tr = np.isin(seqs, uniq[:9]); va = np.isin(seqs, uniq[9:12]); te = ~(tr | va)
    cfg = TrainConfig(stage_id="m", max_steps=20, batch_size=16, warmup_steps=2, eval_every_steps=10, checkpoint_every_steps=20,
                      amp=False, ddp="off")
    head, _ = train_mask_head(d.patches[tr], d.mask[tr], d.patches[va], d.mask[va], d.side, cfg, tmp_path / "a")
    d2 = make_multiview_dataset(n_classes=3, seqs_per_class=6, frames=4, dim=8, side=6, seed=0)
    d2.mask[te] = 1 - d2.mask[te]                # corrupt TEST annotations only
    head2, _ = train_mask_head(d2.patches[tr], d2.mask[tr], d2.patches[va], d2.mask[va], d2.side, cfg, tmp_path / "b")
    for (n1, p1), (n2, p2) in zip(head.state_dict().items(), head2.state_dict().items()):
        assert torch.equal(p1, p2), n1
