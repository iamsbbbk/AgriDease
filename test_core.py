import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import agridease as app
import train_cohi as train
import eval_cohi as evaluate


class Core(unittest.TestCase):
    def test_configuration(self):
        for seed, expected in json.loads(Path("args14.json").read_text()).items():
            with patch.object(sys, "argv", ["train_cohi.py", "--seed", seed,
                                           "--output_dir", "run-" + seed]):
                self.assertEqual(vars(train.parse_args()), expected)

    def test_forward(self):
        self.assertIs(train.CoHiProtoAdapter, evaluate.CoHiProtoAdapter)
        torch.manual_seed(17)
        m = train.CoHiProtoAdapter(torch.nn.Identity(), 512, 19).eval()
        x = torch.randn(4, 512)
        out = m.encode_from_frozen_feature(x)
        self.assertEqual(tuple(out["route_probs"].shape), (4, 20))
        self.assertTrue((out["real_route_probs"].count_nonzero(dim=1) == 1).all())
        z = out["adapted_embedding"]
        torch.testing.assert_close(z.norm(dim=-1), torch.ones(4))
        z[:, 0].sum().backward()
        self.assertIsNotNone(m.vector_gate.weight.grad)

    def test_pool(self):
        q = torch.tensor([[[1., 0.], [1., 0.]]])
        bank = torch.tensor([[[1., 0.], [0., 1.]], [[0., 1.], [1., 0.]],
                             [[-1., 0.], [-1., 0.]], [[1., 0.], [1., 0.]],
                             [[1., 0.], [0., 1.]]])
        scores = app.k2_mix(q, bank, torch.tensor([0, 0, 0, 1, 1]), 2)
        torch.testing.assert_close(scores, torch.tensor([[0.5, 0.75]]))

    def test_evidence(self):
        def row(entity, relation):
            return dict(dict.fromkeys(app.FIELDS, ''), 实体=entity, 关系=relation,
                        主张='fixture', 来源='fixture')
        kg = [row('A', '症状'), row('B', '确认方法'), row('A', '发生条件')]
        self.assertEqual(app.retrieve(kg, 'A', '条件')[1], [kg[2]])
        self.assertEqual(app.retrieve(kg, 'A', '鉴别')[1], [kg[0]])
        self.assertEqual(app.retrieve(kg, 'C', '鉴别'), ('', []))
        self.assertEqual(len(app.retrieve(kg * 12, 'A', '鉴别')[1]), 8)


if __name__ == "__main__":
    unittest.main()
