from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
from torchmetrics import MeanMetric
from tqdm.autonotebook import tqdm

from subana import intercepts
from subana.feature_map_shape_normalizers import resolve_shape_normalizer
from subana.utils.metrics import ArrayMetric

from .interface import EvaluatorWithLowRankProjection


# todo: change name to output fideality evaluator
class ReconstructionErrorWithLowRankProjectionEvaluator(EvaluatorWithLowRankProjection):
    def __init__(self, num_classes: int = 0, k_for_knn: Sequence[int] = [1, 5, 10]):

        self._evaluate_acc = num_classes > 0

        self._metric_keys = ["norm", "recon_err", "cossim"]

        if self._evaluate_acc:
            self._metric_keys += ["acc", "xent"]

    def evaluate(
        self, model, subspace, dataloader, arr_ks: Sequence[int], device: str = "cpu", verbose: bool = True
    ) -> pd.DataFrame:
        d = subspace.d
        n = len(arr_ks)

        metric_norm = MeanMetric()
        arr_metric_norm = ArrayMetric(
            n=n,
            base_metric=MeanMetric(),
        )
        arr_metric_recon = ArrayMetric(
            n=n,
            base_metric=MeanMetric(),
        )
        arr_metric_cosine = ArrayMetric(
            n=n,
            base_metric=MeanMetric(),
        )

        if self._evaluate_acc:
            arr_metric_acc_wrt_groundtruth = ArrayMetric(
                n=n,
                base_metric=MeanMetric(),
            )
            arr_metric_acc_wrt_original = ArrayMetric(
                n=n,
                base_metric=MeanMetric(),
            )
            arr_metric_xent = ArrayMetric(
                n=n,
                base_metric=MeanMetric(),
            )

        layer, feature_map_shape_normalizer = resolve_shape_normalizer(
            model=model,
            layer=subspace.layer,
            dataloader=dataloader,
            device=device,
        )

        for batch in tqdm(
            dataloader,
            desc=f"[layer={layer}] evaluating reconstruction error",
            disable=not verbose,
        ):
            x = batch[0] if isinstance(batch, Sequence) else batch

            x = x.to(device)

            output = model(x).detach().cpu()  # Ensure logits are on CPU

            norm = torch.linalg.norm(output, ord=2, dim=1)
            metric_norm.update(norm)

            for kix, k in enumerate(arr_ks):
                Uk = subspace.Uk(k)
                hook = None
                try:
                    module = intercepts.get_module_for_layer(model=model, layer=layer)
                    hook = module.register_forward_hook(
                        intercepts.construct_fh_with_projection(
                            Uk,
                            shape_normalizer=feature_map_shape_normalizer,
                            device=device,
                        )
                    )
                    recon_output = model(x).detach().cpu()

                    np.testing.assert_equal(len(output), len(recon_output))

                    err = torch.linalg.norm(output - recon_output, ord=2, dim=1)  # Compute reconstruction error
                    arr_metric_recon.update(kix, err.cpu())

                    cosine_sim = torch.nn.functional.cosine_similarity(output, recon_output, dim=1)
                    arr_metric_cosine.update(kix, cosine_sim.cpu())

                    if self._evaluate_acc:
                        assert len(batch) > 1, "Batch must contain labels for accuracy evaluation."
                        y = batch[1].to(device)

                        yhat = recon_output.argmax(dim=1)
                        original_yhat = output.argmax(dim=1)

                        acc_wrt_gt = (yhat == y).float()
                        acc_wrt_ori = (yhat == original_yhat).float()

                        arr_metric_acc_wrt_groundtruth.update(kix, acc_wrt_gt.cpu())
                        arr_metric_acc_wrt_original.update(kix, acc_wrt_ori.cpu())
                        arr_metric_xent.update(kix, torch.nn.functional.cross_entropy(recon_output, y).cpu())

                finally:
                    if hook is not None:
                        hook.remove()

        # this just make sure we have the same data types
        arr_metric_norm = np.ones(n) * float(metric_norm.compute())

        arr_metric_recon = arr_metric_recon.compute()
        arr_metric_cosine = arr_metric_cosine.compute()

        data = {
            "k": arr_ks,
            "norm": arr_metric_norm,
            "recon_err": arr_metric_recon,
            "cossim": arr_metric_cosine,
        }

        if self._evaluate_acc:
            arr_metric_acc_wrt_groundtruth = arr_metric_acc_wrt_groundtruth.compute()
            arr_metric_acc_wrt_original = arr_metric_acc_wrt_original.compute()
            arr_metric_xent = arr_metric_xent.compute()

            data["acc_wrt_gt"] = arr_metric_acc_wrt_groundtruth
            data["acc_wrt_ori"] = arr_metric_acc_wrt_original
            data["xent"] = arr_metric_xent

        df = pd.DataFrame(data=data)
        df["d"] = d

        return df
