from collections.abc import Mapping, Sequence
from typing import Union

import numpy as np
import pandas as pd
import torch
from numpy import typing as npt
from sklearn.neighbors import NearestNeighbors
from torch import nn
from torch.utils.data import DataLoader
from torchmetrics import MeanMetric
from tqdm.autonotebook import tqdm

from subana import intercepts
from subana.feature_map_shape_normalizers import resolve_shape_normalizer
from subana.subspaces import Subspace
from subana.utils.metrics import ArrayMetric

from .interface import EvaluatorWithLowRankProjection


def compute_nn_iou(
    ori_feats: torch.Tensor,
    arr_recon_feats: Mapping[int, torch.Tensor],
    n_neighbors: Sequence[int],
) -> dict[str, list[float]]:
    """For each n, the IoU between each sample's n nearest neighbours among the original features and among the
    reconstructed ones, averaged over the samples, with cosine distance; a sample isn't its own neighbour.

    Args:
        ori_feats (torch.Tensor): (N, D) original features, e.g., the model's outputs.
        arr_recon_feats (Mapping[int, torch.Tensor]): maps each k to the (N, D) features reconstructed with Uk.
        n_neighbors (Sequence[int]): the numbers of neighbours n to compare.

    Returns:
        dict[str, list[float]]: maps f"nn_iou@{n}" to the IoU for each k, in the order of arr_recon_feats.
    """
    # remark: the neighbours are sorted by distance, so the first n of the largest_n nearest are the n nearest
    # (up to ties); this needs a single search per set of features.
    largest_n = max(n_neighbors)

    def nearest_neighbors(feats: torch.Tensor) -> npt.NDArray:
        nn_index = NearestNeighbors(n_neighbors=largest_n, algorithm="brute", metric="cosine")
        nn_index.fit(feats.numpy())
        neighbors: npt.NDArray = nn_index.kneighbors(return_distance=False)
        return neighbors

    ori_feat_nn = nearest_neighbors(ori_feats)

    results: dict[str, list[float]] = {f"nn_iou@{n}": [] for n in n_neighbors}
    for recon_feats in arr_recon_feats.values():
        recon_feat_nn = nearest_neighbors(recon_feats)

        for n in n_neighbors:
            intersections = np.array([len(set(a) & set(b)) for a, b in zip(ori_feat_nn[:, :n], recon_feat_nn[:, :n])])
            results[f"nn_iou@{n}"].append(float(np.mean(intersections / (2 * n - intersections))))

    return results


# todo: change name to output fideality evaluator
class ReconstructionErrorWithLowRankProjectionEvaluator(EvaluatorWithLowRankProjection):
    def __init__(self, num_classes: int = 0, n_neighbors: Sequence[int] = [1, 5, 10]):

        self._evaluate_acc = num_classes > 0

        self._n_neightbors = n_neighbors

    def evaluate(
        self,
        model: nn.Module,
        subspace: Subspace,
        dataloader: DataLoader,
        arr_ks: Sequence[int],
        device: str = "cpu",
        verbose: bool = True,
    ) -> pd.DataFrame:
        d = subspace.d
        num_ks = len(arr_ks)

        metric_norm = MeanMetric()
        arr_metric_recon = ArrayMetric(
            n=num_ks,
            base_metric=MeanMetric(),
        )
        arr_metric_cosine = ArrayMetric(
            n=num_ks,
            base_metric=MeanMetric(),
        )

        if self._evaluate_acc:
            arr_metric_acc_wrt_groundtruth = ArrayMetric(
                n=num_ks,
                base_metric=MeanMetric(),
            )
            arr_metric_acc_wrt_original = ArrayMetric(
                n=num_ks,
                base_metric=MeanMetric(),
            )
            arr_metric_xent = ArrayMetric(
                n=num_ks,
                base_metric=MeanMetric(),
            )

        layer, feature_map_shape_normalizer = resolve_shape_normalizer(
            model=model,
            layer=subspace.layer,
            dataloader=dataloader,
            device=device,
        )

        if len(self._n_neightbors) > 0:
            arr_ori_feats = []
            arr_recon_feats = {k: [] for k in arr_ks}

        for batch in tqdm(
            dataloader,
            desc=f"[layer={layer}] evaluating reconstruction error",
            disable=not verbose,
        ):
            x = batch[0] if isinstance(batch, Sequence) else batch

            x = x.to(device)

            output = model(x).detach().cpu()  # Ensure logits are on CPU

            if len(self._n_neightbors) > 0:
                arr_ori_feats.append(output)

            norm = torch.linalg.norm(output, ord=2, dim=1)
            metric_norm.update(norm)

            for kix, k in enumerate(arr_ks):
                Uk = subspace.Uk(k) if k > 0 else torch.zeros(subspace.d, subspace.d)

                hook = intercepts.construct_fh_with_projection(
                    Uk,
                    bias=subspace.mean,
                    shape_normalizer=feature_map_shape_normalizer,
                    device=device,
                )

                recon_output = (
                    intercepts
                    .forward_with_forward_hook(model=model, layer=layer, x=x, forward_hook=hook)
                    .detach()
                    .cpu()
                )

                recon_output = model(x).detach().cpu()

                if len(self._n_neightbors) > 0:
                    arr_recon_feats[k].append(recon_output)

                np.testing.assert_equal(len(output), len(recon_output))

                err = torch.linalg.norm(output - recon_output, ord=2, dim=1)  # Compute reconstruction error
                arr_metric_recon.update(kix, err.cpu())

                cosine_sim = torch.nn.functional.cosine_similarity(output, recon_output, dim=1)
                arr_metric_cosine.update(kix, cosine_sim.cpu())

                if self._evaluate_acc:
                    assert len(batch) > 1, "Batch must contain labels for accuracy evaluation."
                    y = batch[1]

                    yhat = recon_output.argmax(dim=1)
                    original_yhat = output.argmax(dim=1)

                    acc_wrt_gt = (yhat == y).float()
                    acc_wrt_ori = (yhat == original_yhat).float()

                    arr_metric_acc_wrt_groundtruth.update(kix, acc_wrt_gt.cpu())
                    arr_metric_acc_wrt_original.update(kix, acc_wrt_ori.cpu())
                    arr_metric_xent.update(kix, torch.nn.functional.cross_entropy(recon_output, y).cpu())

        # this just make sure we have the same data types
        data: dict[str, Union[Sequence[float], npt.NDArray]] = {
            "k": arr_ks,
            "norm": np.ones(num_ks) * float(metric_norm.compute()),
            "recon_err": arr_metric_recon.compute(),
            "cossim": arr_metric_cosine.compute(),
        }

        if len(self._n_neightbors) > 0:
            data.update(
                compute_nn_iou(
                    ori_feats=torch.cat(arr_ori_feats, dim=0),
                    arr_recon_feats={k: torch.cat(arr_recon_feats[k], dim=0) for k in arr_ks},
                    n_neighbors=self._n_neightbors,
                )
            )

        if self._evaluate_acc:
            data["acc_wrt_gt"] = arr_metric_acc_wrt_groundtruth.compute()
            data["acc_wrt_ori"] = arr_metric_acc_wrt_original.compute()
            data["xent"] = arr_metric_xent.compute()

        df = pd.DataFrame(data=data)
        df["d"] = d

        return df
