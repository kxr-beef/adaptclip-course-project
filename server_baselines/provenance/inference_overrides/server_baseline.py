"""Run unchanged official inference with class filtering and prediction export."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--category", required=True)
    parser.add_argument("--shot", type=int, choices=[0, 1, 2, 4], required=True)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    import test as official
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check the server GPU environment first.")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise RuntimeError("Use a new output directory to avoid mixing runs.")
    data = Path(args.data).resolve()
    meta = data / "meta.json"
    config = vars(args) | {"torch": torch.__version__,
                          "gpu": torch.cuda.get_device_name(0),
                          "meta_sha256": hashlib.sha256(meta.read_bytes()).hexdigest()}
    (output / "config.json").write_text(json.dumps(config, indent=2))
    original_load = official.adaptcliplib.load

    def load_local(*positional, **keywords):
        positional = (str(Path("local_weights/ViT-L-14-336px.pt").resolve()),) + positional[1:]
        return original_load(*positional, **keywords)

    official.adaptcliplib.load = load_local
    original_dataset = official.Dataset
    original_prompt = official.PromptDataset

    def dataset(*positional, **keywords):
        return original_dataset(*positional, **(keywords | {"class_name": args.category}))

    def prompt(*positional, **keywords):
        return original_prompt(*positional, **(keywords | {"class_name": args.category}))

    official.Dataset = dataset
    official.PromptDataset = prompt
    original_run = official.Evaluator.run

    def export_and_evaluate(self, results, cls_name, logger=None):
        index = results["cls_names"] == cls_name
        for key in ["gt_masks", "pr_masks", "gt_anomalys", "pr_anomalys"]:
            np.save(output / (key + ".npy"), results[key][index].detach().cpu().numpy())
        np.save(output / "query_paths.npy", results["query_paths"][index].astype(str))
        metrics = original_run(self, results, cls_name, logger)
        (output / "metrics.json").write_text(
            json.dumps({k: float(v) for k, v in metrics.items()}, indent=2))
        return metrics

    official.Evaluator.run = export_and_evaluate
    settings = SimpleNamespace(
        image_size=518, features_list=[6, 12, 18, 24], test_data_path=str(data),
        save_path=str(output), dataset="mvtec", batch_size=args.batch_size,
        k_shots=args.shot, seed=args.seed, vl_reduction=4, pq_mid_dim=128,
        pq_context=True, n_ctx=12, eval_metrics=["I-AUROC", "I-AP", "P-AUROC", "P-AP"],
        pretrained_model="ViT-L/14@336px", visual_learner=True,
        textual_learner=True, pq_learner=True, sigma=4,
        fusion_type="average_mean", class_name=args.category,
        checkpoint_path=str(Path("local_weights/epoch_15.pth").resolve()))
    official.setup_seed(args.seed)
    official.test(settings)
    (output / "SUCCESS").write_text("completed\n")


if __name__ == "__main__":
    main()
