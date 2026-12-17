"""Small zero-shot CPU demo using the official AdaptCLIP modules.

This is a smoke test, not a reproduction of dataset-level paper metrics.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from torchvision import transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import adaptcliplib
from adaptcliplib import TextualAdapter, VisualAdapter, fusion_fun

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--image', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', default='cpu_demo_result')
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    if not Path(args.checkpoint).is_file():
        p.error('AdaptCLIP checkpoint not found; obtain the official VisA-trained epoch_15.pth first.')
    torch.set_num_threads(args.threads)
    torch.manual_seed(10)
    size = 518
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        model, _ = adaptcliplib.load('ViT-L/14@336px', device='cpu')
        model.visual.DAPM_replace(DPAM_layer=20)
        text = TextualAdapter(model, size, 12)
        visual = VisualAdapter(size, 14, input_dim=768, reduction=4)
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        text.load_state_dict(checkpoint['textual_learner'])
        visual.load_state_dict(checkpoint['visual_learner'])
        model.eval(); text.eval(); visual.eval()
        text.prepare_static_text_feature(model)
        prompts, tokens = text()
        learned = model.encode_text_learn(prompts, tokens).float()
        image = Image.open(args.image).convert('RGB')
        prep = transforms.Compose([
            transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize((0.48145466,0.4578275,0.40821073),(0.26862954,0.26130258,0.27577711))])
        global_f, patch_f = model.encode_image(prep(image).unsqueeze(0), [6,12,18,24], DPAM_layer=20)
        vl, vm = visual(global_f, patch_f, text.static_text_features)
        tl, tm = text.compute_global_local_score(global_f, patch_f, learned)
        anomaly_map = fusion_fun([vm[:,1], tm[:,1]], fusion_type='average_mean')[0].numpy()
        anomaly_map = gaussian_filter(anomaly_map, sigma=4)
        # Keep branch scores explicit; dataset-level evaluation uses official test.py.
        result = {'visual_branch_score': vl.softmax(-1)[0,1].item(),
                  'textual_branch_score': tl.softmax(-1)[0,1].item(),
                  'map_max': float(anomaly_map.max()), 'mode': 'zero-shot CPU smoke test',
                  'note': 'No calibrated normal/anomaly threshold; scores are not accuracy.'}
        np.save(output/'anomaly_map.npy', anomaly_map)
        (output/'scores.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        fig, ax = plt.subplots(1,2,figsize=(10,5))
        ax[0].imshow(image); ax[0].set_title('Input')
        ax[1].imshow(image.resize((size,size))); ax[1].imshow(anomaly_map,cmap='jet',alpha=.45)
        ax[1].set_title('Predicted anomaly map')
        for a in ax: a.axis('off')
        fig.tight_layout(); fig.savefig(output/'heatmap.png', dpi=150); plt.close(fig)
        print(json.dumps(result,indent=2))

if __name__ == '__main__':
    main()
