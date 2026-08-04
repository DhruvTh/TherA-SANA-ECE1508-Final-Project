# RGB-to-Thermal Image Translation using SANA and Flow Matching

**Course:** ECE1508

**Team Members:** Dhruv Thummar, Rajat Arora

## About This Project

For this project, we are reproducing and modifying a recent paper called **TherA** (CVPR 2026). TherA takes a regular RGB image and converts it into a thermal (infrared) image. What makes it different from older methods is that it uses a vision-language model (VLM) to first understand the scene, so the model knows things like which car is running (hot) and which one is just parked (cool), instead of just guessing based on pixel colors.

The original TherA paper uses the UNet from Stable Diffusion 1.4 as its image generator and trains it using DDPM.

Our idea is to swap that UNet out for a newer, smaller model called SANA (0.6B version), which uses a transformer architecture instead of a UNet. Since SANA is normally trained using flow matching instead of DDPM, we are switching to flow matching too, so we end up training SANA the way it's actually meant to be trained. We are also removing SANA's default text encoder (Gemma) and feeding it the same VLM embeddings TherA uses, connected through an adapter layer.

So overall, we're keeping TherA's main idea (a smart VLM guiding thermal image generation) but testing it on a newer, faster backbone to see how well it holds up.

> **Scope note:** This repository does not include a standalone script for running the model on new images. The goal of this project was to reproduce and evaluate the modified pipeline, not to build a deployable tool — everything lives in the two notebooks below.

## Repository Structure

| File | Description |
|------|--------------|
| `TherA-SANA_ECE1508_Final_Project.ipynb` | Dataset prep, VLM embedding caching, SANA architecture modifications, and training |
| `TherA-SANA_Evaluation.ipynb` | Downloads trained weights from HuggingFace and evaluates the model |
| `requirements.txt` | Python dependencies |

## Model Weights

Trained checkpoints are hosted on HuggingFace rather than in this repository:

🤗 **[Dhruv12338445/TherA-SANA-ECE1508-Final-Project](https://huggingface.co/Dhruv12338445/TherA-SANA-ECE1508-Final-Project)**

- After the full training run, we upload the resulting weights to this HuggingFace repo.
- `TherA-SANA_Evaluation.ipynb` downloads the trained weights from this repo, so evaluation can be run independently without re-running the training notebook.

## Methodology

`TherA-SANA_ECE1508_Final_Project.ipynb` walks through the following steps:

### Downloading TherA Weights
Downloads the pretrained TherA-VLM checkpoint, used to extract thermal-aware embeddings from each RGB image.

### Step 1: Downloading and Exploring the Dataset
For this project we need RGB images, their matching thermal (TIR) images, and text descriptions for each pair. The TherA authors host their R2T2 dataset on HuggingFace as separate zip files, one per source dataset that makes up R2T2.

We use **LLVIP** (~15k images, fixed CCTV-style cameras) as our base. To get closer to 20k samples and add some variety, we also pull in **KAIST** (~6.4k images, driving/car viewpoint) dataset. Mixing a static-camera dataset with a driving dataset gives the model more diverse scenes to learn from instead of just one camera setup.

### Step 2: Caching VLM Embeddings
TherA-VLM looks at an RGB image plus a fixed instruction prompt, and produces a hidden state that encodes how the scene should look thermally. This hidden state conditions the diffusion model, so we extract and save it once per image instead of running the 7B VLM again every training step.

We cache the raw hidden state before the adapter step, since we'll be replacing the adapter's target dimension once we swap in SANA. For every RGB image in LLVIP and KAIST, we run one forward pass through TherA-VLM and save the output as a `.pt` file. 

### Step 3: Quick Sanity Check
We display a few RGB–TIR pairs from each dataset side by side, and look at basic statistics on the cached VLM embeddings — shape, value range, how many got cached, and how much disk space they're using.

### Step 4: Adapting SANA's Transformer for TherA
We modify SANA similarly to how TherA modifies its UNet. SANA's patch embedding normally takes in a 32-channel latent from its own image encoder. TherA needs the model to see two latents at once: the noisy thermal latent being denoised, and the RGB latent as guidance. So we double this to 64 input channels — the pretrained weights are copied into the first 32 (still the same job as before), and the new 32 are randomly initialized (the RGB guidance, a job that didn't exist before).

SANA's `caption_projection` layer normally turns Gemma's text embeddings into something the model can use internally. Since we're replacing Gemma with our own VLM, and the embeddings are a completely different size (4096 vs. Gemma's 2304) from a completely different model, there's nothing meaningful to copy over — this layer's weights just get a fresh start and learn the mapping during training instead.

### Step 5: Data Pipeline
With VLM embeddings cached and the transformer accepting the new inputs, we build a pipeline that assembles training batches: RGB image, TIR image, and cached embedding, all lined up for the same sample.

SANA uses its own image encoder, DC-AE — nothing to do with Stable Diffusion's VAE — so we load that fresh from the same SANA checkpoint. Both RGB and TIR are resized to 512×512 with a plain stretch, not a crop, since a crop would cut real content off our native 640×512 images. We also skip flipping or cropping as augmentation entirely, since the cached embeddings already describe object positions (like "car on the left") tied to the original image — flipping the image without updating the embedding would make the two contradict each other. For splitting, we combine LLVIP and KAIST into one pool and take a random 90/10 train/validation split, purely to monitor training as it runs. Our real evaluation numbers come later, from R2T2's own held-out test set, not from this split.

### Step 6: Training Loop
We implement the actual training loop. To validate correctness, we first run it on a small (~150 sample) subset and check that the loss actually drops — ideally toward near-zero, since the model should be able to nearly memorize that few examples if the pipeline is right. This isn't about generating good thermal images yet, just about confirming nothing is broken before committing to the full run.

### Step 7: Visualizing Predictions
Before scaling up to the real training run, we look at what the smoke-tested model actually produces.

### Step 8: Full Training Run
This is the actual training run on the selected images. The smoke-tested weights above were only ever meant to verify the pipeline works, not to be a starting point, so this step reloads everything from the pretrained checkpoint rather than reusing anything already in memory.

## Setup

```bash
# clone the repo
git clone https://github.com/DhruvTh/TherA-SANA-ECE1508-Final-Project.git
cd TherA-SANA-ECE1508-Final-Project

# create and activate a dedicated conda environment
conda create -n thera-sana python=3.11.15 -y
conda activate thera-sana

# install dependencies
pip install -r requirements.txt
```

## Usage

```bash
jupyter notebook
```

Then run, in order:
1. `TherA-SANA_ECE1508_Final_Project.ipynb` — prepares the data, adapts SANA, and trains the model
2. `TherA-SANA_Evaluation.ipynb` — downloads the trained weights from HuggingFace and evaluates the model

## References

- Lee, D.G., Rhee, T.H., Jang, H., Shin, Y.S., Shin, U., Kim, A. **TherA: Thermal-Aware Visual-Language Prompting for Controllable RGB-to-Thermal Infrared Translation.** CVPR 2026. [arXiv:2602.19430](https://arxiv.org/abs/2602.19430) · [Code](https://github.com/donkeymouse/TherA)
- Xie, E., Chen, J., Chen, J., Cai, H., et al. **SANA: Efficient High-Resolution Image Synthesis with Linear Diffusion Transformers.** [arXiv:2410.10629](https://arxiv.org/abs/2410.10629) · [Code](https://github.com/NVlabs/Sana)
- Lipman, Y., Chen, R.T.Q., Ben-Hamu, H., Nickel, M., Le, M. **Flow Matching for Generative Modeling.** ICLR 2023. [arXiv:2210.02747](https://arxiv.org/abs/2210.02747)

## Acknowledgments

This project builds on the TherA and SANA codebases and models — thanks to their authors for making both available.