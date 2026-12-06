<div align="center">

# Game Environment Generator

**Learn a game's world once, then generate new frames from it.**

A VAE squeezes game frames into 32 numbers, a small network learns how those numbers<br>
change when you steer, and the decoder paints each predicted step back into a frame.

<br>

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-CarRacing--v3-0081A5?style=flat-square)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
<br>
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white)
![Status: research prototype](https://img.shields.io/badge/Status-Research_prototype-F59E0B?style=flat-square)

[**Features**](#features) · [**Results**](#results) · [**How it works**](#how-it-works) · [**Getting started**](#getting-started) · [**Project structure**](#project-structure) · [**Open in Colab**](https://colab.research.google.com/github/DevloperHS/Game-Environment-Generator/blob/main/world_model.ipynb)

</div>

<br>

> [!IMPORTANT]
> **This is a research prototype.** The world model works end to end in one notebook, but expect rough edges. Known limits today:
> - It is trained on **5,000 random-action steps** of a single game (`CarRacing-v3`).
> - There is **no quantitative rollout evaluation** yet. Generated sequences are judged by eye.
> - The demo rollout uses **one fixed action** (steer right) for the whole sequence.
> - The notebook is written for **Google Colab** (`apt-get`, virtual display, `files.download`). Running it locally needs small edits.
> - **No reinforcement-learning agent is trained yet.** The world model is the foundation for one; see [Roadmap](#roadmap).

<a id="features"></a>

## ✨ Features

| Feature | What you get |
|:---|:---|
| 🎮 **Data collection** | Plays `CarRacing-v3` with random actions for 5,000 steps and stores every `(frame, action, next_frame)` tuple. |
| 🧹 **Preprocessing** | Frames are resized from 96×96 to 64×64 and scaled to 0–1, giving 10,000 training images. |
| 🧠 **Custom VAE** | Convolutional encoder and decoder with a hand-written `train_step` that balances reconstruction loss against KL loss. |
| 🌌 **Latent space** | Every frame becomes a 32-number vector, so the game state is tiny and easy to model. |
| ⚙️ **Dynamics model** | A small dense network learns `(z, action) → next z`: the "physics" of the game, in compressed form. |
| 🎞️ **Frame generation** | Chains the encoder, dynamics model and decoder to roll out new frames one step at a time. |
| 📤 **Video export** | Writes the generated frames to `video.mp4` at 20 fps. |

> [!NOTE]
> Nothing here needs the real game after training. Once the three models are saved (`encoder_model.h5`, `decoder_model.h5`, `dynamic_model.h5`), the next frame comes from the models alone.

<a id="results"></a>

## 📊 Results

Numbers below are the saved outputs of the notebook run.

| Stage | Setup | Result |
|:---|:---|:---|
| Data collection | 5,000 random-action steps | 5,000 transitions in 58 s |
| VAE | 30 epochs, Adam (lr 0.0005), batch 64, 10,000 frames | Reconstruction loss ≈ 6,720 · KL loss ≈ 11.2 · 84 s |
| Dynamics model | 50 epochs, Adam (lr 0.0001), batch 32, 10% validation | Train MSE ≈ 0.562 · Val MSE ≈ 0.559 |

Reconstruction loss is summed over all 64×64×3 pixels of a frame, so it is not a per-pixel number. Train and validation loss stay close for the dynamics model, so there is no sign of overfitting. The dynamics loss flattens out around 0.56, so a model that sees more than one past frame (an RNN or transformer) is a natural next experiment.

<a id="how-it-works"></a>

## ⚙️ How it works

```mermaid
flowchart LR
    A["🎮 Collect<br/>random play<br/>5,000 steps"] --> B["🧹 Preprocess<br/>64×64, 0–1"]
    B --> C["🧠 Train VAE<br/>frame ↔ 32-d z"]
    C --> D["🌌 Encode<br/>frames to latent<br/>transitions"]
    D --> E["⚙️ Train dynamics<br/>(z, action) → next z"]
    E --> F["🎞️ Generate<br/>predict · decode<br/>· repeat"]
```

1. **Collect:** the game is played with random `[steer, gas, brake]` actions and each frame, action and next frame is stored.
2. **Compress:** a VAE learns to rebuild each frame from 32 numbers. The KL term keeps that latent space smooth, so nearby vectors decode to similar frames.
3. **Learn the physics:** every transition is encoded into `(z, action, next z)`, and a network is trained to predict the next vector from the current vector and the action.
4. **Generate:** start from one real frame, encode it, pick an action, predict the next vector, decode it into a frame, then feed that vector back in and repeat.

<a id="getting-started"></a>

## 🚀 Getting started

**Requirements:** Python 3, a GPU is helpful but not required, and a notebook environment. The notebook was run on Google Colab.

**1. Open the notebook:**
- **Colab (easiest):** click [Open in Colab](https://colab.research.google.com/github/DevloperHS/Game-Environment-Generator/blob/main/world_model.ipynb).
- **Locally:** clone the repo and open `world_model.ipynb` in Jupyter.

```bash
git clone https://github.com/DevloperHS/Game-Environment-Generator.git
cd Game-Environment-Generator
jupyter notebook world_model.ipynb
```

**2. Run all cells.** The first cell installs everything the notebook needs (`gymnasium[box2d]`, `tensorflow`, `numpy`, `matplotlib`, `pyvirtualdisplay`). Training takes a few minutes in total.

**3. Watch the output.** The last cells draw a grid of generated frames and write `video.mp4`.

> [!TIP]
> Change the `action` array in the generation cell, for example `[-0.8, 0.0, 0.0]` to steer left or `[0.0, 1.0, 0.0]` to accelerate, and re-run it to see how the generated world responds.

<details>
<summary><b>Running outside Colab</b></summary>

<br>

- Skip the `apt-get` lines on macOS or Windows. Box2D needs `swig`, which you can install with your package manager.
- The virtual display cell is only needed on a headless Linux machine.
- Remove the `from google.colab import files` import and the `files.download(...)` call in the last cell. `video.mp4` is already saved next to the notebook.
- `opencv-python` is needed for the video export (`pip install opencv-python`).

</details>

<a id="project-structure"></a>

## 🗂️ Project structure

```text
Game-Environment-Generator/
├── world_model.ipynb   # the whole pipeline: data, VAE, dynamics model, generation, video
└── README.md
```

Running the notebook also creates `encoder_model.h5`, `decoder_model.h5`, `dynamic_model.h5` and `video.mp4`.

<a id="roadmap"></a>

## 🛣️ Roadmap

- [ ] Train an RL agent (for example PPO) inside the learned world model and test it in the real environment.
- [ ] Measure quality: reconstruction error, next-latent error and how fast rollouts drift over many steps.
- [ ] Swap the dense dynamics model for an RNN or transformer.
- [ ] Collect data from a better policy than random play, so the world model sees turns and track edges more often.
- [ ] Let a person steer the generated world live with the keyboard.

<div align="center">
<br>
<sub>Collect. Compress. Dream.</sub>
</div>
