# DCGAN for Fashion-MNIST Image Generation

This is a project where I built a **Deep Convolutional GAN (DCGAN)** from scratch in TensorFlow/Keras to generate new clothing images that look like they came from the Fashion-MNIST dataset. The generator learns to turn random noise into 28×28 grayscale images of clothing, while a discriminator learns to tell my generated images apart from the real ones. Training the two against each other is what makes the generator get better over time.

## What it does

I feed the model a 128-dimensional random noise vector and it produces a 28×28 image of a clothing item (shirts, shoes, bags, etc.). Over training, the generated images go from pure static to recognizable Fashion-MNIST-style pieces. Sample images are saved every epoch so I can watch the progress.

## Tech stack

- **Python**
- **TensorFlow / Keras** – building the generator and discriminator, and the custom training loop
- **TensorFlow Datasets (`tensorflow-datasets`)** – loading the Fashion-MNIST dataset
- **NumPy** – array handling
- **Matplotlib** – visualizing real and generated samples
- **ipywidgets** – interactive output in the notebook
- **Jupyter Notebook** – where I developed and ran everything
- **GPU acceleration** – CUDA on an NVIDIA RTX 3050 (run through WSL2, since TensorFlow GPU isn't supported on native Windows)

## How the model is built

**Generator** (noise → image)
- `Dense` layer to expand the 128-dim latent vector, reshaped to `7×7×128`
- `UpSampling2D` + `Conv2D` blocks with `LeakyReLU` to scale up to `28×28`
- Final `Conv2D` with a `sigmoid` activation to output a single-channel image

**Discriminator** (image → real/fake)
- Stack of `Conv2D` layers with `LeakyReLU` and `Dropout`
- `Flatten` → `Dense(1, sigmoid)` to output a single real/fake score

## The training loop

Instead of a plain `model.fit` with one loss, I subclassed `keras.Model` (as `FashionGAN`) and wrote my own `train_step` so I could train both networks each batch:

1. **Train the discriminator** – generate fake images, run both real and fake through the discriminator, label them, add a bit of label noise (`±0.15`) to keep it from getting overconfident, then update only the discriminator's weights.
2. **Train the generator** – generate fresh fakes, pass them through the (frozen) discriminator, and reward the generator when it fools it. Update only the generator's weights.

I use two separate `Adam` optimizers — `1e-4` for the generator and `1e-5` for the discriminator — plus `BinaryCrossentropy` loss for both. A custom `ModelMonitor` callback saves a few generated images at the end of every epoch.

## Files

- `FashionGAN-.ipynb` – the full notebook: data loading, model building, training loop, and visualization
- `generatormodel (1).h5` – my saved trained generator
- `images/` – sample images generated during training (not tracked in git)

## Running it

```bash
pip install tensorflow tensorflow-datasets matplotlib ipywidgets
```

Then open `FashionGAN-.ipynb` in Jupyter and run the cells top to bottom.

To generate new images from my saved generator:

```python
import tensorflow as tf
from tensorflow.keras.models import load_model

generator = load_model('generatormodel (1).h5')
noise = tf.random.normal((1, 128))
generated_image = generator(noise)
```

## Notes

I trained this with GPU acceleration through WSL2 because TensorFlow dropped native Windows GPU support after version 2.10. The notebook itself runs fine on CPU too — it's just slower.
