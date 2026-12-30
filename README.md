# Music Genre and Speech Emotion Classification

Two audio classification case studies from my AI coursework, each solved twice -
once with a CNN on mel spectrograms and once with a Gaussian mixture model
baseline - so the two approaches can be compared on the same data.

* **Music genre classification** on GTZAN: jazz, rock and classical.
* **Speech emotion recognition** on RAVDESS: angry, sad, happy and neutral.

**What it does not handle:** more than three genres or four emotions, overlapping speakers, and
music whose vocals pull the spectrum away from the instruments.

The whole thing lives in one notebook: `notebooks/audio-classification.ipynb`.

## Results recorded in the notebook

These are the numbers the notebook printed when it was last run in Google Colab,
kept in the notebook's saved outputs:

| Task | Data | Test windows | CNN | GMM |
| --- | --- | --- | --- | --- |
| Music genre | GTZAN, 3 genres, 100 clips each | 60 | 0.833 | **0.933** |
| Speech emotion | RAVDESS, 4 emotions, 672 clips | 135 | **0.585** | 0.526 |

The result worth talking about is the music row: the Gaussian mixture baseline
beat the CNN. On 300 clips of 30-second audio, a classical model over MFCC,
chroma and spectral features generalises better than a small CNN trained on 240
spectrogram crops. That is a fair outcome to report, not a bug to hide - it is
what the experiment showed.

Emotion recognition is the harder task and both models struggle: four emotions
from 3-second clips, with only 672 samples, is not much data.

## Status: read this before trusting the numbers

* **The notebook was not re-run for this repository.** The environment it was
  published from has no TensorFlow, no librosa and no Kaggle credentials, so
  the pipeline could not be executed here. The figures above are the ones stored
  in the notebook's own outputs from the original Colab run, not numbers I
  reproduced while publishing this.
* **What was checked here:** the notebook is valid JSON, all 23 cells load, and
  every code cell parses as Python. Nothing was edited except removing a Kaggle
  username that the download prompt had printed into an output.
* **The datasets are not included.** Both downloads are gated behind Kaggle, so
  you need your own Kaggle API token to run it (see below).

## How to run it

1. Open the notebook in Google Colab.
2. Add your Kaggle credentials: `kaggle.json` in `~/.kaggle/`, or let
   `opendatasets` prompt you when the download cell runs.
3. Run the cells top to bottom. Case study 1 (music) downloads about 1.2 GB from
   Kaggle; case study 2 (emotion) downloads about 430 MB.

Locally, with a GPU and Python 3.10+:

```bash
pip install -r requirements.txt
jupyter notebook notebooks/audio-classification.ipynb
```

Feature extraction over the full GTZAN set takes a few minutes on a Colab CPU;
training is fast because the CNN is small.

## How it works

For both tasks the pipeline is the same shape:

```
audio file ─► mel spectrogram (128 x 128, normalised) ─► CNN ─► class
           └► MFCC + delta MFCC + spectral centroid + chroma ─► GMM per class ─► class
```

* The **CNN** takes a 128x128 normalised log-mel spectrogram: three convolution
  blocks (32, 64, 128 filters) with max pooling and dropout, then a dense layer
  and a softmax. Early stopping on validation accuracy, 50 epochs maximum.
* The **GMM baseline** stacks 20 MFCCs, their deltas, spectral centroid and
  chroma into a 106-dimension vector per clip, scales it, and fits one
  four-component diagonal-covariance mixture per class. A clip is assigned to
  the mixture that gives it the highest likelihood.
* Both use the same stratified 80/20 split with `random_state=42`, so the two
  models see exactly the same clips.
* The notebook also plots the full analysis pipeline for a single clip: waveform,
  spectrogram, mel spectrogram, MFCCs and the prediction, which is the part that
  makes the result inspectable rather than just a number.

## What this does not claim

* **Not the full datasets.** GTZAN has 10 genres and this uses 3; RAVDESS has 8
  emotions and this uses 4. The numbers are for the subsets, not for the
  benchmarks as published.
* **One split, no cross-validation.** A single stratified split with a fixed seed
  is enough to compare two approaches on the same data, and not enough to claim a
  reliable estimate. Different seeds will move these numbers.
* **No audio augmentation, no pretrained embeddings.** Everything is trained from
  scratch on mel spectrograms and hand-built features.
* **Not a production classifier.** 60 and 135 test clips are small; a 0.93 on 60
  clips has a wide confidence interval.

## Layout

```
notebooks/audio-classification.ipynb   both case studies, with the original outputs
requirements.txt                       what the notebook needs
```

## Licence

MIT for the code in this repository, see `LICENSE`. GTZAN and RAVDESS keep their
own terms; RAVDESS is free for research use.
