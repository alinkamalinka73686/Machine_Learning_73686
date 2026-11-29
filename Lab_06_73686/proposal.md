# Individual Project Proposal

**Student:** Alina Muradova | **ID:** 73686

**Title:** Keyword Spotting on a Small Budget: Compressing an Azerbaijani Speech Command Recognizer for On-Device Use

## Problem

Voice assistants usually send your audio to a server, which is slow and not great for privacy. I want to see how small and fast a keyword spotting model can get while still being accurate enough to be useful on a phone. The task is to recognize 10 spoken commands (bəli, xeyr, yuxarı, aşağı, sol, sağ, yandır, söndür, dayan, get) from 1-second clips, plus "silence" and "unknown", so 12 classes in total. What interests me most is the trade-off: a big model is easy to make accurate, but the real challenge is keeping that accuracy after shrinking it.

## Dataset

I will use Google Speech Commands v2 (about 105,000 English clips from roughly 2,600 speakers) to pretrain the teacher model, loaded through torchaudio with the official validation and test lists, which are split by speaker.

Since the commands in this project are in Azerbaijani, I will then fine-tune and evaluate on my own dataset. I will record 1-second clips of the 10 commands myself and with volunteer speakers, take "unknown" examples from the Mozilla Common Voice Azerbaijani corpus, and cut "silence" from background noise recordings. I will split this data by speaker, so nobody from the training set appears in validation or test, which avoids data leakage. I will also downsample "unknown" so it doesn't dominate. Because the Azerbaijani set will be small, I will add time shifts and background noise to the training data only.

Before training, I will check clip length, corrupted files and class balance, and report any problems instead of quietly dropping data. The whole pipeline runs from a YAML config with seed 42. I will save a SHA256 hash of the processed data and write a data card with the number of speakers and how the recordings were made.

## Success metric

Test accuracy of at least 90%, with macro-F1 reported as well.

After compression, accuracy should drop by no more than 1 percentage point compared to the FP32 baseline.

I will also test every compressed model on clips with added background noise, since a model that only works in a quiet room is not very useful.

## Deployment constraints

Latency of 50 ms or less per clip on CPU with batch size 1. This includes computing the mel spectrogram, not just the model itself.

Model size of 5 MB or less on disk.

## Planned optimization

I will start with a larger CNN (about 1M parameters) as the teacher and baseline. Then I will try three compression methods and compare them.

**Pruning:** global and per-layer magnitude pruning at 0 to 95% sparsity, and structured filter pruning at 10, 25 and 50%, with short fine-tuning after each.

**Distillation:** a small DS-CNN student (about 100k parameters) trained with and without the teacher (T=4, α=0.5).

**Quantization:** FP32 vs INT8, comparing post-training quantization and quantization-aware training.

## Plan

First, I will build and validate the data pipeline, then train the teacher.

Second, I will train the student with and without distillation.

Third, I will apply pruning and quantization.

Finally, I will measure accuracy, size, latency and noise robustness, and put them in one table to check whether the targets are met.
